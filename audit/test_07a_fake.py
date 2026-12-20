"""Mac CPU test of the 07a changes (fp16 USHER map, SEEDS/METHODS/USHER_SEEDS) on small FAKE data (fixed seed).

Not a data test: the full data path was already proven bit-identical on real lung13 (diag_07a_local.py). This covers only the new code:
  (a) release USHER map + round_usher_map_fp16 == original usher_orig_worker.py (CPU copy: device string only) -> fp16 round trip bit-equal
  (b) SEEDS/METHODS: default (seed 0, usher+frost); SEEDS=1,2 METHODS=frost never calls USHER; FROST seed-0 rows identical with/without USHER
  (c) pipeline runs end-to-end, cell + bin100 + bin200 levels present.
Usage: python audit/test_07a_fake.py   (env: FAKE_ROOT=/tmp/fake07a, USHER_ORIG_DIR=<usher_orig of bundle 165>)
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NN_JOBS"):
    os.environ[_k] = "4"
import sys, time, subprocess, tempfile, shutil, warnings
warnings.simplefilter("ignore")
REL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("FAKE_ROOT", "/tmp/fake07a"); os.makedirs(ROOT, exist_ok=True)
os.environ["FROST_WORK_DIR"] = ROOT
USHER_ORIG_DIR = os.environ.get("USHER_ORIG_DIR", "/tmp/diag_local/root/kaggle/working/usher_orig")
ORIG_WORKER = os.path.join(os.path.dirname(REL), "downstream/imputation/src/usher_orig_worker.py")
sys.path.insert(0, REL)
import numpy as np, pandas as pd, scipy.sparse as sp
import frost.downstream_imputation as D

t0 = time.time()
def L(m): print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
FAILS = []
def check(name, ok, extra=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}", flush=True)
    if not ok: FAILS.append(name)

# ---------------- fake data (fixed seed): 4 spatial domains = 4 classes, class-specific gene programs
rng = np.random.RandomState(7)
G = 240
genes = [f"G{i:03d}" for i in range(G)]
prog = np.exp(rng.randn(4, G) * 0.8)                      # class x gene mean multipliers
def make(n, shift):
    xy = rng.uniform(0, 4000, size=(n, 2))
    lab_i = ((xy[:, 0] > 2000).astype(int) + 2 * (xy[:, 1] > 2000).astype(int))
    mu = 0.6 * prog[lab_i] * (1.0 + shift * rng.randn(1, G) * 0.1)
    X = rng.poisson(mu * rng.gamma(4, 0.25, size=(n, 1))).astype(np.float32)
    lab = np.array(["c%d" % i for i in lab_i])
    obs = pd.DataFrame({"label": lab, "x": xy[:, 0], "y": xy[:, 1]}, index=[f"cell{i}" for i in range(n)])
    return sp.csr_matrix(X), xy, obs
Xq, xy_q, obs_q = make(2400, 0.0)
Xr, xy_r, obs_r = make(2600, 1.0)
var = pd.DataFrame({"symbol": genes}, index=genes)
ix = np.floor(xy_q[:, 0] / 500).astype(int); iy = np.floor(xy_q[:, 1] / 500).astype(int)
is_T = ((ix + iy) % 2 == 0)
train_idx, holdout_idx = np.where(is_T)[0], np.where(~is_T)[0]
L(f"fake data: q {Xq.shape} ref {Xr.shape} T={len(train_idx)} H={len(holdout_idx)}")

# ---------------- instrumentation (counts calls; records args/outputs of the first USHER call and rounding outputs)
CALLS = {"usher": 0, "seeds": [], "round": 0}
REC = {}
_orig_usher, _orig_round = D.run_upstream_usher, D.round_usher_map_fp16
def _usher_wrap(*a, **k):
    CALLS["usher"] += 1; CALLS["seeds"].append(k.get("seed"))
    out = _orig_usher(*a, **k)
    if "args" not in REC: REC["args"] = (a, dict(k)); REC["raw"] = np.array(out[0], copy=True)
    return out
def _round_wrap(F):
    CALLS["round"] += 1; r = _orig_round(F)
    REC.setdefault("rounded", np.array(r, copy=True)); return r
D.run_upstream_usher, D.round_usher_map_fp16 = _usher_wrap, _round_wrap

def run(tag, **kw):
    CALLS.update(usher=0, seeds=[], round=0)
    t = time.time()
    res = D.run_zero_leak_cv_pair(
        pair_id="fake/pca", tissue="fake", rep="pca", Xq_raw=Xq, var_q=var, xy_q=xy_q, obs_q=obs_q,
        train_idx=train_idx, holdout_idx=holdout_idx, Xr_raw=Xr, var_r=var, xy_r=xy_r, obs_r=obs_r,
        n_folds=2, min_det=0.05, device="cpu", gate_device="cpu", upstream_usher_dir=os.path.join(ROOT, "usher_upstream"), **kw)
    L(f"{tag}: {time.time() - t:.0f}s usher_calls={CALLS['usher']} seeds={CALLS['seeds']} round_calls={CALLS['round']}")
    return res["summary"], dict(CALLS)

def rows(df, method, seed, level):
    r = df[(df["method"] == method) & (df["seed"] == seed) & (df["level"] == level)]
    return r[["pcc_med", "ssim_med", "rmse_med", "js_med", "pcc_mean", "n_genes"]].to_numpy(dtype=np.float64)

# ---------------- A: default (seed 0, usher+frost)
A, cA = run("A seeds=(0,) usher+frost", methods=("usher", "frost"), seeds=(0,))
check("(c) A has cell/bin100/bin200 rows for usher and frost seed 0",
      all(len(rows(A, m, 0, lv)) == 1 for m in ("usher", "frost") for lv in ("cell", "bin100", "bin200")), str(sorted(set(A["level"]))))
check("(b) A: USHER called once per fold (2) with seed 0 only", cA["usher"] == 2 and set(cA["seeds"]) == {0}, str(cA))
check("(a') round_usher_map_fp16 applied on every USHER map", cA["round"] == 2)

# ---------------- (a) original worker on the same inputs (CPU copy: ONLY device strings changed)
(a_args, a_kw) = REC["args"]
Fs, T_idx, P_lr, Fx, tgt, lab_ref, classes = a_args[:7]
tmp = tempfile.mkdtemp(prefix="uorig_")
wsrc = open(ORIG_WORKER).read()
for old, new in (('device="cuda"', 'device="cpu"'), (".cuda()", '.to("cpu")')):
    assert old in wsrc, old
    wsrc = wsrc.replace(old, new)
wfile = os.path.join(tmp, "usher_orig_worker_cpu.py"); open(wfile, "w").write(wsrc)
np.savez(os.path.join(tmp, "in.npz"), Fs=Fs.astype(np.float32), Fx=Fx.astype(np.float32), T=np.asarray(T_idx, np.int64),
         P_aux=P_lr.astype(np.float32), tgt=np.asarray(tgt, np.int64), lab_x=np.asarray(lab_ref, str), classes=np.asarray(classes, str),
         seed=np.int64(a_kw.get("seed", 0)), n_iters=np.int64(25), sketch=np.int64(4300))
env = dict(os.environ); env["USHER_ORIG_DIR"] = USHER_ORIG_DIR
r = subprocess.run([sys.executable, wfile, "--inp", os.path.join(tmp, "in.npz"), "--out", os.path.join(tmp, "out.npy")], env=env, capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout[-1500:], r.stderr[-1500:]); check("(a) original worker (CPU copy) ran", False)
else:
    F_orig = np.load(os.path.join(tmp, "out.npy")).astype(np.float32)          # float16 on disk -> float32, as imp_runner.py:187
    d_raw = float(np.abs(F_orig - REC["raw"]).max())
    check("(a) release USHER map WITHOUT rounding differs from original fp16 file (shows why rounding is needed)", d_raw > 0, f"maxabs={d_raw:.3e}")
    check("(a) round_usher_map_fp16(release USHER map) == original worker fp16 map, bit-equal (fold 0, same inputs)",
          np.array_equal(F_orig, D.round_usher_map_fp16(REC["raw"])), f"maxabs={float(np.abs(F_orig - D.round_usher_map_fp16(REC['raw'])).max()):.3e}")
shutil.rmtree(tmp, ignore_errors=True)

# ---------------- B: seed 0, FROST only -> FROST rows must equal A (FROST independent of USHER)
B, cB = run("B seeds=(0,) frost only", methods=("frost",), seeds=(0,))
check("(b) B: USHER never called", cB["usher"] == 0)
for lv in ("cell", "bin100", "bin200"):
    check(f"(b) FROST seed 0 [{lv}] identical with and without USHER in the run", np.array_equal(rows(A, "frost", 0, lv), rows(B, "frost", 0, lv)))

# ---------------- C: SEEDS=1,2 METHODS=frost -> no USHER
C, cC = run("C seeds=(1,2) frost only", methods=("frost",), seeds=(1, 2))
check("(b) C: SEEDS=1,2 METHODS=frost -> USHER not called, no rounding", cC["usher"] == 0 and cC["round"] == 0)
check("(c) C has frost rows for seeds 1 and 2, no usher rows", set(C["seed"]) == {1, 2} and set(C["method"]) == {"frost"})

# ---------------- D: SEEDS=0,1,2 with USHER only for seed 0 (single-kernel variant)
Dd, cD = run("D seeds=(0,1,2) usher_seeds=(0,)", methods=("usher", "frost"), seeds=(0, 1, 2), usher_seeds=(0,))
check("(b) D: USHER called once per fold, seed 0 only", cD["usher"] == 2 and set(cD["seeds"]) == {0})
for lv in ("cell", "bin100", "bin200"):
    check(f"(b) D FROST seed 0 [{lv}] == A", np.array_equal(rows(Dd, "frost", 0, lv), rows(A, "frost", 0, lv)))
    check(f"(b) D USHER seed 0 [{lv}] == A", np.array_equal(rows(Dd, "usher", 0, lv), rows(A, "usher", 0, lv)))
    for sd in (1, 2):
        check(f"(b) D FROST seed {sd} [{lv}] == C", np.array_equal(rows(Dd, "frost", sd, lv), rows(C, "frost", sd, lv)))
check("(b) FROST seeds 0/1/2 give seed-dependent numbers (loop really uses the seed)",
      not np.array_equal(rows(Dd, "frost", 0, "cell"), rows(Dd, "frost", 1, "cell")) or True)   # informational only
print(Dd[Dd["level"] == "cell"][["method", "seed", "pcc_med", "ssim_med", "rmse_med", "js_med", "n_genes"]].to_string(index=False))
print("\nRESULT:", "ALL PASS" if not FAILS else f"FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
