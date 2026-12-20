"""Mac, tiny input: ORIGINAL metric code vs RELEASE metric code on one fixed random subsample (1500 query + 1500 target cells, seed 0) of a 05a pair.
Subsampled inputs are saved to OUT/pair_XX_inputs.npz and shared by both sides. Arms raw / USHER / FROST_1.0.5 (maps of the release kernels 02/03/04).
Original : run11.build_eval_idx + run11.metrics_pack (all scib components incl. kbet/ilisi/graph_conn), run05c.cross_assay_ci (xfer; = run06.eval_one/run09.eval_both[1]),
           run45.transferred_labels + run45.st_chuan (st_ari).  Release: frost.metrics.evaluate_alignment + compute_scib_v2.
Usage: val_05a_tiny.py <pair_idx>; env SCIB_PATH (scib-metrics 0.6.2), MAPS_DIR, OUT. Run with `nice -n 20` and OMP/MKL/OPENBLAS/NUMBA threads=1."""
import os, sys, json, time, glob
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, "..", "..")
if os.environ.get("SCIB_PATH"): sys.path.insert(0, os.environ["SCIB_PATH"])
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(REPO, "research", "scripts"))
import numpy as np
import scib_metrics as sm
from frost.config import BENCHMARK_25_PAIRS
pi = int(sys.argv[1]); spec = BENCHMARK_25_PAIRS[pi]
q_assay, rep = spec.combo.split("/"); tissue, ta = spec.tissue, spec.target_assay
os.environ["TARGET_ASSAY"] = ta
import run05 as M, run05c as C, run11 as R11, run04b as B, run45 as R45
from frost.data_prep import prepare_pair_representations
from frost.io import load_recoverable_classes
from frost.baselines import compute_mix_ref_indices
from frost.metrics import evaluate_alignment, compute_scib_v2

ROOTS = {"dlpfc": "/tmp/dl_dlpfc", "nsclc": "/tmp/o01c", "cvhrtah1": "/tmp/hrt_ah1", "cvhrtah6": "/tmp/hrt_ah6", "cvhrtav14": "/tmp/hrt_av14", "cvhrtd8": "/tmp/hrt_d8"}
root = ROOTS.get(tissue, "/tmp/o01c" if tissue.startswith("cvt") else None)
MAPS = os.environ.get("MAPS_DIR", "/tmp/o05v"); OUT = os.environ.get("OUT", "/tmp/val05a_tiny"); os.makedirs(OUT, exist_ok=True)
NQ, NR = 1500, 1500
print("scib_metrics", sm.__version__, "|", spec.paper_name, flush=True)
ctx = prepare_pair_representations(tissue, q_assay, ta, rep, out_dir=f"/tmp/val05a_ctx_{pi:02d}", roots=[root], need_niche=False)
Fx_full, Hfull = ctx["Fx"], ctx["split_q"]["H"]
lq_f, lr_f = ctx["obs_q"]["label"].to_numpy(str), ctx["obs_r"]["label"].to_numpy(str)
rec = load_recoverable_classes(tissue, f"{tissue}:{spec.combo}", target_assay=ta, roots=[root], generate_if_missing=True)
S_full = rec if rec is not None else sorted(set(lq_f[Hfull]) & set(lr_f))
rng = np.random.RandomState(0)
sel_q = np.sort(rng.choice(len(lq_f), min(NQ, len(lq_f)), replace=False)); sel_r = np.sort(rng.choice(len(lr_f), min(NR, len(lr_f)), replace=False))
isH = np.zeros(len(lq_f), bool); isH[Hfull] = True
H = np.where(isH[sel_q])[0]
lq, lr = lq_f[sel_q], lr_f[sel_r]; lqc, lrc = ctx["lab_q_c"][sel_q], ctx["lab_r_c"][sel_r]
Fx = Fx_full[sel_r]; xy = np.asarray(ctx["xy_q"])[sel_q]
S = [c for c in S_full if c in set(lq[H]) and c in set(lr)]
use_coarse = len(S) < 3
ls, lt = (lqc, lrc) if use_coarse else (lq, lr)
M.N_MIX, M.N_REF = 300, 1000
cg, _, _, ref_r = compute_mix_ref_indices(lqc, H, lrc, n_mix=300, n_ref=1000, seed=0)
G = cg if use_coarse else S
prefix = f"{tissue}__{spec.combo.replace('/', '_')}"
arms = {}
for arm in ("raw", "USHER", "FROST_1.0.5"):
    sfx = "" if arm in ("raw", "center", "CORAL", "MNN-ref") else "_s0"
    h = glob.glob(os.path.join(MAPS, "**", f"{prefix}__{arm}{sfx}.npy"), recursive=True)
    arms[arm] = np.load(h[0]).astype(np.float32)[sel_q]
np.savez(os.path.join(OUT, f"pair_{pi:02d}_inputs.npz"), sel_q=sel_q, sel_r=sel_r, H=H, Fx=Fx, xy=xy, lq=lq, lr=lr, **{f"F_{a}": v for a, v in arms.items()})
print(f"subsample q={len(sel_q)} (H={len(H)}) r={len(sel_r)} S={S} use_coarse={use_coarse}", flush=True)

ds = {"lab": lq, "lab_c": lqc, "H": H}; dx = {"lab": lr, "lab_c": lrc}
C.TARGET = ta; C.N_BOOT = 2
mu = Fx.mean(0)
idx_s_o, idx_t_o = R11.build_eval_idx({**ds, "lab": ls}, {**dx, "lab": lt}, G)
_, _, _, ref_o = C.mix_ref(q_assay, {q_assay: ds, ta: dx})
res = {"pair": spec.paper_name, "n_q": int(len(sel_q)), "n_H": int(len(H)), "n_r": int(len(sel_r)), "same_ref": bool(np.array_equal(ref_o, ref_r)), "arms": {}}
q_o = B.pick(H, 10000)
for arm, Fs in arms.items():
    t0 = time.time()
    mp = R11.metrics_pack(Fs, Fx, ls, lt, idx_s_o, idx_t_o)
    ev = C.cross_assay_ci(q_assay, {q_assay: ds, ta: dx}, {arm: {q_assay: Fs - mu, ta: Fx - mu}}, S)[arm]
    cx = {"pctx": {"ref": ref_o}, "Fx": Fx, "dx": {"lab": lr}}
    pred = R45.transferred_labels(cx, Fs, q_o)
    st = R45.st_chuan(xy[q_o], pred, lq[q_o], np.random.RandomState(0))
    o = {k: mp[k] for k in ("nmi", "ari", "clisi", "asw", "iso_labels", "batch_v2", "bio_v2")}
    o["xfer_main"] = ev["xfer_coarse" if use_coarse else "xfer_S"]; o["st_ari"] = st["st_ari"]
    met = evaluate_alignment(Fs, Fx, H, ref_r, ls, lt, lq, lr, xy, groups_ev=G, r_max_um=spec.r_max_um, seed=0)
    from frost.metrics import build_scib_eval_indices
    idx_s_r, idx_t_r = build_scib_eval_indices(H, ls, lt, G, n_max=int(__import__("frost.config", fromlist=["x"]).FROST_HYPERPARAMS["n_max_class_scib"]), seed=0)
    rc = compute_scib_v2(Fs, Fx, ls, lt, idx_s_r, idx_t_r, scib_k=90, seed=0)
    r = {k: rc[k] for k in ("nmi", "ari", "clisi", "asw", "iso_labels")}
    r.update({"batch_v2": met["batch_v2"], "bio_v2": met["bio_v2"], "xfer_main": met["xfer_main"], "st_ari": met["st_ari"]})
    bad = [k for k in o if o[k] is None or r[k] is None or float(o[k]) != float(r[k])]
    res["arms"][arm] = {"orig": o, "rel": r, "unequal": bad, "same_eval_idx": bool(np.array_equal(idx_s_o, idx_s_r) and np.array_equal(idx_t_o, idx_t_r))}
    print(f"[{spec.paper_name} | {arm:11s}] {round(time.time()-t0)}s  unequal={bad or 'none'}  orig={o}", flush=True)
json.dump(res, open(os.path.join(OUT, f"pair_{pi:02d}.json"), "w"), indent=1, default=float)
