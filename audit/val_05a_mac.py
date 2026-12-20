"""Mac: ORIGINAL metric code vs RELEASE metric code on IDENTICAL inputs for the 8 arms of one 05a pair (seed 0).
Inputs (shared by both sides): release ctx (labels, H, xy, Fx) + the maps of release kernels 02/03/04 (arm maps downloaded to MAPS_DIR).
Original side : run05c.cross_assay_ci (as run06.eval_one -> run09.eval_both(...)[1], mu_x-centred) + run11.build_eval_idx + run11.metrics_pack
                (= run20.eval_all16d). Release side: frost.metrics (build_scib_eval_indices, compute_scib_v2, transferred_labels, balanced_accuracy_on_groups).
kbet / ilisi / graph_connectivity are stubbed to 0.0 on BOTH sides (not compared; slow) - everything else is the real scib-metrics function.
Usage: val_05a_mac.py <pair_idx> ; env SCIB_PATH (scib-metrics 0.6.2 dir), MAPS_DIR (default /tmp/o05v), OUT (default /tmp/val05a)."""
import os, sys, json, time, glob
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, "..", "..")
if os.environ.get("SCIB_PATH"): sys.path.insert(0, os.environ["SCIB_PATH"])
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(REPO, "research", "scripts"))
import numpy as np
import scib_metrics as sm
for _n in ("ilisi_knn", "kbet_per_label", "graph_connectivity"):
    setattr(sm, _n, lambda *a, **k: 0.0)
from frost.config import ARMS_CANONICAL, BENCHMARK_25_PAIRS
spec = BENCHMARK_25_PAIRS[int(sys.argv[1])]
q_assay, rep = spec.combo.split("/")
tissue, ta = spec.tissue, spec.target_assay
os.environ["TARGET_ASSAY"] = ta
import run05c as C, run11 as R11
from frost.data_prep import prepare_pair_representations
from frost.io import load_recoverable_classes
from frost.baselines import compute_mix_ref_indices
from frost.metrics import build_scib_eval_indices, compute_scib_v2, transferred_labels, balanced_accuracy_on_groups, pick_holdout_subset
from frost.config import FROST_HYPERPARAMS

ROOTS = {"dlpfc": "/tmp/dl_dlpfc", "nsclc": "/tmp/o01c", "cvhrtah1": "/tmp/hrt_ah1", "cvhrtah6": "/tmp/hrt_ah6", "cvhrtav14": "/tmp/hrt_av14", "cvhrtd8": "/tmp/hrt_d8", "coad": "/tmp/coad_sub", "ov": "/tmp/ov_sub", "hcc": "/tmp/hcc_sub"}
root = ROOTS.get(tissue, "/tmp/o01c" if tissue.startswith("cvt") else None)
MAPS = os.environ.get("MAPS_DIR", "/tmp/o05v"); OUT = os.environ.get("OUT", "/tmp/val05a"); os.makedirs(OUT, exist_ok=True)
print("scib_metrics", sm.__version__, "| pair", spec.paper_name, "| root", root, flush=True)
ctx = prepare_pair_representations(tissue, q_assay, ta, rep, out_dir=f"/tmp/val05a_ctx_{int(sys.argv[1]):02d}", roots=[root], need_niche=False)
Fx, H = ctx["Fx"], ctx["split_q"]["H"]
lq, lr = ctx["obs_q"]["label"].to_numpy(str), ctx["obs_r"]["label"].to_numpy(str)
cg, _, _, ref = compute_mix_ref_indices(ctx["lab_q_c"], H, ctx["lab_r_c"], n_mix=6000, n_ref=20000, seed=0)
rec = load_recoverable_classes(tissue, f"{tissue}:{spec.combo}", target_assay=ta, roots=[root], generate_if_missing=True)
S = rec if rec is not None else sorted(set(lq[H]) & set(lr))
use_coarse = len(S) < 3
ls, lt = (ctx["lab_q_c"], ctx["lab_r_c"]) if use_coarse else (lq, lr)
G = cg if use_coarse else S
print("S_shared", S, "use_coarse", use_coarse, "n_H", len(H), flush=True)
prefix = f"{tissue}__{spec.combo.replace('/', '_')}"


def find_map(arm):
    sfx = "" if arm in ("raw", "center", "CORAL", "MNN-ref") else "_s0"
    hits = glob.glob(os.path.join(MAPS, "**", f"{prefix}__{arm}{sfx}.npy"), recursive=True)
    return hits[0] if hits else None


mu = Fx.mean(0)
ds = {"lab": lq, "lab_c": ctx["lab_q_c"], "H": H}; dx = {"lab": lr, "lab_c": ctx["lab_r_c"]}
C.TARGET = ta
C.N_BOOT = 2   # bootstrap CI is not compared; point estimates are computed before it
idx_s_o, idx_t_o = R11.build_eval_idx({**ds, "lab": ls}, {**dx, "lab": lt}, G)
idx_s_r, idx_t_r = build_scib_eval_indices(H, ls, lt, G, n_max=int(FROST_HYPERPARAMS["n_max_class_scib"]), seed=0)
same_idx = bool(np.array_equal(idx_s_o, idx_s_r) and np.array_equal(idx_t_o, idx_t_r))
q_eval = H[np.isin(np.asarray(ls)[H], list(G))]
res = {"pair": spec.paper_name, "use_coarse": use_coarse, "S": list(S), "same_eval_idx": same_idx, "arms": {}}
for arm in ARMS_CANONICAL:
    fp = find_map(arm)
    if fp is None:
        print("MISSING map", arm, flush=True); continue
    Fs = np.load(fp).astype(np.float32)
    t0 = time.time()
    mp = R11.metrics_pack(Fs, Fx, ls, lt, idx_s_o, idx_t_o)
    ev = C.cross_assay_ci(q_assay, {q_assay: ds, ta: dx}, {arm: {q_assay: Fs - mu, ta: Fx - mu}}, S)[arm]
    t1 = time.time()
    rl = compute_scib_v2(Fs, Fx, ls, lt, idx_s_r, idx_t_r, scib_k=90, seed=0)
    pred = transferred_labels(Fs, Fx, ref, lt, q_eval, k=15)
    xr = balanced_accuracy_on_groups(np.asarray(ls)[q_eval], pred, G)
    xo = ev["xfer_coarse" if use_coarse else "xfer_S"]
    comp = ("nmi", "ari", "clisi", "asw", "iso_labels", "bio_v2")
    o = {k: mp[k] for k in comp}; o["xfer"] = xo
    r = {k: rl[k] for k in comp}; r["xfer"] = xr
    res["arms"][arm] = {"orig": o, "rel": r, "map": os.path.basename(fp), "sec_orig": round(t1 - t0), "sec_rel": round(time.time() - t1)}
    bad = [k for k in o if abs(float(o[k]) - float(r[k])) > 0]
    print(f"[{spec.paper_name} | {arm:11s}] bio_v2 o={o['bio_v2']:.4f} r={r['bio_v2']:.4f} xfer o={xo:.4f} r={xr:.4f} | unequal: {bad or '-'} | {round(t1-t0)}s+{round(time.time()-t1)}s", flush=True)
    json.dump(res, open(os.path.join(OUT, f"pair_{int(sys.argv[1]):02d}.json"), "w"), indent=1, default=float)
