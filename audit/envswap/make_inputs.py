"""Mac (fds_arm env): saves the SMALL shared inputs for the env-swap experiment: 1500 q + 1500 r cells (fixed seed 0) per pair, arms raw/center/MNN-ref/FROST_1.0.5.
Usage: make_inputs.py <pair_idx>  (run nice -n 19, threads=1). Output: inputs/pair_XX.npz (+ meta json)."""
import os, sys, json
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[k] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import glob, numpy as np
from frost.config import BENCHMARK_25_PAIRS
from frost.data_prep import prepare_pair_representations
from frost.io import load_recoverable_classes
from frost.baselines import compute_mix_ref_indices
pi = int(sys.argv[1]); spec = BENCHMARK_25_PAIRS[pi]; q_assay, rep = spec.combo.split("/"); tissue, ta = spec.tissue, spec.target_assay
ROOTS = {"cvhrtah6": "/tmp/hrt_ah6", "cvhrtav14": "/tmp/hrt_av14", "coad": "/tmp/coad_sub"}
root = ROOTS.get(tissue, "/tmp/o01c"); MAPS = "/tmp/o05v"; NQ = NR = 1500
ctx = prepare_pair_representations(tissue, q_assay, ta, rep, out_dir=f"/tmp/envswap_ctx_{pi:02d}", roots=[root], need_niche=False)
Fx_f, Hf = ctx["Fx"], ctx["split_q"]["H"]
lq_f, lr_f = ctx["obs_q"]["label"].to_numpy(str), ctx["obs_r"]["label"].to_numpy(str)
rec = load_recoverable_classes(tissue, f"{tissue}:{spec.combo}", target_assay=ta, roots=[root], generate_if_missing=True)
S_full = rec if rec is not None else sorted(set(lq_f[Hf]) & set(lr_f))
rng = np.random.RandomState(0)
sel_q = np.sort(rng.choice(len(lq_f), min(NQ, len(lq_f)), replace=False)); sel_r = np.sort(rng.choice(len(lr_f), min(NR, len(lr_f)), replace=False))
isH = np.zeros(len(lq_f), bool); isH[Hf] = True; H = np.where(isH[sel_q])[0]
lq, lr = lq_f[sel_q], lr_f[sel_r]; lqc, lrc = np.asarray(ctx["lab_q_c"])[sel_q], np.asarray(ctx["lab_r_c"])[sel_r]
S = [c for c in S_full if c in set(lq[H]) and c in set(lr)]
use_coarse = len(S) < 3
cg, _, _, ref_r = compute_mix_ref_indices(lqc, H, lrc, n_mix=300, n_ref=1000, seed=0)
prefix = f"{tissue}__{spec.combo.replace('/', '_')}"; arms = {}
for arm in ("raw", "center", "MNN-ref", "FROST_1.0.5"):
    sfx = "" if arm in ("raw", "center", "CORAL", "MNN-ref") else "_s0"
    arms[f"F_{arm}"] = np.load(glob.glob(os.path.join(MAPS, "**", f"{prefix}__{arm}{sfx}.npy"), recursive=True)[0]).astype(np.float32)[sel_q]
os.makedirs(os.path.join(HERE, "inputs"), exist_ok=True)
np.savez(os.path.join(HERE, "inputs", f"pair_{pi:02d}.npz"), sel_q=sel_q, sel_r=sel_r, H=H, Fx=Fx_f[sel_r], xy=np.asarray(ctx["xy_q"])[sel_q], lq=lq, lr=lr, lqc=lqc, lrc=lrc,
         ref_r=ref_r, S=np.array(S, dtype=str), cg=np.array(list(cg), dtype=str), use_coarse=np.array(use_coarse), r_max=np.array(spec.r_max_um), **arms)
json.dump({"pair": spec.paper_name, "n_q": int(len(sel_q)), "n_H": int(len(H)), "n_r": int(len(sel_r)), "S": S, "use_coarse": bool(use_coarse), "r_max": spec.r_max_um}, open(os.path.join(HERE, "inputs", f"pair_{pi:02d}.json"), "w"))
print(f"pair {pi} {spec.paper_name}: q={len(sel_q)} H={len(H)} r={len(sel_r)} S={S} coarse={use_coarse}", flush=True)
