"""hrtav14, FULL size but ONLY the cheap transfer/spatial step (no scIB): effect of the ~1e-4 PCA noise of Fx (recomputed in env a/b/c) on xfer_main, st_ari, pas_abs_dev, pas_pred for the 8 arms.
Run in the fds_arm env, 1 thread, nice 19. Compares with paper/notes/per_seed_25pairs.csv seed 0 and with 05a v3 (Kaggle)."""
import os, sys, glob, json
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[k] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import numpy as np, pandas as pd
from frost.config import BENCHMARK_25_PAIRS, ARMS_CANONICAL, FROST_HYPERPARAMS
from frost.data_prep import prepare_pair_representations
from frost.io import load_recoverable_classes
from frost.baselines import compute_mix_ref_indices
from frost.metrics import transferred_labels, balanced_accuracy_on_groups, compute_spatial_metrics, pick_holdout_subset
pi = 5; spec = BENCHMARK_25_PAIRS[pi]; q_assay, rep = spec.combo.split("/"); tissue, ta = spec.tissue, spec.target_assay
ctx = prepare_pair_representations(tissue, q_assay, ta, rep, out_dir="/tmp/envswap_ctx_05", roots=["/tmp/hrt_av14"], need_niche=False)
H = ctx["split_q"]["H"]; lq, lr = ctx["obs_q"]["label"].to_numpy(str), ctx["obs_r"]["label"].to_numpy(str)
cg, _, _, ref = compute_mix_ref_indices(ctx["lab_q_c"], H, ctx["lab_r_c"], n_mix=6000, n_ref=20000, seed=0)
rec = load_recoverable_classes(tissue, f"{tissue}:{spec.combo}", target_assay=ta, roots=["/tmp/hrt_av14"], generate_if_missing=True)
S = rec if rec is not None else sorted(set(lq[H]) & set(lr)); G = S
q_eval = H[np.isin(lq[H], list(G))]; xy = np.asarray(ctx["xy_q"])
old = pd.read_csv(os.path.join(HERE, "..", "..", "..", "paper", "notes", "per_seed_25pairs.csv")); old = old[(old.seed == 0) & (old.pair == spec.paper_name)].set_index("arm")
new = pd.read_csv("/tmp/o05av3/out_metrics/metrics_25pairs_seed0.csv"); new = new[new.pair == spec.paper_name].set_index("arm")
FX = {t: np.load(os.path.join(HERE, "results_pca", f"{t}.npz"))["Fx"] for t in "abc"}
rows = []
for arm in ARMS_CANONICAL:
    sfx = "" if arm in ("raw", "center", "CORAL", "MNN-ref") else "_s0"
    Fs = np.load(glob.glob(f"/tmp/o05v/**/cvhrtav14__q_pca__{arm}{sfx}.npy", recursive=True)[0]).astype(np.float32)
    r = {"arm": arm, "old_xfer": old.loc[arm, "xfer_main"], "v3_xfer": new.loc[arm, "xfer_main"], "old_st": old.loc[arm, "st_ari"], "v3_st": new.loc[arm, "st_ari"],
         "old_pas": old.loc[arm, "pas_abs_dev"], "v3_pas": new.loc[arm, "pas_abs_dev"]}
    for t in "abc":
        pred = transferred_labels(Fs, FX[t], ref, lr, q_eval, k=15)
        r[f"xfer_{t}"] = round(balanced_accuracy_on_groups(lq[q_eval], pred, G), 4)
        sp = compute_spatial_metrics(Fs, FX[t], ref, lr, lq, xy, pick_holdout_subset(H, 10000, 0), r_max_um=spec.r_max_um)
        r[f"st_{t}"] = sp["st_ari"]; r[f"pas_{t}"] = sp["pas_abs_dev"]
    rows.append(r)
df = pd.DataFrame(rows); pd.set_option("display.width", 250); print(df.to_string(index=False))
df.to_csv(os.path.join(HERE, "results_pca", "hrtav14_fx_effect_full.csv"), index=False)
