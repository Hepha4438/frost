"""Local (Mac, CPU) diagnostic for 07a: ORIGINAL imp_runner/imp_zero_leak steps vs RELEASE downstream_imputation steps.

Same process, same env (OMP/MKL/OPENBLAS=4, NN_JOBS=4, set BEFORE numpy import), same real lite/full data, fold 0.
Compares intermediate arrays in the order they are produced and prints the first differing one.
Does not modify release code. Original code = bundle of kernel 165 (research/scripts + downstream/imputation/src).

Usage (see README at bottom of audit md):
  python audit/diag_07a_local.py nsclc      # lung13 -> nsclc_ref
  python audit/diag_07a_local.py hrtav14    # cvhrtav14 q -> ref
Env: DIAG_STAGES=data,split,pca,aux,niche,stage2,metric,usher,em  (default: all but usher,em), DIAG_FOLD=0.
USHER/EM on CPU are slow; the ORIGINAL usher_orig_worker hard-codes device="cuda", so the CPU copy below changes only that.
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NN_JOBS"):
    os.environ[_k] = "4"
os.environ["PYTHONUNBUFFERED"] = "1"
import sys, time, traceback, warnings
warnings.simplefilter("ignore")

WHAT = sys.argv[1] if len(sys.argv) > 1 else "nsclc"
ROOT = os.environ.get("DIAG_ROOT", "/tmp/diag_local")
ORIG = f"{ROOT}/root/kaggle/working"                      # extracted bundle of kernel 165 (original code)
REL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # frost_release/
DATA = f"{ROOT}/data"
REPO = os.path.dirname(REL)                               # FDS repo root
CFG = {"nsclc": dict(tissue="nsclc", pair="lung13", target="nsclc_ref", rmax="100.0"),
       "hrtav14": dict(tissue="cvhrtav14", pair="q", target="ref", rmax="200.0")}[WHAT]
TISSUE, PAIR, TARGET = CFG["tissue"], CFG["pair"], CFG["target"]
FOLD = int(os.environ.get("DIAG_FOLD", "0"))
DEV = os.environ.get("DIAG_DEVICE", "cpu")
STAGES = set(os.environ.get("DIAG_STAGES", "data,split,pca,aux,niche,stage2,metric").split(","))
OUTD = f"{ROOT}/out_{WHAT}"; os.makedirs(OUTD, exist_ok=True)

os.environ.update({
    "TISSUE": TISSUE, "TARGET_ASSAY": TARGET, "COMBOS_ALL": f"{PAIR}/pca", "RUN_PREFIX": "99", "SKIP_INPUT_CHECK": "1",
    "SKETCH": "4300", "USHER_ITERS": "25", "N_ITERS": "10", "MAX_T": "8600", "MAX_H": "10000", "N_Q_EVAL": "10000",
    "N_REF": "20000", "MIN_DET": "0.05", "FINAL_FLOOR": "200", "RESCORE_ONLY": "1", "RESUME": "0", "R_MAX_UM": CFG["rmax"],
    "BIN_SIZES_UM": "100,200", "MIN_CELLS_BIN": "5",
    "LITE_DIR": f"{DATA}/scen1_{TISSUE}_lite", "FULL_DIR": f"{DATA}/scen1_{TISSUE}", "EMB_SCGPT": f"{DATA}/emb_scgpt",
    "FROST_INPUT_ROOT": DATA, "FROST_WORK_DIR": OUTD,
    "USHER_DIR": f"{ORIG}/usher", "USHER_ORIG_DIR": f"{ORIG}/usher_orig", "OUT_DIR_IMP": OUTD,
    "OUT_DIR": OUTD, "OUT_DIR_5": OUTD, "OUT_DIR_5C": OUTD, "OUT_DIR_17": OUTD, "OUT_DIR_23C": OUTD, "OUT_DIR_31": OUTD, "OUT_DIR_45": OUTD,
    "OUT_DIR_B": OUTD, "MPLBACKEND": "Agg",
})
# ORIGINAL code hard-codes device="cuda" (run20.py:86,95; imp_zero_leak.py:276,330; usher_orig_worker.py). Work on a COPY (/tmp) where only the
# device STRING is replaced by DEV (logic unchanged). Every replaced line is printed.
import shutil, re
ORIGDEV = f"{ROOT}/orig_{DEV}/kaggle/working"
if not os.path.isdir(ORIGDEV):
    shutil.copytree(ORIG, ORIGDEV, ignore=shutil.ignore_patterns("__pycache__"))
def _devpatch(fn, old, new):
    fp = f"{ORIGDEV}/{fn}"; t = open(fp).read()
    if new in t and old not in t: return
    assert old in t, (fn, old); open(fp, "w").write(t.replace(old, new)); print(f"[DEVPATCH] {fn}: {old!r} -> {new!r}", flush=True)
_devpatch("run20.py", 'device="cuda", verbose=False)', f'device="{DEV}", verbose=False)')
_devpatch("run20.py", ".astype(np.float32)).cuda()", f'.astype(np.float32)).to("{DEV}")')
_devpatch("imp_zero_leak.py", 'dev = "cuda" if torch.cuda.is_available() else "cpu"', f'dev = "{DEV}"')
if DEV == "mps":
    _devpatch("imp_zero_leak.py", "torch.cuda.synchronize()", "torch.mps.synchronize()")
ORIG = ORIGDEV
os.environ["USHER_DIR"] = f"{ORIG}/usher"; os.environ["USHER_ORIG_DIR"] = f"{ORIG}/usher_orig"
sys.path[:0] = [ORIG, f"{ORIG}/usher", REL]

import numpy as np, pandas as pd, scipy.sparse as sp
import threadpoolctl
print("[ENV] numpy", np.__version__, "| BLAS threads", [(d["internal_api"], d["num_threads"]) for d in threadpoolctl.threadpool_info()], flush=True)
import torch
if DEV == "mps" and os.environ.get("DIAG_ALIAS", "1") == "1":
    torch.cuda.synchronize = lambda *a, **k: torch.mps.synchronize(); torch.cuda.empty_cache = lambda: torch.mps.empty_cache()
    print("[ALIAS] torch.cuda.synchronize/empty_cache -> torch.mps (release stage2.py:209/216 call torch.cuda.* when dev != cpu)", flush=True)
sys.argv = ["imp_runner.py"]
import imp_runner as IR                                   # ORIGINAL (main() not executed)
IM, IZL, R45, R31, R23C, R21, R17, R, B, C, M, R8 = IR.IM, IR.IZL, IR.R45, IR.R31, IR.R23C, IR.R21, IR.R17, IR.R, IR.B, IR.C, IR.M, IR.R8
from frost.io import load_lite_assay, load_full_assay, load_full_obs_origin, make_checkerboard_split
from frost.downstream_imputation import (prepare_imputation_folds, pca_cell_masked, maux_lr_masked, precompute_niche_shared_from_arrays,
                                         niche_pca_from_cache, knn_impute_multi_k, compute_li2022_metrics, round_usher_map_fp16)
from frost.baselines import compute_auxiliary_celltype_probs, sample_stratified_target_with_floor
from frost.em.aligner import run_frost_stage1
from frost.em.upstream_usher import run_upstream_usher
from frost.stage2 import apply_frost_105

FIRST = []
def cmp(name, a, b):
    if sp.issparse(a): a = a.toarray()
    if sp.issparse(b): b = b.toarray()
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        st, md = "SHAPE", f"{a.shape} vs {b.shape}"
    elif a.dtype.kind in "OUS" or b.dtype.kind in "OUS":
        st, md = ("EQUAL" if (a.astype(str) == b.astype(str)).all() else "DIFF"), ""
    else:
        eq = np.array_equal(a, b)
        d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0
        st, md = ("EQUAL" if eq else "DIFF"), f"maxabs={d:.3e} frac_diff={float((a != b).mean()):.4f}"
    print(f"[CMP] {name:34s} {st:6s} {md}", flush=True)
    if st != "EQUAL" and not FIRST: FIRST.append(name)
    return st == "EQUAL"

t0 = time.time()
def L(m): print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
def stage(name):
    def deco(fn):
        if name in STAGES:
            try: fn()
            except Exception:
                print(f"[STAGE-ERROR] {name}:", traceback.format_exc()[-1500:], flush=True)
        return fn
    return deco

print("[CFG]", WHAT, TISSUE, PAIR, TARGET, "SKETCH", C.SKETCH, "N_ITERS", C.N_ITERS, "USHER_ITERS", IR.USHER_ITERS, "R_MAX_UM", R45.R_MAX_UM, "FLOOR", IR.FLOOR, "K_AUX", R17.K_AUX, "stages", sorted(STAGES), flush=True)
S = {}   # shared state between stages

# ============ data (original run04.load_assay vs release load_lite_assay)
Xs, obs_s, var_s, _ = R.load_assay(PAIR)
Xx, obs_x, var_x, _ = R.load_assay(TARGET)
rXq, robs_q, rvar_q, rxy_q = load_lite_assay(TISSUE, PAIR, reorder_to_emb=True)
rXr, robs_r, rvar_r, rxy_r = load_lite_assay(TISSUE, TARGET, reorder_to_emb=True)
print("[INFO] orig lite shapes", Xs.shape, Xx.shape, "| release lite shapes", rXq.shape, rXr.shape, flush=True)
if "data" in STAGES:
    cmp("lite_q X", Xs, rXq); cmp("lite_r X", Xx, rXr)
    cmp("lite_q obs index", obs_s.index.astype(str).to_numpy(), robs_q.index.astype(str).to_numpy())
    cmp("lite_r obs index", obs_x.index.astype(str).to_numpy(), robs_r.index.astype(str).to_numpy())
    cmp("lite_q label", obs_s["label"].to_numpy(), robs_q["label"].to_numpy()); cmp("lite_r label", obs_x["label"].to_numpy(), robs_r["label"].to_numpy())
    cmp("lite_q xy", obs_s[["x", "y"]].to_numpy(), robs_q[["x", "y"]].to_numpy()); cmp("lite_r xy", obs_x[["x", "y"]].to_numpy(), robs_r[["x", "y"]].to_numpy())
    cmp("lite_q var symbol", var_s["symbol"].astype(str).to_numpy(), rvar_q["symbol"].astype(str).to_numpy())
    cmp("lite_r var symbol", var_x["symbol"].astype(str).to_numpy(), rvar_r["symbol"].astype(str).to_numpy())
    cmp("lite_q total_counts", obs_s["total_counts"].to_numpy(), robs_q["total_counts"].to_numpy())
    cmp("lite_r total_counts", obs_x["total_counts"].to_numpy(), robs_r["total_counts"].to_numpy())
L("data compared")

# ============ split / cap / Q / ref / folds
lab_s_full = obs_s["label"].to_numpy().astype(str); lab_x_full = obs_x["label"].to_numpy().astype(str)
split_full, _ = B.make_split(obs_s, PAIR)
origin_q = load_full_obs_origin(TISSUE, PAIR)
print("[INFO] release origin_q", origin_q, "| orig full_origin", getattr(B, "full_origin", lambda a: None)(PAIR), flush=True)
rsplit = make_checkerboard_split(robs_q[["x", "y"]].to_numpy(dtype=np.float64), tile_um=500.0, origin=origin_q)
cmp("split T/H", split_full, rsplit["split"])
kept_q = IZL.tile_preserving_cap(obs_s, lab_s_full, split_full, PAIR, max_T=IR.MAX_T, max_H=IR.MAX_H)
obs_q_xy = robs_q.copy(); obs_q_xy["x"] = rxy_q[:, 0]; obs_q_xy["y"] = rxy_q[:, 1]
prep = prepare_imputation_folds(rXq, rvar_q, obs_q_xy, rsplit["split"], rXr, rvar_r, robs_r, n_folds=5, min_det=0.05)
cmp("kept_q (cap)", kept_q, prep["kept_q"])
Xs_cap = Xs[kept_q].tocsr(); obs_s_cap = obs_s.iloc[kept_q]; lab_s = lab_s_full[kept_q]; split = split_full[kept_q]
T_idx = np.where(split == "T")[0]; H_idx = np.where(split == "H")[0]; Q_idx = B.pick(H_idx, IR.N_Q_EVAL)
cmp("T_idx", T_idx, prep["T_idx"]); cmp("H_idx", H_idx, prep["H_idx"]); cmp("Q_idx", Q_idx, prep["Q_idx"])
ref_idx = np.sort(np.random.RandomState(0).choice(len(lab_x_full), min(20000, len(lab_x_full)), replace=False))
cmp("ref_idx", ref_idx, prep["ref_idx"])
classes = np.array(sorted(set(lab_x_full))); cmp("classes", classes, prep["classes"])
ix_all, is_all, G_all = R8.gene_cols(var_x, var_s); G_arr = np.asarray(G_all)
cmp("ix_all", ix_all, prep["ix_all"]); cmp("is_all", is_all, prep["is_all"]); cmp("G_arr", G_arr, prep["G_arr"])
Ys_all = R.lognorm(Xs_cap[:, is_all]); Yx_all = R.lognorm(Xx[:, ix_all])
cmp("Ys_all", Ys_all, prep["Ys_all"]); cmp("Yx_all", Yx_all, prep["Yx_all"])
det_q = np.asarray((Ys_all[Q_idx] > 0).mean(0)).ravel(); det_r = np.asarray((Yx_all[ref_idx] > 0).mean(0)).ravel()
sel = np.where((det_q >= 0.05) & (det_r >= 0.05))[0]
folds_sel = [sel[fl] for fl in np.array_split(np.random.RandomState(0).permutation(len(sel)), 5)]
cmp("sel", sel, prep["sel"]); cmp(f"fold{FOLD} genes", folds_sel[FOLD], prep["folds_sel"][FOLD])
L("split/cap/folds compared")

fold_sel = folds_sel[FOLD]
keep_mask = np.ones(len(G_all), dtype=bool); keep_mask[fold_sel] = False
ix_keep = ix_all[keep_mask]; is_keep = is_all[keep_mask]
r_ix_keep = prep["ix_all"][keep_mask]; r_is_keep = prep["is_all"][keep_mask]
dx = {"lab": lab_x_full, "lab_c": B.to_coarse(lab_x_full)}
ds_cap = {"lab": lab_s, "lab_c": B.to_coarse(lab_s), "T": T_idx, "H": H_idx}
xy_s = obs_s_cap[["x", "y"]].to_numpy(dtype=np.float64); xy_x = obs_x[["x", "y"]].to_numpy(dtype=np.float64)
r_xy_s = prep["obs_s_cap"][["x", "y"]].to_numpy(dtype=np.float64)
cmp("xy_s (capped query)", xy_s, r_xy_s)

# ============ PCA representation (fold masked)
Fx_pca, Fs_pca = IZL.pca_cell_masked(Xx, Xs_cap, ix_keep, is_keep, R)
rFx_pca, rFs_pca = pca_cell_masked(rXr, prep["Xs_cap"], r_ix_keep, r_is_keep, n_hvg=2000, n_pc=50, seed=0)
cmp("Fx_pca", Fx_pca, rFx_pca); cmp("Fs_pca", Fs_pca, rFs_pca)
Fs_rep, Fx_rep = Fs_pca, Fx_pca
mu_ref = Fx_rep.mean(0)
L("PCA compared")

# ============ USHER inputs
P_lr = IZL.maux_lr_masked(Xs_cap, var_s, Xx, var_x, ix_keep, is_keep, dx["lab"], classes, R, C)
rP_lr = maux_lr_masked(prep["Xs_cap"], rXr, r_ix_keep, r_is_keep, robs_r["label"].to_numpy().astype(str), prep["classes"])
cmp("P_lr", P_lr, rP_lr)
lab_lr = classes[P_lr.argmax(1)]
tgt_usher = R21.strat_target_floor(lab_lr[T_idx], dx["lab"], floor=IR.FLOOR)
rtgt_usher = sample_stratified_target_with_floor(lab_lr[T_idx], dx["lab"], floor=200, n_tgt=20000, seed=1)
cmp("tgt_usher", tgt_usher, rtgt_usher)

# ============ FROST inputs
lab_def, P_def, _ = R21.aux_center(Fs_rep, Fx_rep, ds_cap, dx, classes, R17.K_AUX)
rP_def, rlab_def = compute_auxiliary_celltype_probs(Fs_rep, Fx_rep, T_idx, dx["lab"], classes, k=15)
cmp("P_def", P_def, rP_def); cmp("lab_def", lab_def, rlab_def)
tgt_frost = R21.strat_target_floor(lab_def[T_idx], dx["lab"], floor=IR.FLOOR)
rtgt_frost = sample_stratified_target_with_floor(rlab_def[T_idx], dx["lab"], floor=200, n_tgt=20000, seed=1)
cmp("tgt_frost", tgt_frost, rtgt_frost)
L("aux compared")

S.update(dict(niche_ok=False))
@stage("niche")
def _niche():
    full_rel_s = R.FULL_REL.get(PAIR, f"{PAIR}_tx/transcriptome/adata.h5ad"); full_rel_x = R.FULL_REL.get(TARGET, f"{TARGET}_tx/transcriptome/adata.h5ad")
    nx_all, ns_all = IZL.precompute_niche_shared(R.FULL, full_rel_s, full_rel_x, obs_s_cap.index.astype(str), obs_x.index.astype(str), G_arr.tolist(), R, k=15)
    fq = load_full_assay(TISSUE, PAIR); fr = load_full_assay(TISSUE, TARGET)
    print("[INFO] full_q", None if fq is None else fq[0].shape, "full_r", None if fr is None else fr[0].shape, flush=True)
    rnx, rns = precompute_niche_shared_from_arrays(fq[0], fq[1].index, fq[2], fq[3], fr[0], fr[1].index, fr[2], fr[3],
                                                   prep["obs_s_cap"].index.astype(str), robs_r.index.astype(str), prep["G_arr"].tolist(), k=15)
    cmp("niche counts ref (nx_all)", nx_all, rnx); cmp("niche counts qry (ns_all)", ns_all, rns)
    niche_s, niche_x = IZL.niche_pca_from_cache(nx_all, ns_all, keep_mask, R8)
    rniche_s, rniche_x = niche_pca_from_cache(rnx, rns, keep_mask, n_hvg=2000, n_pcs=50, seed=0)
    cmp("niche_s PCA", niche_s, rniche_s); cmp("niche_x PCA", niche_x, rniche_x)
    sn = float(np.mean(np.linalg.norm(Fx_rep, axis=1))) / max(float(np.mean(np.linalg.norm(niche_x, axis=1))), 1e-8)
    S["F_ss"] = np.hstack([Fs_rep, sn * niche_s]).astype(np.float32); S["F_tt"] = np.hstack([Fx_rep, sn * niche_x]).astype(np.float32)
    rsn = float(np.mean(np.linalg.norm(Fx_rep, axis=1))) / max(float(np.mean(np.linalg.norm(rniche_x, axis=1))), 1e-8)
    rF_ss = np.hstack([Fs_rep, rsn * rniche_s]).astype(np.float32); rF_tt = np.hstack([Fx_rep, rsn * rniche_x]).astype(np.float32)
    cmp("F_ss", S["F_ss"], rF_ss); cmp("F_tt", S["F_tt"], rF_tt)
    S["niche_ok"] = True
    L("niche compared")

dep_s_k = np.asarray(Xs_cap[:, is_keep].sum(1)).ravel().astype(np.float64)
dr_x = float(np.median(np.asarray(Xx[:, ix_keep].sum(1)).ravel()))
r_dep_s_k = np.asarray(prep["Xs_cap"][:, r_is_keep].sum(1)).ravel().astype(np.float64)
r_dr_x = float(np.median(np.asarray(rXr[:, r_ix_keep].sum(1)).ravel()))
cmp("dep_s_k", dep_s_k, r_dep_s_k); print(f"[INFO] dr_x orig={dr_x!r} release={r_dr_x!r}", flush=True)

# ============ stage-1 maps (slow on CPU; original worker patched ONLY for device="cuda"->"cpu")
def usher_orig_cpu(Fs, T, P_aux, Fx, tgt, lab_x, classes_, seed):
    import random, torch, anndata as ad, inspect
    sys.path.insert(0, os.environ["USHER_ORIG_DIR"])
    for m in ("graph_utils", "m_step_utils", "e_step_utils", "model_utils", "celltype_utils", "gs_utils", "geosketch_standalone", "run_usher"):
        sys.modules.pop(m, None)
    import run_usher as U
    os.environ["USHER_SEED"] = str(seed); os.environ["USHER_EM_WORKERS"] = "4"
    os.environ.pop("USHER_ID_MODE", None); os.environ["USHER_LAMBDA_ID"] = "0"
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cmap = {c: i for i, c in enumerate(classes_)}
    Pt = np.zeros((len(tgt), len(classes_)), dtype=np.float32); Pt[np.arange(len(tgt)), [cmap[c] for c in lab_x[tgt]]] = 1.0
    a = ad.AnnData(X=Fs[T], obs=pd.DataFrame(index=[f"s{i}" for i in T])); b = ad.AnnData(X=Fx[tgt], obs=pd.DataFrame({"ct": lab_x[tgt]}, index=[f"t{i}" for i in tgt]))
    a.obs["ct"] = "unknown"; a.obsm["X_celltype_probs"] = P_aux[T]; b.obsm["X_celltype_probs"] = Pt
    model, _, _, T_full, mean, std = U.align_features_fgw(
        a, b, e_step_method="fgw", m_step_method="global", sampling_strategy="celltype", sketch_size=min(4300, len(T), len(tgt)),
        sketch_obsm_key="X_none", use_stratified_pairing=True, stratified_pairing_fix=True, cell_type_col="ct", celltype_probs_layer="X_celltype_probs",
        alpha=0.3, gamma=0.4, epsilon=0.05, knn_k=30, metric="cosine", m_step_metric="euclidean", lambda_cross=0.9, lambda_var=0.1,
        entropy_percentile=90.0, confidence_percentile=10.0, use_linear_assignment=True, steps_per_iter=100, lr=1e-3,
        n_iters=IR.USHER_ITERS, hidden_dim=512, device=DEV, verbose=False)
    with torch.no_grad():
        model.eval(); x = torch.from_numpy(Fs)
        y = model((x - mean) / std) * std + mean if mean is not None else model(x)
        return y.cpu().numpy().astype(np.float16).astype(np.float32)

F_u = None; rF_u_g = {}
@stage("usher")
def _usher():
    global F_u
    F_u = usher_orig_cpu(Fs_rep, T_idx, P_lr, Fx_rep, tgt_usher, dx["lab"], classes, 0)
    rF_u, _ = run_upstream_usher(Fs_rep, T_idx, P_lr, Fx_rep, tgt_usher, dx["lab"], classes, seed=0, upstream_base_dir=f"{OUTD}/usher_upstream", device=DEV)
    cmp("F_usher raw float32 (release, no rounding) vs orig fp16-roundtrip", F_u, rF_u)
    rF_u = round_usher_map_fp16(rF_u)                       # what run_zero_leak_cv_pair now feeds to kNN
    rF_u_g["v"] = rF_u
    cmp("F_usher (orig fp16 roundtrip vs release + round_usher_map_fp16)", F_u, rF_u); L("USHER compared")
    np.save(f"{OUTD}/F_usher_orig.npy", F_u)
    truth_Q = Ys_all[Q_idx][:, fold_sel].toarray().astype(np.float32); Yr_fold = Yx_all[ref_idx][:, fold_sel].tocsr(); Fr_eval = Fx_rep[ref_idx]
    pO = IM.knn_impute_multi_k(F_u[Q_idx], Fr_eval, Yr_fold, mu_ref, ks=(10,))[10]; pR = knn_impute_multi_k(rF_u[Q_idx], Fr_eval, Yr_fold, mu_ref, ks=(10,))[10]
    cmp("USHER pred_Q", pO, pR)
    mO = IM.compute_li2022_metrics(truth_Q, pO); mR = compute_li2022_metrics(truth_Q, pR)
    for k in ("pcc", "ssim", "rmse", "js"): cmp(f"USHER metric {k}", mO[k], mR[k])
    print(f"[INFO] USHER cell PCC median orig={np.nanmedian(mO['pcc']):.6f} release={np.nanmedian(mR['pcc']):.6f}", flush=True)

F0 = None
@stage("em")
def _em():
    global F0
    if not S.get("niche_ok"): raise RuntimeError("niche stage must run first")
    cx_fold = {"Fs": Fs_rep, "Fx": Fx_rep, "ds": ds_cap, "dx": dx, "P_def": P_def, "pctx": {"classes": classes}}
    F0, _, _ = R31.usher_struct(cx_fold, tgt_frost, 0, S["F_ss"], S["F_tt"], lam=0.3)
    rF0, _ = run_frost_stage1(Fs_rep, T_idx, P_def, Fx_rep, tgt_frost, dx["lab"], classes, S["F_ss"], S["F_tt"], seed=0, device=DEV)
    np.save(f"{OUTD}/F0_orig.npy", F0); np.save(f"{OUTD}/F0_release.npy", rF0)
    cmp("F0 eb0 (same inputs)", F0, rF0); cmp("F0 eb0 fp16", F0.astype(np.float16), rF0.astype(np.float16)); L("EM compared")

@stage("em_bundle")
def _em_bundle():
    """Release run_frost_stage1 with ONLY the USHER source swapped to the bundle-165 usher/ dir (no build22 patches, no vendored _src_cuda)."""
    import frost.em.aligner as A
    F0o = F0 if F0 is not None else np.load(f"{OUTD}/F0_orig.npy")
    orig_stage = A._stage_patched_src_cuda
    bdir = f"{OUTD}/bundle165_usher"
    if not os.path.isdir(bdir): shutil.copytree(f"{ORIG}/usher", bdir, ignore=shutil.ignore_patterns("__pycache__"))
    A._stage_patched_src_cuda = lambda cpu_mode: bdir
    try:
        rF0b, _ = run_frost_stage1(Fs_rep, T_idx, P_def, Fx_rep, tgt_frost, dx["lab"], classes, S["F_ss"], S["F_tt"], seed=0, device=DEV)
    finally:
        A._stage_patched_src_cuda = orig_stage
    np.save(f"{OUTD}/F0_release_bundleusher.npy", rF0b)
    cmp("F0 orig vs release-with-bundle165-usher", F0o, rF0b)
    if os.path.exists(f"{OUTD}/F0_release.npy"): cmp("F0 release(vendored) vs release-with-bundle165-usher", np.load(f"{OUTD}/F0_release.npy"), rF0b)
    L("EM bundle compared")

# ============ stage 2 (shared F0: original EM map if computed, else a deterministic stand-in = fp16-rounded PCA map + noise-free; reported)
@stage("em_lam0")
def _em_lam0():
    """Release vendored+build22 usher, but lambda_id=0 (USHER_LAMBDA_ID=0): does F0 match original (bundle165, which has no identity term)?"""
    F0o = np.load(f"{OUTD}/F0_orig.npy")
    r, _ = run_frost_stage1(Fs_rep, T_idx, P_def, Fx_rep, tgt_frost, dx["lab"], classes, S["F_ss"], S["F_tt"], seed=0, device=DEV, cfg={"lambda_id": 0.0})
    np.save(f"{OUTD}/F0_release_lam0.npy", r)
    cmp("F0 orig vs release[lambda_id=0]", F0o, r); L("lam0 done")

@stage("em_both")
def _em_both():
    """Release staged src, but e_step_utils.py from bundle 165 AND lambda_id=0 (so m_step identity term off): equals original?"""
    import frost.em.aligner as A
    F0o = np.load(f"{OUTD}/F0_orig.npy")
    vend = A._stage_patched_src_cuda(cpu_mode=True); orig_stage = A._stage_patched_src_cuda
    d = f"{OUTD}/swap_both"
    if os.path.isdir(d): shutil.rmtree(d)
    shutil.copytree(vend, d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(f"{ORIG}/usher/e_step_utils.py", f"{d}/e_step_utils.py")
    A._stage_patched_src_cuda = lambda cpu_mode: d
    try:
        r, _ = run_frost_stage1(Fs_rep, T_idx, P_def, Fx_rep, tgt_frost, dx["lab"], classes, S["F_ss"], S["F_tt"], seed=0, device=DEV, cfg={"lambda_id": 0.0})
    finally:
        A._stage_patched_src_cuda = orig_stage
    cmp("F0 orig vs release[bundle165 e_step_utils + lambda_id=0]", F0o, r); L("both done")

@stage("em_swap")
def _em_swap():
    """Bisect: bundle-165 usher/ with ONE file replaced by the release-vendored (patched) version; compare F0 to original."""
    import frost.em.aligner as A
    F0o = np.load(f"{OUTD}/F0_orig.npy")
    vend = A._stage_patched_src_cuda(cpu_mode=True)      # release staged dir (vendored + build22 + cpu rewrite)
    orig_stage = A._stage_patched_src_cuda
    for fn in os.environ.get("DIAG_SWAP", "run_usher.py,celltype_utils.py,e_step_utils.py,m_step_utils.py,model_utils.py,struct_cache.py").split(","):
        d = f"{OUTD}/swap_{fn[:-3]}"
        if os.path.isdir(d): shutil.rmtree(d)
        shutil.copytree(f"{ORIG}/usher", d, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(f"{vend}/{fn}", f"{d}/{fn}")
        A._stage_patched_src_cuda = lambda cpu_mode, d=d: d
        try:
            r, _ = run_frost_stage1(Fs_rep, T_idx, P_def, Fx_rep, tgt_frost, dx["lab"], classes, S["F_ss"], S["F_tt"], seed=0, device=DEV)
        finally:
            A._stage_patched_src_cuda = orig_stage
        cmp(f"F0 orig vs release[bundle165 usher + release {fn}]", F0o, r); L(f"swap {fn} done")

@stage("stage2")
def _stage2():
    F0_in = F0
    if F0_in is None:
        F0_in = (Fs_rep + 0.0).astype(np.float32)   # stand-in map (no EM): stage-2 code path is still exercised on identical input
        print("[INFO] stage2 uses Fs_rep as stand-in F0 (EM stage not run); equality still tests stage-2 code", flush=True)
    gate_cache = {}
    F_em, F_105, gmeta = IZL.compute_frost_105_postproc(F0_in, Fs_rep, Fx_rep, T_idx, ref_idx, dx["lab"], xy_s, xy_x, dep_s_k, dr_x, R23C, R45, gate_cache)
    rF_em, _, rF_105, rmeta = apply_frost_105(F0_in, Fx_rep, T_idx, ref_idx, dx["lab"], xy_s, xy_x, dep_s_k, dr_x,
                                              r_max_um=float(R45.R_MAX_UM), gate_cache={}, fast_gate=True, device=DEV)
    cmp("FROST-EM Zc", F_em, rF_em); cmp("FROST 1.0.5 map", F_105, rF_105)
    print("[INFO] gate orig:", {k: v for k, v in gmeta.items() if k != "reused"}, "| release:", {k: v for k, v in rmeta.items() if not hasattr(v, "shape")}, flush=True)
    S["F_105"] = F_105; S["rF_105"] = rF_105; L("stage2 compared")

# ============ metrics on identical maps
@stage("metric")
def _metric():
    truth_Q = Ys_all[Q_idx][:, fold_sel].toarray().astype(np.float32)
    Yr_fold = Yx_all[ref_idx][:, fold_sel].tocsr()
    Fr_eval = Fx_rep[ref_idx]
    maps = {"center_map": M.base_center(Fs_rep, Fx_rep, T_idx)}
    if F_u is not None: maps["usher"] = F_u
    if "F_105" in S: maps["frost"] = S["F_105"]
    for nm, Fm in maps.items():
        pO = IM.knn_impute_multi_k(Fm[Q_idx], Fr_eval, Yr_fold, mu_ref, ks=(10,))[10]
        pR = knn_impute_multi_k(Fm[Q_idx], Fr_eval, Yr_fold, mu_ref, ks=(10,))[10]
        cmp(f"pred_Q {nm}", pO, pR)
        mO = IM.compute_li2022_metrics(truth_Q, pO); mR = compute_li2022_metrics(truth_Q, pR)
        for k in ("pcc", "ssim", "rmse", "js"): cmp(f"metric {nm} {k}", mO[k], mR[k])
        print(f"[INFO] {nm} cell PCC median orig={np.nanmedian(mO['pcc']):.6f} release={np.nanmedian(mR['pcc']):.6f}", flush=True)
    # spatial bins (rescore): REPO imp_runner (has aggregate_spatial_bins/RESCORE) vs release, full chain per map
    import importlib.util
    spec = importlib.util.spec_from_file_location("imp_runner_repo", os.path.join(REPO, "downstream/imputation/src/imp_runner.py"))
    IRR = importlib.util.module_from_spec(spec); spec.loader.exec_module(IRR)
    from frost.downstream_imputation import aggregate_spatial_bins as r_agg
    xy_eval = xy_s[Q_idx] * IRR.XY_UM_SCALE
    org = xy_eval.min(axis=0)
    for b in (100, 200):
        ot = IRR.aggregate_spatial_bins(xy_eval, truth_Q, org, b, IRR.MIN_CELLS_BIN)
        rt = r_agg(xy_eval, truth_Q, org, b, min_cells=5)
        for i_, nm_ in enumerate(("ids", "counts", "xy", "truth")): cmp(f"bins{b} {nm_}", ot[i_], rt[i_])
        for nm, Fm in maps.items():
            pO = IM.knn_impute_multi_k(Fm[Q_idx], Fr_eval, Yr_fold, mu_ref, ks=(10,))[10]
            op = IRR.aggregate_spatial_bins(xy_eval, pO, org, b, IRR.MIN_CELLS_BIN)
            rp = r_agg(xy_eval, pO, org, b, min_cells=5)
            cmp(f"bins{b} pred {nm}", op[3], rp[3])
            bo = IM.compute_li2022_metrics(ot[3], op[3]); br = compute_li2022_metrics(rt[3], rp[3])
            for k in ("pcc", "ssim", "rmse", "js"): cmp(f"binmetric{b} {nm} {k}", bo[k], br[k])
            print(f"[INFO] bin{b} {nm} PCC median orig={np.nanmedian(bo['pcc']):.6f} release={np.nanmedian(br['pcc']):.6f} nbins={len(ot[0])}", flush=True)

# ============ sensitivity: ORIGINAL rescore loads eb0 from .npy fp16 (imp_runner.py:524-528) and USHER from worker fp16 (usher_orig_worker.py:88);
# RELEASE feeds float32 F0/F_u straight in (downstream_imputation.py:623-642). Same release stage-2/kNN code, F0 float32 vs fp16-rounded.
@stage("fp16sens")
def _fp16sens():
    F0_in = F0 if F0 is not None else (Fs_rep + 0.0).astype(np.float32)
    truth_Q = Ys_all[Q_idx][:, fold_sel].toarray().astype(np.float32)
    Yr_fold = Yx_all[ref_idx][:, fold_sel].tocsr(); Fr_eval = Fx_rep[ref_idx]
    res = {}
    for tag, F0v in (("F0 float32", F0_in), ("F0 fp16-rounded", F0_in.astype(np.float16).astype(np.float32))):
        _, _, F105, _ = apply_frost_105(F0v, Fx_rep, T_idx, ref_idx, dx["lab"], xy_s, xy_x, dep_s_k, dr_x,
                                         r_max_um=float(R45.R_MAX_UM), gate_cache={}, fast_gate=True, device=DEV)
        p = knn_impute_multi_k(F105[Q_idx], Fr_eval, Yr_fold, mu_ref, ks=(10,))[10]
        m = compute_li2022_metrics(truth_Q, p); res[tag] = (F105, np.nanmedian(m["pcc"]))
        print(f"[SENS] frost 1.0.5 on {tag}: cell PCC median {res[tag][1]:.6f}", flush=True)
    cmp("F_105 float32-F0 vs fp16-F0", res["F0 float32"][0], res["F0 fp16-rounded"][0])
    print(f"[SENS] delta PCC (fp16 - float32) = {res['F0 fp16-rounded'][1] - res['F0 float32'][1]:+.6f}", flush=True)
    if F_u is not None:
        out = []
        for tag, Fm in (("usher fp16 (orig)", F_u), ("usher float32 (release)", rF_u_g.get("v"))):
            if Fm is None: continue
            p = knn_impute_multi_k(Fm[Q_idx], Fr_eval, Yr_fold, mu_ref, ks=(10,))[10]
            out.append((tag, np.nanmedian(compute_li2022_metrics(truth_Q, p)["pcc"])))
        for tag, v in out: print(f"[SENS] {tag}: cell PCC median {v:.6f}", flush=True)

print("[FIRST DIFFERING ARRAY]", FIRST[0] if FIRST else "none (all compared arrays equal)", flush=True)
