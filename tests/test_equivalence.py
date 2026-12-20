"""Equivalence test suite: ORIGINAL research code vs NEW frost_release/frost/.

Runs on the real Heart hrtd8 (PCA) pair (cvhrtd8, seed 0) downloaded from
hepha4438/150-hrtd8-prep, ngovuminh00060006/137-hrtd8-map, hepha4438/137-hrtd8-d5,
and hepha4438/144-hrtd8-base.

Usage:
    HRTD8_REF_DIR=/path/to/hrtd8_ref python test_equivalence.py
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F_
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

FDS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RELEASE_ROOT = os.path.join(FDS_ROOT, "frost_release")
RESEARCH_DIR = os.path.join(FDS_ROOT, "research", "scripts")
MALIG_DIR = os.path.join(FDS_ROOT, "downstream", "malignant")
IMP_SRC_DIR = os.path.join(FDS_ROOT, "downstream", "imputation", "src")

REF_DIR = os.environ.get("HRTD8_REF_DIR", "")
assert REF_DIR and os.path.isdir(REF_DIR), f"Set HRTD8_REF_DIR to downloaded hrtd8_ref dir (got {REF_DIR!r})"

PREP_DIR = os.path.join(REF_DIR, "prep")
MAP_DIR = os.path.join(REF_DIR, "map")
D5_DIR = os.path.join(REF_DIR, "d5")
BASE_DIR = os.path.join(REF_DIR, "base")

# Configure env BEFORE importing original research modules
os.environ["TISSUE"] = "cvhrtd8"
os.environ["RUN_PREFIX"] = "103"
os.environ["TARGET_ASSAY"] = "ref"
os.environ["COMBOS_ALL"] = "q/pca"
os.environ["LITE_DIR"] = os.path.join(PREP_DIR, "scen1_cvhrtd8_lite")
os.environ["FULL_DIR"] = os.path.join(PREP_DIR, "scen1_cvhrtd8")
os.environ["USHER_DIR"] = os.path.join(MAP_DIR, "usher")
os.environ["OUT_DIR"] = "/tmp/eq_orig_out"
os.environ["OUT_DIR_45"] = "/tmp/eq_orig_out45"
os.environ["R_MAX_UM"] = "200"
os.environ["D5_LAMS"] = "0,0.01,0.1,1,3,10,30,100"
os.environ["D5_FAST"] = "0"
os.environ["FROST_INPUT_ROOT"] = PREP_DIR
os.environ["FROST_WORK_DIR"] = "/tmp/eq_new_out"
os.makedirs("/tmp/eq_orig_out", exist_ok=True)
os.makedirs("/tmp/eq_orig_out45", exist_ok=True)
os.makedirs("/tmp/eq_new_out", exist_ok=True)

# Import NEW frost package first
sys.path.insert(0, RELEASE_ROOT)
from frost import baselines as F_base
from frost import data_prep as F_dp
from frost import downstream_imputation as F_imp
from frost import downstream_malignant as F_mal
from frost import io as F_io
from frost import metrics as F_met
from frost import representations as F_rep
from frost import stage2 as F_s2
from frost.em import aligner as F_em

# Import ORIGINAL research modules
sys.path.append(RESEARCH_DIR)
sys.path.append(os.path.join(MAP_DIR, "usher"))
sys.path.append(IMP_SRC_DIR)

import run04 as R04
import run04b as R04B
import run05 as R05
import run05c as R05C
import run06 as R06
import run07 as R07
import run08 as R08
import run11 as R11
import run16 as R16
import run18 as R18
import run20 as R20
import run21 as R21
import run22 as R22
import run23c as R23C
import run31 as R31
import run38 as R38
import run45 as R45

# Populate R04B.COARSE for cvhrtd8 exactly as run04b does when /kaggle/input is mounted
with open(os.path.join(PREP_DIR, "scen1_cvhrtd8_lite", "recoverable_classes.json")) as _f:
    _rec_raw = json.load(_f)
_s1_labs = sorted(set().union(*[set(v) for k, v in _rec_raw.items() if not k.startswith("_")]))
R04B.COARSE = {c: c for c in _s1_labs}
R45.R_MAX_UM = 200.0
R23C.RIDGE = 0.01

RESULTS: List[Dict[str, Any]] = []


def record(group: str, name: str, ok: bool, detail: str, max_diff: Any = None) -> None:
    status = "PASS" if ok else "FAIL"
    RESULTS.append({"group": group, "test": name, "status": status, "max_diff": max_diff, "detail": detail})
    print(f"[{status}] {group:16s} | {name:38s} | {detail}", flush=True)


def check_arr(group: str, name: str, a: np.ndarray, b: np.ndarray, atol: float = 1e-6, rtol: float = 0.0, exact: bool = False) -> None:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        record(group, name, False, f"shape mismatch {a.shape} vs {b.shape}")
        return
    if exact or a.dtype.kind in ("i", "u", "b", "U", "S", "O"):
        eq = bool(np.array_equal(a, b))
        record(group, name, eq, f"exact shape={a.shape} dtype={a.dtype}", 0.0 if eq else "MISMATCH")
        return
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    nan_match = bool(np.array_equal(np.isnan(a64), np.isnan(b64)))
    if not nan_match:
        record(group, name, False, f"NaN mask mismatch ({np.isnan(a64).sum()} vs {np.isnan(b64).sum()})")
        return
    fin = np.isfinite(a64) & np.isfinite(b64)
    md = float(np.max(np.abs(a64[fin] - b64[fin]))) if fin.any() else 0.0
    ok = bool(np.allclose(a64[fin], b64[fin], atol=atol, rtol=rtol))
    record(group, name, ok, f"shape={a.shape} max_abs_diff={md:.3e} (atol={atol:.0e})", md)


def main() -> None:
    t_start = time.perf_counter()
    print("=== Loading Heart hrtd8 (cvhrtd8) ===", flush=True)

    # ------------------------------------------------------------------
    # 1. I/O, Split, Coarse Labels, Eval Sets
    # ------------------------------------------------------------------
    Xq_o, obs_q_o, var_q_o, _ = R04.load_assay("q")
    Xr_o, obs_r_o, var_r_o, _ = R04.load_assay("ref")
    Xq_n, obs_q_n, var_q_n, xy_q_n = F_io.load_lite_assay("cvhrtd8", "q", roots=[PREP_DIR])
    Xr_n, obs_r_n, var_r_n, xy_r_n = F_io.load_lite_assay("cvhrtd8", "ref", roots=[PREP_DIR])

    check_arr("io_split", "load_assay_q_X", Xq_o.toarray()[:, :200], Xq_n.toarray()[:, :200], exact=True)
    check_arr("io_split", "load_assay_q_ids", obs_q_o.index.to_numpy(), obs_q_n.index.to_numpy(), exact=True)
    check_arr("io_split", "load_assay_q_labels", obs_q_o["label"].to_numpy(), obs_q_n["label"].to_numpy(), exact=True)
    check_arr("io_split", "load_assay_q_xy", obs_q_o[["x", "y"]].to_numpy(), xy_q_n, exact=True)
    check_arr("io_split", "load_assay_q_total_counts", obs_q_o["total_counts"].to_numpy(), obs_q_n["total_counts"].to_numpy(), atol=1e-6)
    check_arr("io_split", "load_assay_ref_ids", obs_r_o.index.to_numpy(), obs_r_n.index.to_numpy(), exact=True)
    check_arr("io_split", "load_assay_ref_labels", obs_r_o["label"].to_numpy(), obs_r_n["label"].to_numpy(), exact=True)

    split_o, _ = R04B.make_split(obs_q_o, "q")
    T_o, H_o = np.where(split_o == "T")[0], np.where(split_o == "H")[0]
    origin_n = F_io.load_full_obs_origin("cvhrtd8", "q", roots=[PREP_DIR])
    sp_n = F_io.make_checkerboard_split(xy_q_n, tile_um=500.0, origin=origin_n)
    check_arr("io_split", "checkerboard_T", T_o, sp_n["T"], exact=True)
    check_arr("io_split", "checkerboard_H", H_o, sp_n["H"], exact=True)

    lab_q = obs_q_o["label"].to_numpy().astype(str)
    lab_r = obs_r_o["label"].to_numpy().astype(str)
    rec_n = F_io.load_all_recoverable_classes("cvhrtd8", roots=[PREP_DIR])
    lab_qc_o, lab_rc_o = R04B.to_coarse(lab_q), R04B.to_coarse(lab_r)
    lab_qc_n = F_io.to_coarse_labels(lab_q, "cvhrtd8", recoverable_dict=rec_n)
    lab_rc_n = F_io.to_coarse_labels(lab_r, "cvhrtd8", recoverable_dict=rec_n)
    check_arr("io_split", "to_coarse_cvhrtd8", lab_qc_o, lab_qc_n, exact=True)

    # Also test COAD coarse map directly
    coad_sample = np.array(["Epithelial", "CD4T", "CD8T", "Tprolif", "Endothelial", "Plasma", "cDC2", "mregDC", "Hepatocyte", "Unknown"])
    coad_map_orig = {"Epithelial": "Epithelial", "Fibroblast": "Stromal", "SMC": "Stromal", "Endothelial": "Endothelial",
                     "Plasma": "Plasma", "B": "Lymphoid", "CD4T": "Lymphoid", "CD8T": "Lymphoid", "Tprolif": "Lymphoid",
                     "Macrophage": "Myeloid", "Monocyte": "Myeloid", "Neutrophil": "Myeloid", "Mast": "Myeloid",
                     "cDC2": "Myeloid", "mregDC": "Myeloid", "pDC": "Myeloid"}
    hcc_map_orig = {**coad_map_orig, "NK": "Lymphoid", "DC": "Myeloid", "Hepatocyte": "Epithelial", "Kupffer": "Myeloid"}
    check_arr("io_split", "to_coarse_coad", np.array([coad_map_orig.get(x, "Other") for x in coad_sample]), F_io.to_coarse_labels(coad_sample, "coad"), exact=True)
    check_arr("io_split", "to_coarse_hcc", np.array([hcc_map_orig.get(x, "Other") for x in coad_sample]), F_io.to_coarse_labels(coad_sample, "hcc"), exact=True)

    D_o = {"q": {"lab": lab_q, "lab_c": lab_qc_o, "T": T_o, "H": H_o}, "ref": {"lab": lab_r, "lab_c": lab_rc_o}}
    sc_o, ms_o, mx_o, ref_o = R05C.mix_ref("q", D_o)
    sc_n, ms_n, mx_n, ref_n = F_base.compute_mix_ref_indices(lab_qc_n, H_o, lab_rc_n, n_mix=6000, n_ref=20000, seed=0)
    check_arr("io_split", "mix_ref_shared_c", np.array(sc_o), np.array(sc_n), exact=True)
    check_arr("io_split", "mix_ref_mix_s", ms_o, ms_n, exact=True)
    check_arr("io_split", "mix_ref_mix_x", mx_o, mx_n, exact=True)
    check_arr("io_split", "mix_ref_ref", ref_o, ref_n, exact=True)

    Q_o = R04B.pick(H_o, R06.N_Q)
    Q_n = F_met.pick_holdout_subset(H_o, n_max=10000, seed=0)
    check_arr("io_split", "pick_holdout_Q", Q_o, Q_n, exact=True)

    REC = {k: v for k, v in _rec_raw.items() if not k.startswith("_")}
    S_shared = sorted(set(REC["q"]) & set(REC["ref"]))
    is_ev_o, it_ev_o = R11.build_eval_idx(D_o["q"], D_o["ref"], S_shared)
    is_ev_n, it_ev_n = F_met.build_scib_eval_indices(H_o, lab_q, lab_r, S_shared, n_max=1000, seed=0)
    check_arr("io_split", "build_eval_idx_src", is_ev_o, is_ev_n, exact=True)
    check_arr("io_split", "build_eval_idx_tgt", it_ev_o, it_ev_n, exact=True)

    # ------------------------------------------------------------------
    # 2. Representations (PCA + Niche)
    # ------------------------------------------------------------------
    print("=== Testing Representations ===", flush=True)
    ix_o, is_o, G_o = R08.gene_cols(var_r_o, var_q_o)
    ix_n, is_n, G_n = F_rep.shared_gene_cols(var_r_n, var_q_n)
    check_arr("representations", "gene_cols_shared", np.array(G_o), np.array(G_n), exact=True)

    Fx_o, Fs_o, ng_o = R08.pca_cell(Xr_o, var_r_o, Xq_o, var_q_o)
    Fs_n, Fx_n, ng_n = F_rep.compute_shared_gene_pca(Xr_n, var_r_n, Xq_n, var_q_n)
    check_arr("representations", "pca_cell_Fs", Fs_o, Fs_n, atol=1e-6)
    check_arr("representations", "pca_cell_Fx", Fx_o, Fx_n, atol=1e-6)

    nx_cnt_o, _, _ = R08.build_niche("ref", obs_r_o.index.astype(str), G_o)
    nq_cnt_o, _, _ = R08.build_niche("q", obs_q_o.index.astype(str), G_o)
    niche_x_o, niche_q_o = R08.niche_pca(nx_cnt_o, nq_cnt_o)
    niche_q_n, niche_x_n = F_rep.compute_niche_pca(nq_cnt_o, nx_cnt_o)
    check_arr("representations", "niche_pca_qry", niche_q_o, niche_q_n, atol=1e-6)
    check_arr("representations", "niche_pca_ref", niche_x_o, niche_x_n, atol=1e-6)

    # Compare against saved Kaggle niche_q.npy / niche_ref_q.npy (via float16)
    nq_kag = np.load(os.path.join(MAP_DIR, "out103grp", "niche_q.npy")).astype(np.float32)
    nx_kag = np.load(os.path.join(MAP_DIR, "out103grp", "niche_ref_q.npy")).astype(np.float32)
    # Note: randomized PCA across BLAS/OS can rotate near-degenerate late PCs or flip signs; check subspace + Procrustes too
    cor_nq = [abs(np.corrcoef(niche_q_n[:, j], nq_kag[:, j])[0, 1]) for j in range(50)]
    from scipy.linalg import orthogonal_procrustes
    R_proc, _ = orthogonal_procrustes(niche_q_n.astype(np.float64), nq_kag.astype(np.float64))
    proc_rel = float(np.linalg.norm(niche_q_n.astype(np.float64) @ R_proc - nq_kag.astype(np.float64)) / np.linalg.norm(nq_kag.astype(np.float64)))
    print(f"  [niche_q vs kaggle] PC0-9 min|r|={min(cor_nq[:10]):.6f} PC10-29 min|r|={min(cor_nq[10:30]):.6f} PC30-49 min|r|={min(cor_nq[30:]):.6f} procrustes_relL2={proc_rel:.6f}", flush=True)
    record("representations", "niche_pca_vs_kaggle_procrustes", proc_rel < 5e-2, f"procrustes_relL2={proc_rel:.6f} min|r|={min(cor_nq):.6f} (PC0-9={min(cor_nq[:10]):.6f})", proc_rel)
    del nx_cnt_o, nq_cnt_o
    gc.collect()

    s_o = float(np.mean(np.linalg.norm(Fx_o, axis=1))) / float(np.mean(np.linalg.norm(niche_x_o, axis=1)))
    Fss_o, Ftt_o = np.hstack([Fs_o, s_o * niche_q_o]), np.hstack([Fx_o, s_o * niche_x_o])
    Fss_n, Ftt_n, s_n = F_rep.build_augmented_structure_features(Fs_n, Fx_n, niche_q_n, niche_x_n)
    check_arr("representations", "struct_cmix_src", Fss_o, Fss_n, atol=1e-6)
    check_arr("representations", "struct_cmix_tgt", Ftt_o, Ftt_n, atol=1e-6)

    # ------------------------------------------------------------------
    # 3. Baselines & Auxiliary Probabilities
    # ------------------------------------------------------------------
    print("=== Testing Baselines & Aux ===", flush=True)
    Fc_o = R05.base_center(Fs_o, Fx_o, T_o)
    Fc_n = F_base.align_center(Fs_n, Fx_n, T_o)
    check_arr("baselines", "align_center", Fc_o, Fc_n, atol=1e-6)

    Fco_o = R23C.coral(Fs_o, Fx_o, T_o)
    Fco_n = F_base.align_coral(Fs_n, Fx_n, T_o)
    check_arr("baselines", "align_coral", Fco_o, Fco_n, atol=1e-6)

    Fm_o, info_m_o = R16.mnn_ref_correction(Fs_o, Fx_o, T_o, k=20)
    Fm_n, n_pair_n = F_base.align_mnn_ref(Fs_n, Fx_n, T_o, k=20)
    record("baselines", "align_mnn_ref_n_paired", info_m_o["n_paired"] == n_pair_n, f"{info_m_o['n_paired']} vs {n_pair_n}")
    check_arr("baselines", "align_mnn_ref", Fm_o, Fm_n, atol=1e-6)

    classes = np.array(sorted(set(lab_r)))
    lab_def_o, P_def_o, _ = R21.aux_center(Fs_o, Fx_o, D_o["q"], D_o["ref"], classes, 15)
    P_def_n, lab_def_n = F_base.compute_auxiliary_celltype_probs(Fs_n, Fx_n, T_o, lab_r, classes, k=15)
    check_arr("baselines", "aux_center_probs", P_def_o, P_def_n, atol=1e-6)
    check_arr("baselines", "aux_center_hard", lab_def_o, lab_def_n, exact=True)

    tgt_o = R21.strat_target_floor(lab_def_o[T_o], lab_r, floor=200, n_tgt=20000, seed=1)
    tgt_n = F_base.sample_stratified_target_with_floor(lab_def_n[T_o], lab_r, floor=200, n_tgt=20000, seed=1)
    check_arr("baselines", "strat_target_floor", tgt_o, tgt_n, exact=True)

    # LR aux on subset of 500 shared genes (fast)
    sub_g = G_o[:500]
    iq_s = pd.Series(np.arange(len(var_q_o)), index=var_q_o["symbol"].str.upper()).loc[sub_g].to_numpy()
    ir_s = pd.Series(np.arange(len(var_r_o)), index=var_r_o["symbol"].str.upper()).loc[sub_g].to_numpy()
    Ys_s, Yx_s, _ = R05C.shared_lognorm(Xq_o[:, iq_s], var_q_o.iloc[iq_s], Xr_o[:2000, ir_s], var_r_o.iloc[ir_s])
    Pr_o, cls_o = R05C.fit_label_model(Ys_s, Yx_s, lab_r[:2000])
    Plr_o = np.zeros((Ys_s.shape[0], len(classes)), np.float32)
    for j, c in enumerate(cls_o):
        Plr_o[:, list(classes).index(c)] = Pr_o[:, j]
    Plr_n, _, _ = F_base.compute_lr_auxiliary_celltype_probs(Xq_n[:, iq_s], var_q_n.iloc[iq_s], Xr_n[:2000, ir_s], var_r_n.iloc[ir_s], lab_r[:2000], classes)
    check_arr("baselines", "aux_lr_probs_500g", Plr_o, Plr_n, atol=1e-6)

    # ------------------------------------------------------------------
    # 4. Stage-1 EM (FROST-EM eb0)
    # ------------------------------------------------------------------
    print("=== Testing Stage-1 EM (FROST-EM eb0, CPU, seed 0) ===", flush=True)
    # Use small subset? No, run full cvhrtd8 (5172 query, T=2583) -> ~1 min on M-series!
    # Also compare directly against Kaggle's saved q_pca_eb0_s0.npy!
    eb0_kag = np.load(os.path.join(MAP_DIR, "out103grp", "q_pca_eb0_s0.npy")).astype(np.float32)
    t_em = time.perf_counter()
    eb0_n, em_info = F_em.run_frost_stage1(Fs_n, T_o, P_def_n, Fx_n, tgt_n, lab_r, classes, Fss_n, Ftt_n, seed=0, device="cpu", em_workers=4)
    print(f"  new Stage-1 EM finished in {time.perf_counter() - t_em:.1f}s: {em_info}", flush=True)

    # Run ORIGINAL R20.usher_variant_T on identical inputs (same local CPU & torch)
    t_em_o = time.perf_counter()
    # Patch R20's .cuda() / device="cuda" in-memory for CPU macOS
    eb0_o, em_info_o, _, _ = (None, None, None, None)
    import inspect
    _r20_src = inspect.getsource(R20.usher_variant_T)
    _r20_src_cpu = (
        _r20_src.replace('device="cuda"', 'device="cpu"')
        .replace(".cuda()", ".cpu()")
        .replace("torch.cuda.empty_cache()", "None")
        .replace("torch.cuda.manual_seed_all(seed)", "None")
    )
    _ns = dict(R20.__dict__)
    exec(_r20_src_cpu, _ns)
    eb0_o, em_info_o, _, _ = _ns["usher_variant_T"](
        Fs_o, T_o, P_def_o, Fx_o, tgt_o, lab_r, classes, 0, "custom", Fss_o[T_o], Ftt_o[tgt_o]
    )
    print(f"  orig Stage-1 EM finished in {time.perf_counter() - t_em_o:.1f}s: {em_info_o}", flush=True)
    check_arr("em", "frost_stage1_eb0_orig_vs_new", eb0_o, eb0_n, atol=1e-6)

    # Compare against Kaggle saved q_pca_eb0_s0.npy (different CPU/PyTorch/BLAS versions)
    rel_l2 = float(np.linalg.norm(eb0_n.astype(np.float16).astype(np.float32) - eb0_kag) / np.linalg.norm(eb0_kag))
    R_eb, _ = orthogonal_procrustes(eb0_n.astype(np.float64), eb0_kag.astype(np.float64))
    eb_proc_rel = float(np.linalg.norm(eb0_n.astype(np.float64) @ R_eb - eb0_kag.astype(np.float64)) / np.linalg.norm(eb0_kag.astype(np.float64)))
    cols_corr = [float(np.corrcoef(eb0_n[:, j], eb0_kag[:, j])[0, 1]) for j in range(50)]
    print(f"  [eb0 vs kaggle] rel_L2={rel_l2:.5f} procrustes_relL2={eb_proc_rel:.5f} C_mean_src={em_info['cache_stats'].get('C_mean_src')} C_mean_tgt={em_info['cache_stats'].get('C_mean_tgt')} (kaggle: 0.527947 / 0.569896)", flush=True)
    record("em", "frost_stage1_eb0_vs_kaggle_procrustes", eb_proc_rel < 0.05, f"rel_L2={rel_l2:.5f} proc_relL2={eb_proc_rel:.5f} min|r|={min(abs(x) for x in cols_corr):.5f}", eb_proc_rel)

    # ------------------------------------------------------------------
    # 5. Stage-2 (spatial_graph, bilateral_W, gate real/shuf, FROST 1.0/1.0.3/1.0.5)
    # ------------------------------------------------------------------
    print("=== Testing Stage-2 ===", flush=True)
    xy_q = obs_q_o[["x", "y"]].to_numpy()
    xy_r = obs_r_o[["x", "y"]].to_numpy()

    Wn_o, idx_o, ok_o, cut_o, deg_o = R45.spatial_graph(xy_q, k=15, r_max=200.0)
    Wn_n, idx_n, ok_n, cut_n, deg_n = F_s2.build_spatial_graph(xy_q, k=15, r_max=200.0)
    check_arr("stage2", "spatial_graph_Wn", Wn_o.toarray(), Wn_n.toarray(), atol=1e-6)
    check_arr("stage2", "spatial_graph_idx", idx_o, idx_n, exact=True)
    check_arr("stage2", "spatial_graph_ok", ok_o, ok_n, exact=True)
    check_arr("stage2", "spatial_graph_deg", deg_o, deg_n, atol=1e-6)

    Zc_ref = R23C.coral(eb0_kag, Fx_o, T_o)
    Wb_o, isob_o, med_o, ne_o = R45.bilateral_W(idx_o, ok_o, Zc_ref, 0.5)
    Wb_n, isob_n, med_n, ne_n = F_s2.build_bilateral_weights(idx_n, ok_n, Zc_ref, c=0.5)
    check_arr("stage2", "bilateral_W_mat", Wb_o.toarray(), Wb_n.toarray(), atol=1e-6)
    check_arr("stage2", "bilateral_W_iso", isob_o, isob_n, exact=True)
    record("stage2", "bilateral_W_med_neff", abs(med_o - med_n) <= 1e-6 and abs(ne_o - ne_n) <= 1e-6, f"d_med={abs(med_o-med_n):.2e} d_ne={abs(ne_o-ne_n):.2e}")

    # Original _hoc18 (CPU, full grid) on Fx_o, xy_r, lab_r
    def _orig_hoc18(shuf: bool):
        mu14 = Fx_o.mean(0)
        Wx14 = R45.spatial_graph(xy_r, k=15, r_max=200.0)[0]
        isox14 = np.asarray(Wx14.sum(1)).ravel() <= 0
        codesx14 = pd.factorize(pd.Series(lab_r))[0]
        Kx14 = int(codesx14.max()) + 1
        OH14 = np.zeros((len(Fx_o), Kx14), np.float32)
        OH14[np.arange(len(Fx_o)), codesx14] = 1.0
        Cx14 = np.asarray(Wx14 @ OH14, np.float32)
        Cx14[isox14] = OH14[isox14]
        cm14 = Cx14.mean(0)
        Dxe15 = R04._unit(Fx_o - mu14)
        Dxn15 = R04._unit(Cx14 - cm14)
        r_ = np.random.default_rng(1)
        sub = r_.choice(len(Fx_o), min(len(Fx_o), 20000), replace=False)
        Nn = Dxn15[r_.permutation(len(Dxn15))] if shuf else Dxn15
        cand = NearestNeighbors(n_neighbors=51, n_jobs=-1).fit(np.hstack([Dxe15, Nn])).kneighbors(np.hstack([Dxe15, Nn])[sub], return_distance=False)[:, 1:]
        Et = torch.from_numpy(np.ascontiguousarray(Dxe15, np.float32))
        Nt = torch.from_numpy(np.ascontiguousarray(Nn, np.float32))
        y = torch.from_numpy(codesx14.astype(np.int64))
        st = torch.from_numpy(sub.astype(np.int64))
        ct = torch.from_numpy(cand.astype(np.int64))
        fr = np.bincount(codesx14[sub], minlength=Kx14).astype(np.float32)
        cw = torch.from_numpy(np.where(fr > 0, fr.sum() / np.maximum(fr, 1) / Kx14, 0).astype(np.float32))
        ntr = int(0.8 * len(sub))
        idx_tr = torch.arange(ntr)
        idx_va = torch.arange(ntr, len(sub))
        def _loss(la, b, lt, bi):
            i_ = st[bi]; c_ = ct[bi]
            dE = ((Et[i_][:, None, :] - Et[c_]) ** 2 * F_.softplus(la)).sum(-1)
            dN = ((Nt[i_][:, None, :] - Nt[c_]) ** 2 * b).sum(-1)
            att = torch.softmax(-torch.exp(lt) * (dE + dN), 1)
            pr = (att * (y[c_] == y[i_][:, None]).float()).sum(1).clamp_min(1e-8)
            return -(cw[y[i_]] * pr.log()).mean()
        kq = []
        for lam in (0.0, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0):
            torch.manual_seed(0)
            la = torch.zeros(Et.shape[1], requires_grad=True)
            b = torch.full((Nt.shape[1],), 0.69, requires_grad=True)
            lt = torch.tensor(float(np.log(10.0)), requires_grad=True)
            opt = torch.optim.Adam([la, b, lt], lr=0.05)
            for _ in range(300):
                bi = idx_tr[torch.randint(0, ntr, (1024,))]
                loss = _loss(la, b, lt, bi); opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    nb = float(b.norm())
                    if nb > 0: b.mul_(max(0.0, 1.0 - 0.05 * lam / nb))
                    b.clamp_(min=0.0)
            with torch.no_grad():
                lv = float(np.mean([float(_loss(la, b, lt, idx_va[k:k + 1024])) for k in range(0, len(idx_va), 1024)]))
                A_ = (torch.exp(lt) * F_.softplus(la)).numpy(); B_ = (torch.exp(lt) * b).numpy()
            kq.append((lam, lv, A_, B_))
        lmin = min(k_[1] for k_ in kq)
        lam, lv, A_, B_ = max([k_ for k_ in kq if k_[1] <= lmin * 1.005], key=lambda k_: k_[0])
        return np.sqrt(A_).astype(np.float32), np.sqrt(np.maximum(B_, 0)).astype(np.float32), lam, round(float(B_.sum()), 3), int((B_ > 1e-6).sum())

    sa_r_o, sb_r_o, lam_r_o, w_r_o, k_r_o = _orig_hoc18(False)
    sa_s_o, sb_s_o, lam_s_o, w_s_o, k_s_o = _orig_hoc18(True)
    g_r_n = F_s2.fit_nca_microenv_gate(Fx_n, xy_r, lab_r, r_max_um=200.0, fast=False, shuffle_descriptor=False, device="cpu")
    g_s_n = F_s2.fit_nca_microenv_gate(Fx_n, xy_r, lab_r, r_max_um=200.0, fast=False, shuffle_descriptor=True, device="cpu")

    check_arr("stage2", "gate_real_sa", sa_r_o, g_r_n["sa"], atol=1e-6)
    check_arr("stage2", "gate_real_sb", sb_r_o, g_r_n["sb"], atol=1e-6)
    record("stage2", "gate_real_lam_w_k", lam_r_o == g_r_n["lam"] and w_r_o == g_r_n["w_microenv"] and k_r_o == g_r_n["k_nonzero"],
           f"orig=({lam_r_o},{w_r_o},{k_r_o}) new=({g_r_n['lam']},{g_r_n['w_microenv']},{g_r_n['k_nonzero']})")
    check_arr("stage2", "gate_shuf_sa", sa_s_o, g_s_n["sa"], atol=1e-6)
    check_arr("stage2", "gate_shuf_sb", sb_s_o, g_s_n["sb"], atol=1e-6)
    record("stage2", "gate_shuf_lam_w_k", lam_s_o == g_s_n["lam"] and w_s_o == g_s_n["w_microenv"] and k_s_o == g_s_n["k_nonzero"],
           f"orig=({lam_s_o},{w_s_o},{k_s_o}) new=({g_s_n['lam']},{g_s_n['w_microenv']},{g_s_n['k_nonzero']})")

    # Check against gate_86rows.csv for tim hrtd8
    g_csv = pd.read_csv(os.path.join(RELEASE_ROOT, "reference_data", "gate_86rows.csv"))
    g_row = g_csv[(g_csv["dataset"] == "tim hrtd8") & (g_csv["combo"] == "q/pca")].iloc[0]
    record("stage2", "gate_vs_paper_csv_on_off",
           bool(g_r_n["gate_on"]) == bool(g_row["real_on"]) and bool(g_s_n["gate_on"]) == bool(g_row["shuf_on"]),
           f"paper=({g_row['real_on']},{g_row['shuf_on']}) new=({g_r_n['gate_on']},{g_s_n['gate_on']}) w_paper={g_row['w_real']} w_new={g_r_n['w_microenv']}")

    # Full FROST 1.0 / 1.0.3 / 1.0.5 on eb0_kag
    dep_q = obs_q_o["total_counts"].to_numpy().astype(np.float64)
    med_dep_r = float(np.median(obs_r_o["total_counts"].to_numpy()))
    F10_n, F103_n, F105_n, s2_meta = F_s2.apply_frost_105(
        eb0_kag, Fx_n, T_o, ref_o, lab_r, xy_q, xy_r, dep_q, med_dep_r, r_max_um=200.0, fast_gate=False, device="cpu"
    )
    check_arr("stage2", "frost_10_coral", Zc_ref, F10_n, atol=1e-6)
    Z3_o = (0.7 * Zc_ref + 0.3 * np.asarray(Wb_o @ Zc_ref, np.float32))
    Z3_o[isob_o] = Zc_ref[isob_o]
    check_arr("stage2", "frost_103_bilateral", Z3_o, F103_n, atol=1e-6)

    # Original FROST 1.0.5 residual + ccvlock (from run45.py:2146-2205, 2397-2406)
    mu14 = Fx_o.mean(0)
    Wx14 = R45.spatial_graph(xy_r, k=15, r_max=200.0)[0]
    isox14 = np.asarray(Wx14.sum(1)).ravel() <= 0
    codesx14 = pd.factorize(pd.Series(lab_r))[0]; Kx14 = int(codesx14.max()) + 1
    OH14 = np.zeros((len(Fx_o), Kx14), np.float32); OH14[np.arange(len(Fx_o)), codesx14] = 1.0
    Cx14 = np.asarray(Wx14 @ OH14, np.float32); Cx14[isox14] = OH14[isox14]; cm14 = Cx14.mean(0)
    Dxe15 = R04._unit(Fx_o - mu14); Dxn15 = R04._unit(Cx14 - cm14)
    kn_o = NearestNeighbors(n_neighbors=15, n_jobs=-1).fit(np.hstack([Dxe15 * sa_r_o, Dxn15 * sb_r_o]))
    kt_o = NearestNeighbors(n_neighbors=15, n_jobs=-1).fit(Dxe15 * sa_r_o)
    iso_o = np.asarray(Wn_o.sum(1)).ravel() <= 0
    nn_t_o = kt_o.kneighbors(R04._unit(Z3_o - mu14) * sa_r_o, return_distance=False)
    Pq_o = np.zeros((len(Z3_o), Kx14), np.float32)
    np.add.at(Pq_o, (np.repeat(np.arange(len(Z3_o)), 15), codesx14[nn_t_o].ravel()), 1.0 / 15.0)
    Pq_sm_o = np.asarray(Wn_o @ Pq_o, np.float32); Pq_sm_o[iso_o] = Pq_o[iso_o]
    nn_d_o = kn_o.kneighbors(np.hstack([R04._unit(Z3_o - mu14) * sa_r_o, R04._unit(Pq_sm_o - cm14) * sb_r_o]), return_distance=False)
    pur_o = np.array([np.bincount(r_).max() for r_ in codesx14[nn_d_o]], np.float32) / 15.0
    g14_o = 2.0 * med_dep_r / (med_dep_r + dep_q)
    w_o = np.clip(0.5 * g14_o * pur_o, 0.0, 0.8).astype(np.float32)[:, None]
    Zd_o = Z3_o + np.asarray(w_o * (Fx_o[nn_d_o].mean(1) - Fx_o[nn_t_o].mean(1)), np.float32)
    cls14, code14 = np.unique(lab_r[ref_o], return_inverse=True); K14 = len(cls14)
    Fr14 = Fx_o[ref_o]
    mur14 = np.stack([Fr14[code14 == c].mean(0) for c in range(K14)]).astype(np.float32)
    varr14 = np.stack([Fr14[code14 == c].var(0) for c in range(K14)]).astype(np.float32)
    knn14 = NearestNeighbors(n_neighbors=15, n_jobs=-1).fit(R04._unit(Fr14 - mu14))
    nnd_o = knn14.kneighbors(R04._unit(Zd_o - mu14), return_distance=False)
    Pm_o = np.zeros((len(Zd_o), K14), np.float32)
    np.add.at(Pm_o, (np.repeat(np.arange(len(Zd_o)), 15), code14[nnd_o].ravel()), 1.0 / 15.0)
    wq_o = Pm_o.sum(0); muq_o = (Pm_o.T @ Zd_o) / np.maximum(wq_o, 1e-6)[:, None]
    varq_o = (Pm_o.T @ (Zd_o * Zd_o)) / np.maximum(wq_o, 1e-6)[:, None] - muq_o * muq_o
    sc_l = np.clip(np.sqrt(varr14 / np.maximum(varq_o, 1e-8)), 0.5, 2.0).astype(np.float32)
    sc_l = np.where((wq_o > 1.0)[:, None], sc_l, 1.0).astype(np.float32)
    Fv_o = np.zeros_like(Zd_o)
    for c in range(K14):
        pc = Pm_o[:, c]
        if pc.max() <= 0: continue
        Fv_o += pc[:, None] * (np.where(wq_o[c] > 1.0, mur14[c], muq_o[c]) + sc_l[c] * (Zd_o - muq_o[c]))
    lab0_o = np.array([np.bincount(r, minlength=K14).argmax() for r in code14[nnd_o]])
    nnf_o = knn14.kneighbors(R04._unit(Fv_o - mu14), return_distance=False)
    lab1_o = np.array([np.bincount(r, minlength=K14).argmax() for r in code14[nnf_o]])
    F105_o = np.asarray(Zd_o + np.where((lab1_o != lab0_o)[:, None], 0.0, Fv_o - Zd_o).astype(np.float32), np.float32)
    check_arr("stage2", "frost_105_full", F105_o, F105_n, atol=1e-6)

    # ------------------------------------------------------------------
    # 6. Metrics (scIB v2, xfer_main, st_ari, PAS15, PAS10, Moran's I)
    # ------------------------------------------------------------------
    print("=== Testing Metrics ===", flush=True)
    cx_mock = {"pctx": {"ref": ref_o}, "Fx": Fx_o, "dx": D_o["ref"]}
    dd_o = R45.transferred_labels(cx_mock, F105_o, Q_o)
    dd_n = F_met.transferred_labels(F105_n, Fx_n, ref_n, lab_r, Q_n, k=15)
    check_arr("metrics", "transferred_labels", dd_o, dd_n, exact=True)

    q_eval = H_o[np.isin(lab_q[H_o], S_shared)]
    xf_o = R22._knn_bacc(cx_mock, F105_o, q_eval, lab_q, lab_r, S_shared)
    xf_n = F_met.balanced_accuracy_on_groups(lab_q[q_eval], F_met.transferred_labels(F105_n, Fx_n, ref_n, lab_r, q_eval, 15), S_shared)
    record("metrics", "xfer_main", xf_o == xf_n, f"orig={xf_o} new={xf_n}")

    xy_q_sub = xy_q[Q_o]
    Wnq_o, nnq_o, okq_o, _, _ = R45.spatial_graph(xy_q_sub, k=15, r_max=200.0)
    lab_true_q = lab_q[Q_o]
    oh_t = np.stack([(lab_true_q == c).astype(np.float64) for c in S_shared], 1)
    check_arr("metrics", "moran_i_2d", R45.moran_i(Wnq_o, oh_t), F_met.moran_i(Wnq_o, oh_t), atol=1e-12)

    pas_p_o, nbo_o = R45.pas(nnq_o, okq_o, dd_o)
    pas_p_n, nbo_n = F_met.compute_pas_graph(nnq_o, okq_o, dd_n)
    record("metrics", "pas_graph_pred", abs(pas_p_o - pas_p_n) <= 1e-12 and nbo_o == nbo_n, f"orig=({pas_p_o},{nbo_o}) new=({pas_p_n},{nbo_n})")

    pas10_o = R45.pas_chuan(xy_q_sub, dd_o, k=10)
    pas10_n = F_met.compute_pas_knn(xy_q_sub, dd_n, k=10)
    pas15_o = R45.pas_chuan(xy_q_sub, dd_o, k=15)
    pas15_n = F_met.compute_pas_knn(xy_q_sub, dd_n, k=15)
    record("metrics", "pas10_knn", pas10_o == pas10_n, f"orig={pas10_o} new={pas10_n}")
    record("metrics", "pas15_knn", pas15_o == pas15_n, f"orig={pas15_o} new={pas15_n}")

    stm_o = R45.st_metrics(Wnq_o, nnq_o, okq_o, dd_o, lab_true_q, S_shared)
    stc_o = R45.st_chuan(xy_q_sub, dd_o, lab_true_q, np.random.RandomState(0))
    sp_m_n = F_met.compute_spatial_metrics(F105_n, Fx_n, ref_n, lab_r, lab_q, xy_q, Q_n, r_max_um=200.0)
    for k_ in ("st_ari", "pas_pred", "pas_true", "pas_abs_dev", "pas10_pred", "pas10_true"):
        ov = stc_o[k_] if k_ in stc_o else stm_o[k_]
        nv = sp_m_n[k_]
        record("metrics", f"spatial_{k_}", ov == nv, f"orig={ov} new={nv}")

    mp_o = R11.metrics_pack(F105_o, Fx_o, lab_q, lab_r, is_ev_o, it_ev_o, k=90, seed=0)
    mp_n = F_met.compute_scib_v2(F105_n, Fx_n, lab_q, lab_r, is_ev_n, it_ev_n, scib_k=90, seed=0)
    for k_ in ("ilisi", "clisi", "kbet", "nmi", "ari", "asw", "bras", "graph_conn", "batch_asw", "iso_labels", "batch_v2", "bio_v2", "total_v2"):
        record("metrics", f"scib_{k_}", mp_o[k_] == mp_n[k_], f"orig={mp_o[k_]} new={mp_n[k_]}")

    # Compare full evaluate_alignment against per_seed_25pairs.csv (Heart hrtd8 (PCA), seed 0, FROST_1.0.5)
    p25 = pd.read_csv(os.path.join(RELEASE_ROOT, "reference_data", "per_seed_25pairs.csv"))
    prow = p25[(p25["pair"] == "Heart hrtd8 (PCA)") & (p25["arm"] == "FROST_1.0.5") & (p25["seed"] == 0)].iloc[0]
    ev_n = F_met.evaluate_alignment(F105_n, Fx_n, H_o, ref_n, lab_q, lab_r, lab_q, lab_r, xy_q, S_shared, r_max_um=200.0, seed=0)
    for k_ in ("xfer_main", "st_ari", "pas_pred", "pas_true", "pas_abs_dev", "pas10_pred", "pas10_true", "pas10_abs_dev"):
        d = abs(float(ev_n[k_]) - float(prow[k_]))
        record("paper_ref", f"hrtd8_frost105_{k_}", d <= 5e-4, f"paper={prow[k_]} new={ev_n[k_]} diff={d:.5f}", d)

    # ------------------------------------------------------------------
    # 7. Downstream Malignant
    # ------------------------------------------------------------------
    print("=== Testing Downstream Malignant ===", flush=True)
    # Import functions from run_downstream_malignant.py without triggering its /kaggle/input top-level imports
    import ast
    mal_src = open(os.path.join(MALIG_DIR, "run_downstream_malignant.py")).read()
    tree = ast.parse(mal_src)
    mal_ns: Dict[str, Any] = {
        "np": np, "pd": pd,
        "StandardScaler": __import__("sklearn.preprocessing", fromlist=["StandardScaler"]).StandardScaler,
        "LogisticRegression": __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression,
        "NearestNeighbors": NearestNeighbors,
        "f1_score": __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score,
        "balanced_accuracy_score": __import__("sklearn.metrics", fromlist=["balanced_accuracy_score"]).balanced_accuracy_score,
        "R04": R04,
        "_unit": R04._unit,
    }
    want_fns = {"fast_auroc_auprc", "eval_binary_and_spatial", "make_classifiers", "predict_classifiers", "spatial_block_bootstrap", "tma_binary_metrics", "tma_group_bootstrap"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in want_fns:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<malig>", "exec"), mal_ns)

    y_ref_bin = (lab_r == S_shared[0]).astype(np.int64)
    y_q_bin = (lab_q == S_shared[0]).astype(np.int64)
    clf_o = mal_ns["make_classifiers"](Fx_o[:5000], y_ref_bin[:5000], lab_r[:5000])
    clf_n = F_mal.make_reference_classifiers(Fx_n[:5000], y_ref_bin[:5000], lab_r[:5000])
    pr_o = mal_ns["predict_classifiers"](clf_o, F105_o[Q_o], lab_q[Q_o], pos_name=S_shared[0], need_knn=True)
    pr_n = F_mal.predict_reference_classifiers(clf_n, F105_n[Q_n], lab_q[Q_n], pos_name=S_shared[0], need_knn=True)
    check_arr("malignant", "predict_lr_prob", pr_o["lr"][0], pr_n["lr"][0], atol=1e-6)
    check_arr("malignant", "predict_knn_prob", pr_o["knn"][0], pr_n["knn"][0], atol=1e-6)
    record("malignant", "tme_fp_lr", pr_o["tme_fp_lr"] == pr_n["tme_fp_lr"], "exact dict match")
    record("malignant", "tme_fp_knn", pr_o["tme_fp_knn"] == pr_n["tme_fp_knn"], "exact dict match")

    evb_o = mal_ns["eval_binary_and_spatial"](y_q_bin[Q_o], pr_o["lr"][0], pr_o["lr"][1], xy_q[Q_o])
    evb_n = F_mal.evaluate_binary_and_spatial_grid(y_q_bin[Q_n], pr_n["lr"][0], pr_n["lr"][1], xy_q[Q_n])
    record("malignant", "eval_binary_and_spatial", evb_o == evb_n, "exact dict match")

    tile_q = (np.floor((xy_q[Q_o, 0] - xy_q[:, 0].min()) / 500.0).astype(np.int64) * 1000003
              + np.floor((xy_q[Q_o, 1] - xy_q[:, 1].min()) / 500.0).astype(np.int64))
    pr_raw = F_mal.predict_reference_classifiers(clf_n, Fs_n[Q_n], need_knn=False)["lr"]
    preds_map = {"raw": [pr_raw], "FROST_105": [pr_n["lr"]]}
    sb_o = mal_ns["spatial_block_bootstrap"](tile_q, y_q_bin[Q_o], xy_q[Q_o], preds_map, n_boot=50, seed=0)
    sb_n = F_mal.spatial_block_bootstrap(tile_q, y_q_bin[Q_n], xy_q[Q_n], preds_map, n_boot=50, seed=0)
    record("malignant", "spatial_block_bootstrap", sb_o == sb_n, f"n_tiles={sb_n['n_tiles']} exact dict match")

    grps = np.array([f"p{i % 6}" for i in range(len(Q_o))])
    probs_map = {"raw": [pr_raw[0]], "FROST_105": [pr_n["lr"][0]]}
    tb_o = mal_ns["tma_group_bootstrap"](y_q_bin[Q_o], grps, probs_map, n_boot=50, seed=100)
    tb_n = F_mal.tma_group_bootstrap(y_q_bin[Q_n], grps, probs_map, n_boot=50, seed=100)
    record("malignant", "tma_group_bootstrap", tb_o == tb_n, "exact dict match")

    # ------------------------------------------------------------------
    # 8. Downstream Imputation
    # ------------------------------------------------------------------
    print("=== Testing Downstream Imputation ===", flush=True)
    import imp_metrics as IM_o
    import imp_zero_leak as IZL_o

    rng = np.random.RandomState(7)
    T_mat = rng.rand(200, 12).astype(np.float64)
    P_mat = rng.rand(200, 12).astype(np.float64)
    # Include constant & all-zero columns to test NaN handling!
    T_mat[:, 0] = 0.0
    P_mat[:, 1] = 0.0
    T_mat[:, 2] = 1.5
    P_mat[:, 3] = 2.0
    lm_o = IM_o.compute_li2022_metrics(T_mat, P_mat)
    lm_n = F_imp.compute_li2022_metrics(T_mat, P_mat)
    for k_ in ("pcc", "ssim", "rmse", "js"):
        check_arr("imputation", f"li2022_{k_}", lm_o[k_], lm_n[k_], atol=1e-12)
    record("imputation", "summarize_gene_metrics", IM_o.summarize_gene_metrics(lm_o) == F_imp.summarize_gene_metrics(lm_n), "exact dict match")

    df_as = pd.DataFrame({"pcc": [0.1, 0.2, 0.3], "ssim": [0.05, 0.25, 0.2], "rmse": [1.3, 1.1, 1.2], "js": [0.5, 0.4, 0.3]})
    check_arr("imputation", "accuracy_score", IM_o.compute_accuracy_score(df_as)["as_score"].to_numpy(), F_imp.compute_accuracy_score(df_as)["as_score"].to_numpy(), atol=1e-12)

    Yr_sub = Xr_o[ref_o, :20].toarray().astype(np.float32)
    ki_o = IM_o.knn_impute_multi_k(F105_o[Q_o[:200]], Fx_o[ref_o], Yr_sub, Fx_o.mean(0), ks=(5, 10))
    ki_n = F_imp.knn_impute_multi_k(F105_n[Q_n[:200]], Fx_n[ref_n], Yr_sub, Fx_n.mean(0), ks=(5, 10))
    check_arr("imputation", "knn_impute_k10", ki_o[10], ki_n[10], atol=1e-6)

    # aggregate_spatial_bins (from imp_runner.py:83-100)
    orig_u = xy_q[Q_o].min(0)
    expr_q = Xq_o[Q_o, :10].toarray().astype(np.float32)
    bk_n, bc_n, bxy_n, bm_n = F_imp.aggregate_spatial_bins(xy_q[Q_o], expr_q, orig_u, 200.0, min_cells=5)
    # Extract imp_runner.aggregate_spatial_bins
    ir_src = open(os.path.join(IMP_SRC_DIR, "imp_runner.py")).read()
    ir_tree = ast.parse(ir_src)
    ir_ns = {"np": np}
    for node in ir_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "aggregate_spatial_bins":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<ir>", "exec"), ir_ns)
    bk_o, bc_o, bxy_o, bm_o = ir_ns["aggregate_spatial_bins"](xy_q[Q_o], expr_q, orig_u, 200.0, min_cells=5)
    check_arr("imputation", "aggregate_spatial_bins_keys", bk_o, bk_n, exact=True)
    check_arr("imputation", "aggregate_spatial_bins_counts", bc_o, bc_n, exact=True)
    check_arr("imputation", "aggregate_spatial_bins_centers", bxy_o, bxy_n, atol=1e-12)
    check_arr("imputation", "aggregate_spatial_bins_means", bm_o, bm_n, atol=1e-6)

    # Zero-leak steps
    cap_o = IZL_o.tile_preserving_cap(obs_q_o, lab_q, split_o, "q", max_T=1000, max_H=1000, seed=0)
    cap_n = F_imp.tile_preserving_cap(obs_q_n, lab_q, sp_n["split"], max_T=1000, max_H=1000, seed=0)
    check_arr("imputation", "tile_preserving_cap", cap_o, cap_n, exact=True)

    keep_m = np.ones(len(G_o), dtype=bool)
    keep_m[::5] = False
    Fxm_o, Fsm_o = IZL_o.pca_cell_masked(Xr_o[:2000], Xq_o[:1000], ix_o[keep_m], is_o[keep_m], R04)
    Fxm_n, Fsm_n = F_imp.pca_cell_masked(Xr_n[:2000], Xq_n[:1000], ix_n[keep_m], is_n[keep_m])
    check_arr("imputation", "pca_cell_masked_Fx", Fxm_o, Fxm_n, atol=1e-6)
    check_arr("imputation", "pca_cell_masked_Fs", Fsm_o, Fsm_n, atol=1e-6)

    Pmlr_o = IZL_o.maux_lr_masked(Xq_o[:1000], var_q_o, Xr_o[:2000], var_r_o, ix_o[:300], is_o[:300], lab_r[:2000], classes, R04, R05C)
    Pmlr_n = F_imp.maux_lr_masked(Xq_n[:1000], Xr_n[:2000], ix_n[:300], is_n[:300], lab_r[:2000], classes)
    check_arr("imputation", "maux_lr_masked", Pmlr_o, Pmlr_n, atol=1e-6)

    # Fold split check (det >= 0.05 + RandomState(0))
    prep_n = F_imp.prepare_imputation_folds(Xq_n, var_q_n, obs_q_n, sp_n["split"], Xr_n, var_r_n, obs_r_n, n_folds=5, min_det=0.05)
    Ys_all_o = R04.lognorm(Xq_o[:, is_o])
    Yx_all_o = R04.lognorm(Xr_o[:, ix_o])
    ref_imp_o = np.sort(np.random.RandomState(0).choice(len(lab_r), min(20000, len(lab_r)), replace=False))
    sel_o = np.where((np.asarray((Ys_all_o[Q_o] > 0).mean(0)).ravel() >= 0.05) & (np.asarray((Yx_all_o[ref_imp_o] > 0).mean(0)).ravel() >= 0.05))[0]
    perm_o = np.random.RandomState(0).permutation(len(sel_o))
    folds_o = [sel_o[fl] for fl in np.array_split(perm_o, 5)]
    check_arr("imputation", "imputation_sel_genes", sel_o, prep_n["sel"], exact=True)
    for fi in range(5):
        check_arr("imputation", f"imputation_fold_{fi}", folds_o[fi], prep_n["folds_sel"][fi], exact=True)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    df_res = pd.DataFrame(RESULTS)
    n_pass = int((df_res["status"] == "PASS").sum())
    n_fail = int((df_res["status"] == "FAIL").sum())
    print("\n" + "=" * 90)
    print(f"EQUIVALENCE SUMMARY: {n_pass} PASS / {n_fail} FAIL (total {len(df_res)}) in {time.perf_counter() - t_start:.1f}s")
    print("=" * 90)
    out_csv = os.environ.get("EQ_OUT_CSV", "/tmp/eq_results.csv")
    df_res.to_csv(out_csv, index=False)
    if n_fail:
        print("\nFAILED TESTS:")
        print(df_res[df_res["status"] == "FAIL"].to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
