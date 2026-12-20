"""Downstream evaluation: zero-leakage 5-fold gene imputation and COAD out-of-panel validation.

Ports downstream/imputation/src/ (imp_metrics.py, imp_zero_leak.py, imp_runner.py, imp_coad_oop.py)
and research/scripts/run17.py registration faithfully.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

from frost.baselines import (
    align_center,
    align_coral,
    align_mnn_ref,
    compute_auxiliary_celltype_probs,
    sample_stratified_target_with_floor,
)
from frost.config import target_spatial_radius_um
from frost.em.aligner import run_frost_stage1
from frost.em.upstream_usher import run_upstream_usher
from frost.io import find_path, load_lite_assay, read_h5ad_fast, unit_rows
from frost.metrics import pick_holdout_subset
from frost.representations import (
    build_augmented_structure_features,
    compute_niche_pca,
    lognorm_cp10k,
    pca_expr,
    shared_gene_cols,
)
from frost.stage2 import apply_frost_105


# ==============================================================================
# 1. Canonical Li et al. (2022) Metrics & kNN Imputer (imp_metrics.py)
# ==============================================================================
def avg_neighbor_rows(nb: np.ndarray, Y) -> np.ndarray:
    """Average reference expression rows Y[nb[i]] for each query i -> float32 (n_q, n_genes)."""
    n_q, k = nb.shape
    W = sp.csr_matrix(
        (np.full(n_q * k, 1.0 / k, dtype=np.float32), nb.ravel(), np.arange(0, n_q * k + 1, k)),
        shape=(n_q, Y.shape[0]),
    )
    out = W @ Y
    return np.asarray(out.toarray() if sp.issparse(out) else out, dtype=np.float32)


def knn_neighbors(Fq: np.ndarray, Fr: np.ndarray, mu_ref: np.ndarray, max_k: int = 30, n_jobs: int = 4) -> np.ndarray:
    """Return top max_k cosine neighbor indices in Fr for each row of Fq (both centered by mu_ref)."""
    k_eff = min(max_k, Fr.shape[0])
    nn = NearestNeighbors(n_neighbors=k_eff, n_jobs=n_jobs)
    nn.fit(unit_rows(Fr - mu_ref))
    return nn.kneighbors(unit_rows(Fq - mu_ref), return_distance=False)


def knn_impute_multi_k(
    Fq: np.ndarray,
    Fr: np.ndarray,
    Yr,
    mu_ref: np.ndarray,
    ks: Sequence[int] = (10,),
) -> Dict[int, np.ndarray]:
    """Compute kNN imputation for multiple k values with a single NearestNeighbors search."""
    max_k = max(ks)
    nb_all = knn_neighbors(Fq, Fr, mu_ref, max_k=max_k)
    return {int(k): avg_neighbor_rows(nb_all[:, : min(k, nb_all.shape[1])], Yr) for k in ks}


def _pcc_cols(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    Tc = T - T.mean(axis=0, keepdims=True)
    Pc = P - P.mean(axis=0, keepdims=True)
    den = np.sqrt((Tc * Tc).sum(axis=0) * (Pc * Pc).sum(axis=0))
    out = np.full(T.shape[1], np.nan, dtype=np.float64)
    ok = den > 1e-12
    out[ok] = (Tc[:, ok] * Pc[:, ok]).sum(axis=0) / den[ok]
    return out


def _ssim_cols(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Li et al. (2022) cal_ssim with scale_max per column (full 3-term luminance/contrast/structure)."""
    tmax = T.max(axis=0)
    pmax = P.max(axis=0)
    out = np.full(T.shape[1], np.nan, dtype=np.float64)
    ok = (tmax > 1e-12) & (pmax > 1e-12)
    if not ok.any():
        return out
    Ts = T[:, ok] / tmax[ok][None, :]
    Ps = P[:, ok] / pmax[ok][None, :]
    mu1 = Ts.mean(axis=0)
    mu2 = Ps.mean(axis=0)
    var1 = ((Ts - mu1[None, :]) ** 2).mean(axis=0)
    var2 = ((Ps - mu2[None, :]) ** 2).mean(axis=0)
    sig1 = np.sqrt(var1)
    sig2 = np.sqrt(var2)
    sig12 = ((Ts - mu1[None, :]) * (Ps - mu2[None, :])).mean(axis=0)
    L = np.maximum(Ts.max(axis=0), Ps.max(axis=0))
    c1 = (0.01 * L) ** 2
    c2 = (0.03 * L) ** 2
    c3 = c2 / 2.0
    l12 = (2.0 * mu1 * mu2 + c1) / (mu1 ** 2 + mu2 ** 2 + c1)
    c12 = (2.0 * sig1 * sig2 + c2) / (var1 + var2 + c2)
    s12 = (sig12 + c3) / (sig1 * sig2 + c3)
    out[ok] = l12 * c12 * s12
    return out


def _rmse_cols(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Li et al. (2022) RMSE on per-gene z-score standardized vectors (ddof=0)."""
    mt, st = T.mean(axis=0), T.std(axis=0, ddof=0)
    mp, sp_ = P.mean(axis=0), P.std(axis=0, ddof=0)
    out = np.full(T.shape[1], np.nan, dtype=np.float64)
    ok = (st > 1e-12) & (sp_ > 1e-12)
    if not ok.any():
        return out
    zt = (T[:, ok] - mt[ok][None, :]) / st[ok][None, :]
    zp = (P[:, ok] - mp[ok][None, :]) / sp_[ok][None, :]
    out[ok] = np.sqrt(((zt - zp) ** 2).mean(axis=0))
    return out


def _js_cols(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Li et al. (2022) Jensen-Shannon divergence on sum-normalized distributions (natural log)."""
    Tc = np.clip(T, 0.0, None)
    Pc = np.clip(P, 0.0, None)
    st = Tc.sum(axis=0)
    sp_ = Pc.sum(axis=0)
    out = np.full(T.shape[1], np.nan, dtype=np.float64)
    ok = (st > 1e-12) & (sp_ > 1e-12)
    if not ok.any():
        return out
    p = Tc[:, ok] / st[ok][None, :]
    q = Pc[:, ok] / sp_[ok][None, :]
    m = 0.5 * (p + q)
    kl_p = np.where(p > 0, p * np.log(np.where(p > 0, p / np.maximum(m, 1e-300), 1.0)), 0.0).sum(axis=0)
    kl_q = np.where(q > 0, q * np.log(np.where(q > 0, q / np.maximum(m, 1e-300), 1.0)), 0.0).sum(axis=0)
    out[ok] = 0.5 * (kl_p + kl_q)
    return out


def compute_li2022_metrics(truth: np.ndarray, pred: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute per-gene PCC, SSIM, RMSE, JS vectors between truth and pred (n_cells x n_genes)."""
    T = np.asarray(truth, dtype=np.float64)
    P = np.asarray(pred, dtype=np.float64)
    assert T.shape == P.shape, f"Shape mismatch: {T.shape} vs {P.shape}"
    return {
        "pcc": _pcc_cols(T, P),
        "ssim": _ssim_cols(T, P),
        "rmse": _rmse_cols(T, P),
        "js": _js_cols(T, P),
    }


def summarize_gene_metrics(metrics_dict: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Summarize per-gene arrays with median, mean (rounded to 5 decimals), and valid gene count."""
    out: Dict[str, Any] = {}
    for k, arr in metrics_dict.items():
        v = np.asarray(arr, dtype=np.float64)
        ok = np.isfinite(v)
        out[f"{k}_med"] = round(float(np.median(v[ok])), 5) if ok.any() else None
        out[f"{k}_mean"] = round(float(np.mean(v[ok])), 5) if ok.any() else None
        out[f"{k}_n"] = int(ok.sum())
    return out


def compute_accuracy_score(df: pd.DataFrame, metric_cols: Tuple[str, str, str, str] = ("pcc", "ssim", "rmse", "js")) -> pd.DataFrame:
    """Compute Li et al. (2022) Accuracy Score (AS) and normalized AS across methods (matches imp_metrics.py)."""
    out = df.copy()
    M = len(out)
    if M < 2:
        out["as_score"] = 1.0
        out["as_norm01"] = 1.0
        return out
    r_pcc = out[metric_cols[0]].rank(ascending=True, method="average")
    r_ssim = out[metric_cols[1]].rank(ascending=True, method="average")
    r_rmse = out[metric_cols[2]].rank(ascending=False, method="average")
    r_js = out[metric_cols[3]].rank(ascending=False, method="average")
    mean_r = (r_pcc + r_ssim + r_rmse + r_js) / 4.0
    out["as_score"] = mean_r / float(M)
    out["as_norm01"] = (mean_r - 1.0) / float(M - 1)
    return out


# ==============================================================================
# 2. Spatial Binning & QC (imp_runner.py / imp_coad_oop.py)
# ==============================================================================
def aggregate_spatial_bins(
    xy_um: np.ndarray,
    expr: np.ndarray,
    origin_um: np.ndarray,
    bin_um: float,
    min_cells: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean expression and centers for query cells in occupied square bins (matches imp_runner.py:83-100)."""
    xy = np.asarray(xy_um, dtype=np.float64)
    valid = np.isfinite(xy).all(axis=1)
    ij = np.floor((xy[valid] - origin_um[None, :]) / float(bin_um)).astype(np.int64)
    E = np.asarray(expr, dtype=np.float32)[valid]
    keys, inv = np.unique(ij[:, 0] * 1_000_000 + ij[:, 1], return_inverse=True)
    counts = np.bincount(inv, minlength=len(keys))
    keep = counts >= int(min_cells)
    sums = np.zeros((len(keys), E.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, E)
    means = (sums / np.maximum(counts[:, None], 1)).astype(np.float32)
    centers = np.column_stack((
        (keys // 1_000_000) * bin_um + origin_um[0] + 0.5 * bin_um,
        (keys % 1_000_000) * bin_um + origin_um[1] + 0.5 * bin_um,
    ))
    return keys[keep], counts[keep], centers[keep], means[keep]


def aggregate_oop_bins(
    xy: np.ndarray,
    expr_mat: np.ndarray,
    origin: np.ndarray,
    bin_um: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate cell-level matrix into float64 spatial grid means for COAD OOP (matches imp_coad_oop.py:77-90)."""
    ij = np.floor((xy - origin[None, :]) / bin_um).astype(np.int64)
    valid_xy = (ij[:, 0] >= 0) & (ij[:, 1] >= 0)
    ij = ij[valid_xy]
    E = expr_mat[valid_xy]
    keys = ij[:, 0] * 1_000_000 + ij[:, 1]
    uniq, inv = np.unique(keys, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(uniq))
    sums = np.zeros((len(uniq), E.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, E)
    means = sums / np.maximum(cnt[:, None], 1.0)
    return uniq, cnt, means


def compute_spatial_qc(
    pair: str,
    tissue: str,
    xy_um: np.ndarray,
    expected_n_bins_200: Optional[int] = None,
) -> Dict[str, Any]:
    """Summarize physical extent and median nearest-neighbor spacing (NSCLC Lung13 treated as cell-resolution)."""
    xy = np.asarray(xy_um, dtype=np.float64)
    extent = np.ptp(xy, axis=0)
    nn1_med = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])) if len(xy) > 1 else float("nan")
    visium_spot = pair.startswith("dlpfc") or tissue.lower().startswith("cvhrt")
    expected = "Visium spots (~100 um)" if visium_spot else "cell-resolution assay (5-20 um)"
    lo, hi = (50.0, 150.0) if visium_spot else (2.0, 30.0)
    flagged = not (lo <= nn1_med <= hi)
    return {
        "pair_id": pair,
        "tissue": tissue,
        "extent_x_um": float(extent[0]),
        "extent_y_um": float(extent[1]),
        "median_nearest_neighbor_um": nn1_med,
        "nn1_median_um": round(nn1_med, 3),
        "expected_spacing": expected,
        "spacing_flag": bool(flagged),
        "flag_lt30_bins": False if expected_n_bins_200 is None else bool(expected_n_bins_200 < 30),
    }


# ==============================================================================
# 3. Zero-Leakage Preprocessing Helpers (imp_zero_leak.py)
# ==============================================================================
def tile_preserving_cap(
    obs: pd.DataFrame,
    lab: np.ndarray,
    split: np.ndarray,
    max_T: int = 8600,
    max_H: int = 10000,
    tile_um: float = 500.0,
    seed: int = 0,
) -> np.ndarray:
    """Cap large >20k query assays by selecting whole 500 um tiles uniformly (matches imp_zero_leak.py:14-86)."""
    T_idx = np.where(split == "T")[0]
    H_idx = np.where(split == "H")[0]
    if len(T_idx) <= max_T and len(H_idx) <= max_H:
        return np.arange(len(obs), dtype=np.int64)

    if "x" not in obs or "y" not in obs:
        rng = np.random.RandomState(seed)
        kt = np.sort(rng.choice(T_idx, min(len(T_idx), max_T), replace=False))
        kh = np.sort(rng.choice(H_idx, min(len(H_idx), max_H), replace=False))
        return np.sort(np.concatenate([kt, kh]))

    xy = obs[["x", "y"]].to_numpy(dtype=np.float64)
    ox, oy = xy[:, 0].min(), xy[:, 1].min()
    ix = np.floor((xy[:, 0] - ox) / tile_um).astype(np.int64)
    iy = np.floor((xy[:, 1] - oy) / tile_um).astype(np.int64)
    tile_id = ix * 1_000_000 + iy
    rng = np.random.RandomState(seed)

    def _select_side(idx_side: np.ndarray, cap: int) -> np.ndarray:
        if len(idx_side) <= cap:
            return np.sort(idx_side)
        tids = tile_id[idx_side]
        uniq_tiles = np.unique(tids)
        perm_tiles = uniq_tiles[rng.permutation(len(uniq_tiles))]
        picked, total = [], 0
        for tid in perm_tiles:
            cells = idx_side[tids == tid]
            if total == 0 and len(cells) > cap:
                picked.append(np.sort(rng.choice(cells, cap, replace=False)))
                total = cap
                break
            if total + len(cells) <= cap:
                picked.append(cells)
                total += len(cells)
            elif total < int(0.85 * cap):
                need = cap - total
                picked.append(np.sort(rng.choice(cells, need, replace=False)))
                total += need
                break
            else:
                break
        kept = np.sort(np.concatenate(picked))
        vc = pd.Series(lab[idx_side]).value_counts()
        kept_set = set(kept.tolist())
        kept_vc = pd.Series(lab[kept]).value_counts()
        extra = []
        for cls, cnt in vc.items():
            if cnt >= 20 and kept_vc.get(cls, 0) < min(15, cnt // 2):
                pool = np.array([p for p in idx_side[lab[idx_side] == cls] if p not in kept_set], dtype=np.int64)
                if len(pool):
                    extra.append(np.sort(rng.choice(pool, min(len(pool), min(30, cnt)), replace=False)))
        return np.sort(np.concatenate([kept] + extra)) if extra else kept

    return np.sort(np.concatenate([_select_side(T_idx, max_T), _select_side(H_idx, max_H)]))


def pca_cell_masked(
    Xx_lite: sp.csr_matrix,
    Xs_lite: sp.csr_matrix,
    ix_keep: np.ndarray,
    is_keep: np.ndarray,
    n_hvg: int = 2000,
    n_pc: int = 50,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Joint PCA-50 on unmasked shared genes G \\ fold_f (matches imp_zero_leak.pca_cell_masked)."""
    Xj = sp.vstack([Xx_lite[:, ix_keep], Xs_lite[:, is_keep]]).tocsr()
    P, _ = pca_expr(Xj, n_hvg=n_hvg, n_pcs=n_pc, seed=seed)
    nx = Xx_lite.shape[0]
    return P[:nx].astype(np.float32), P[nx:].astype(np.float32)


def precompute_niche_shared_from_arrays(
    Xf_s: sp.csr_matrix,
    ids_full_s: pd.Index,
    var_full_s: pd.DataFrame,
    xy_full_s: np.ndarray,
    Xf_x: sp.csr_matrix,
    ids_full_x: pd.Index,
    var_full_x: pd.DataFrame,
    xy_full_x: np.ndarray,
    ids_s: np.ndarray,
    ids_x: np.ndarray,
    genes_all_upper: Sequence[str],
    k: int = 15,
) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    """Build 15-NN spatial niche count matrices once over all shared genes (matches imp_zero_leak.precompute_niche_shared)."""
    def _build(Xf, full_ids, varf, xy, lite_ids):
        sf = varf["symbol"].str.upper()
        fmap = pd.Series(np.arange(len(sf)), index=sf.values)[~sf.duplicated().values]
        gcols = fmap.reindex(genes_all_upper)
        assert gcols.notna().all(), f"{int(gcols.isna().sum())} shared genes missing in full h5ad"
        Xf_g = Xf[:, gcols.to_numpy(dtype=int)].tocsr()
        pos = pd.Index(full_ids.astype(str)).get_indexer(np.asarray(lite_ids, dtype=str))
        valid = np.where(pos >= 0)[0]
        q = pos[valid]
        k_eff = min(k, len(xy) - 1)
        _, idx = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=4).fit(xy).kneighbors(xy[q])
        keep = idx != q[:, None]
        keep[keep.sum(1) > k_eff, -1] = False
        nb = idx[keep].reshape(len(q), k_eff)
        rows = np.repeat(valid, k_eff)
        W = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, nb.ravel())), shape=(len(lite_ids), Xf_g.shape[0]))
        return (W @ Xf_g).tocsr()

    nx_all = _build(Xf_x, ids_full_x, var_full_x, xy_full_x, ids_x)
    ns_all = _build(Xf_s, ids_full_s, var_full_s, xy_full_s, ids_s)
    return nx_all, ns_all


def niche_pca_from_cache(
    nx_all: sp.csr_matrix,
    ns_all: sp.csr_matrix,
    keep_mask: np.ndarray,
    n_hvg: int = 2000,
    n_pcs: int = 50,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Stage-1 spatial niche joint PCA-50 strictly on unmasked shared genes."""
    niche_s, niche_x = compute_niche_pca(ns_all[:, keep_mask].tocsr(), nx_all[:, keep_mask].tocsr(), n_hvg=n_hvg, n_pcs=n_pcs, seed=seed)
    return niche_s.astype(np.float32), niche_x.astype(np.float32)


def maux_lr_masked(
    Xs_lite: sp.csr_matrix,
    Xx_lite: sp.csr_matrix,
    ix_keep: np.ndarray,
    is_keep: np.ndarray,
    lab_x: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    """Fit USHER logistic-regression M_aux strictly on unmasked shared genes (matches imp_zero_leak.maux_lr_masked)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    Ys = lognorm_cp10k(Xs_lite[:, is_keep])
    Yx = lognorm_cp10k(Xx_lite[:, ix_keep])
    sc = StandardScaler(with_mean=False).fit(Yx)
    clf = LogisticRegression(max_iter=500, C=0.5, n_jobs=4).fit(sc.transform(Yx), lab_x)
    Pr = clf.predict_proba(sc.transform(Ys))
    cls_list = list(classes)
    P = np.zeros((Pr.shape[0], len(cls_list)), dtype=np.float32)
    for j, c in enumerate(clf.classes_):
        if c in cls_list:
            P[:, cls_list.index(c)] = Pr[:, j]
    return P


def prepare_imputation_folds(
    Xq_raw: sp.csr_matrix,
    var_q: pd.DataFrame,
    obs_q: pd.DataFrame,
    split_arr: np.ndarray,
    Xr_raw: sp.csr_matrix,
    var_r: pd.DataFrame,
    obs_r: pd.DataFrame,
    n_folds: int = 5,
    min_det: float = 0.05,
    max_T: int = 8600,
    max_H: int = 10000,
    n_q_eval: int = 10000,
    n_ref_max: int = 20000,
) -> Dict[str, Any]:
    """Reproduce exact imp_runner.py capping, Q/ref subsets, det>=0.05 filter, and RandomState(0) 5-fold gene split."""
    lab_s_full = obs_q["label"].to_numpy().astype(str)
    lab_x_full = obs_r["label"].to_numpy().astype(str)
    kept_q = tile_preserving_cap(obs_q, lab_s_full, split_arr, max_T=max_T, max_H=max_H)
    Xs_cap = Xq_raw[kept_q].tocsr()
    obs_s_cap = obs_q.iloc[kept_q]
    split = split_arr[kept_q]
    T_idx = np.where(split == "T")[0]
    H_idx = np.where(split == "H")[0]
    Q_idx = pick_holdout_subset(H_idx, n_q_eval, seed=0)

    rng_ref = np.random.RandomState(0)
    ref_idx = np.sort(rng_ref.choice(len(lab_x_full), min(n_ref_max, len(lab_x_full)), replace=False))
    classes = np.array(sorted(set(lab_x_full)))

    ix_all, is_all, G_all = shared_gene_cols(var_r, var_q)
    G_arr = np.asarray(G_all)
    Ys_all = lognorm_cp10k(Xs_cap[:, is_all])
    Yx_all = lognorm_cp10k(Xr_raw[:, ix_all])
    det_q = np.asarray((Ys_all[Q_idx] > 0).mean(0)).ravel()
    det_r = np.asarray((Yx_all[ref_idx] > 0).mean(0)).ravel()
    sel = np.where((det_q >= min_det) & (det_r >= min_det))[0]
    assert len(sel) >= n_folds, f"Too few evaluated genes ({len(sel)}) for {n_folds} folds"

    perm = np.random.RandomState(0).permutation(len(sel))
    folds_sel = [sel[fl] for fl in np.array_split(perm, n_folds)]
    folds_genes_upper = [G_arr[fs].tolist() for fs in folds_sel]
    return {
        "kept_q": kept_q,
        "Xs_cap": Xs_cap,
        "obs_s_cap": obs_s_cap,
        "T_idx": T_idx,
        "H_idx": H_idx,
        "Q_idx": Q_idx,
        "ref_idx": ref_idx,
        "classes": classes,
        "ix_all": ix_all,
        "is_all": is_all,
        "G_arr": G_arr,
        "Ys_all": Ys_all,
        "Yx_all": Yx_all,
        "sel": sel,
        "folds_sel": folds_sel,
        "folds_genes_upper": folds_genes_upper,
    }


def round_usher_map_fp16(F: np.ndarray) -> np.ndarray:
    """USHER map as the original pipeline sees it: usher_orig_worker.py:88 saves float16, imp_runner.py:187 reloads float32."""
    return np.asarray(F).astype(np.float16).astype(np.float32)


def run_zero_leak_cv_pair(
    pair_id: str,
    tissue: str,
    rep: str,
    Xq_raw: sp.csr_matrix,
    var_q: pd.DataFrame,
    xy_q: np.ndarray,
    obs_q: pd.DataFrame,
    train_idx: np.ndarray,
    holdout_idx: np.ndarray,
    Xr_raw: sp.csr_matrix,
    var_r: pd.DataFrame,
    xy_r: np.ndarray,
    obs_r: pd.DataFrame,
    Fx_full: Optional[np.ndarray] = None,
    n_folds: int = 5,
    seed: int = 0,
    min_det: float = 0.05,
    methods: Sequence[str] = ("usher", "frost"),
    seeds: Optional[Sequence[int]] = None,
    usher_seeds: Optional[Sequence[int]] = None,
    device: Optional[str] = None,
    gate_device: str = "auto",
    masked_scgpt_folds: Optional[Dict[int, np.ndarray]] = None,
    full_q: Optional[Tuple[sp.csr_matrix, pd.DataFrame, pd.DataFrame, np.ndarray]] = None,
    full_r: Optional[Tuple[sp.csr_matrix, pd.DataFrame, pd.DataFrame, np.ndarray]] = None,
    upstream_usher_dir: str = "/kaggle/working/usher_upstream",
) -> Dict[str, Any]:
    """Execute 5-fold zero-leakage gene masking imputation benchmark matching imp_runner.py.

    `seeds` (default `(seed,)`) are the USHER/FROST-EM seeds looped inside each fold, as imp_runner.py does (fold split,
    reference sample, PCA, niche, aux probabilities and targets are seed-independent and computed once per fold).
    `usher_seeds` (default = `seeds`) restricts the USHER baseline to a subset of those seeds; FROST does not read any
    USHER output (own P_def/tgt_frost/niche/EM), so skipping USHER for a seed leaves FROST unchanged.
    The USHER map is rounded to float16 and cast back to float32, as imp_runner.py:187 does after usher_orig_worker.py:88.
    """
    seeds_t = tuple(int(x) for x in (seeds if seeds is not None else (seed,)))
    usher_seeds_t = seeds_t if usher_seeds is None else tuple(int(x) for x in usher_seeds)
    split_arr = np.full(len(obs_q), "other", dtype=object)
    split_arr[train_idx] = "T"
    split_arr[holdout_idx] = "H"
    obs_q_xy = obs_q.copy()
    obs_q_xy["x"] = xy_q[:, 0]
    obs_q_xy["y"] = xy_q[:, 1]

    prep = prepare_imputation_folds(Xq_raw, var_q, obs_q_xy, split_arr, Xr_raw, var_r, obs_r, n_folds=n_folds, min_det=min_det)
    Xs_cap = prep["Xs_cap"]
    obs_s_cap = prep["obs_s_cap"]
    T_idx, H_idx, Q_idx = prep["T_idx"], prep["H_idx"], prep["Q_idx"]
    ref_idx = prep["ref_idx"]
    classes = prep["classes"]
    ix_all, is_all, G_arr = prep["ix_all"], prep["is_all"], prep["G_arr"]
    Ys_all, Yx_all = prep["Ys_all"], prep["Yx_all"]
    folds_sel = prep["folds_sel"]
    lab_ref = obs_r["label"].to_numpy().astype(str)
    xy_s = obs_s_cap[["x", "y"]].to_numpy(dtype=np.float64)
    xy_x = np.asarray(xy_r, dtype=np.float64)
    xy_eval_um = xy_s[Q_idx]
    bin_origin_um = xy_eval_um.min(axis=0)
    r_max_um = 200.0 if (tissue.lower() == "dlpfc" or tissue.lower().startswith("cvhrt")) else 100.0

    # Precompute 15-NN niche matrices once on full tissue H5AD if supplied, else lite
    print(f"[{pair_id}] precomputing niche matrices ...", flush=True)
    if full_q is not None and full_r is not None:
        nx_all, ns_all = precompute_niche_shared_from_arrays(
            full_q[0], full_q[1].index, full_q[2], full_q[3],
            full_r[0], full_r[1].index, full_r[2], full_r[3],
            obs_s_cap.index.astype(str), obs_r.index.astype(str),
            G_arr.tolist(), k=15,
        )
    else:
        nx_all, ns_all = precompute_niche_shared_from_arrays(
            Xs_cap, obs_s_cap.index, var_q, xy_s,
            Xr_raw, obs_r.index, var_r, xy_x,
            obs_s_cap.index.astype(str), obs_r.index.astype(str),
            G_arr.tolist(), k=15,
        )

    want = set(methods)
    gene_rows: List[Dict[str, Any]] = []
    bin_gene_rows: List[Dict[str, Any]] = []
    gate_cache: Dict[tuple, Dict[str, Any]] = {}
    n_bins_200 = None

    _t_cv = time.time()
    for fi, fold_idx in enumerate(folds_sel):
        print(f"[{pair_id}] fold {fi}: PCA on kept genes ({time.time() - _t_cv:.0f}s)", flush=True)
        keep_mask = np.ones(len(G_arr), dtype=bool)
        keep_mask[fold_idx] = False
        ix_keep = ix_all[keep_mask]
        is_keep = is_all[keep_mask]
        fold_genes = G_arr[fold_idx]

        Fx_pca, Fs_pca = pca_cell_masked(Xr_raw, Xs_cap, ix_keep, is_keep, n_hvg=2000, n_pc=50, seed=0)
        if rep == "pca":
            Fx_rep, Fs_rep = Fx_pca, Fs_pca
        else:
            if masked_scgpt_folds is None or fi not in masked_scgpt_folds:
                raise ValueError(f"Missing masked scGPT embeddings for fold {fi} of {pair_id}")
            assert Fx_full is not None
            Fx_rep = np.asarray(Fx_full, dtype=np.float32)
            Fs_rep = np.asarray(masked_scgpt_folds[fi], dtype=np.float32)

        truth_Q = Ys_all[Q_idx][:, fold_idx].toarray().astype(np.float32)
        Yr_fold = Yx_all[ref_idx][:, fold_idx].tocsr()
        Fr_eval = Fx_rep[ref_idx]
        mu_ref = Fx_rep.mean(0)

        def _score_method(mname: str, Fmap: np.ndarray, Fr_use=Fr_eval, mu_use=mu_ref, seed_val: int = seeds_t[0]):
            nonlocal n_bins_200
            pred_Q = knn_impute_multi_k(Fmap[Q_idx], Fr_use, Yr_fold, mu_use, ks=(10,))[10]
            met_c = compute_li2022_metrics(truth_Q, pred_Q)
            for gi, gsym in enumerate(fold_genes):
                gene_rows.append({
                    "method": mname, "seed": seed_val, "fold": fi, "gene": str(gsym),
                    "pcc": float(met_c["pcc"][gi]), "ssim": float(met_c["ssim"][gi]),
                    "rmse": float(met_c["rmse"][gi]), "js": float(met_c["js"][gi]),
                })
            for bin_um in (100, 200):
                bids, _, _, t_bin = aggregate_spatial_bins(xy_eval_um, truth_Q, bin_origin_um, bin_um, min_cells=5)
                _, _, _, p_bin = aggregate_spatial_bins(xy_eval_um, pred_Q, bin_origin_um, bin_um, min_cells=5)
                nb = int(len(bids))
                if bin_um == 200 and n_bins_200 is None:
                    n_bins_200 = nb
                bmet = compute_li2022_metrics(t_bin, p_bin) if nb else {m: np.full(len(fold_genes), np.nan) for m in ("pcc", "ssim", "rmse", "js")}
                for gi, gsym in enumerate(fold_genes):
                    bin_gene_rows.append({
                        "method": mname, "seed": seed_val, "fold": fi, "gene": str(gsym),
                        "bin_um": bin_um, "n_bins": nb,
                        "pcc": float(bmet["pcc"][gi]), "ssim": float(bmet["ssim"][gi]),
                        "rmse": float(bmet["rmse"][gi]), "js": float(bmet["js"][gi]),
                    })

        if "raw" in want:
            _score_method("raw", Fs_rep)
        if "center" in want:
            _score_method("center", align_center(Fs_rep, Fx_rep, T_idx))
        if "coral" in want:
            _score_method("coral", align_coral(Fs_rep, Fx_rep, T_idx))
        if "mnn_ref" in want:
            _score_method("mnn_ref", align_mnn_ref(Fs_rep, Fx_rep, T_idx)[0])
        if "pca_shared_knn" in want:
            _score_method("pca_shared_knn", align_center(Fs_pca, Fx_pca, T_idx), Fr_use=Fx_pca[ref_idx], mu_use=Fx_pca.mean(0))

        if "usher" in want and usher_seeds_t:
            print(f"[{pair_id}] fold {fi}: LR auxiliary labels ({time.time() - _t_cv:.0f}s)", flush=True)
            P_lr = maux_lr_masked(Xs_cap, Xr_raw, ix_keep, is_keep, lab_ref, classes)
            lab_lr = classes[P_lr.argmax(1)]
            tgt_usher = sample_stratified_target_with_floor(lab_lr[T_idx], lab_ref, floor=200, n_tgt=20000, seed=1)
            for sd in usher_seeds_t:
                print(f"[{pair_id}] fold {fi}: USHER seed {sd} start ({time.time() - _t_cv:.0f}s)", flush=True)
                F_u, _ = run_upstream_usher(
                    Fs_rep, T_idx, P_lr, Fx_rep, tgt_usher, lab_ref, classes,
                    seed=sd, upstream_base_dir=upstream_usher_dir, device=device,
                )
                F_u = round_usher_map_fp16(F_u)
                _score_method("usher", F_u, seed_val=sd)
                del F_u

        if "frost" in want or "frost_em" in want:
            print(f"[{pair_id}] fold {fi}: FROST aux labels + niche PCA ({time.time() - _t_cv:.0f}s)", flush=True)
            P_def, lab_def = compute_auxiliary_celltype_probs(Fs_rep, Fx_rep, T_idx, lab_ref, classes, k=15)
            tgt_frost = sample_stratified_target_with_floor(lab_def[T_idx], lab_ref, floor=200, n_tgt=20000, seed=1)
            niche_s, niche_x = niche_pca_from_cache(nx_all, ns_all, keep_mask, n_hvg=2000, n_pcs=50, seed=0)
            s_norm = float(np.mean(np.linalg.norm(Fx_rep, axis=1))) / max(float(np.mean(np.linalg.norm(niche_x, axis=1))), 1e-8)
            F_ss = np.hstack([Fs_rep, s_norm * niche_s]).astype(np.float32)
            F_tt = np.hstack([Fx_rep, s_norm * niche_x]).astype(np.float32)
            dep_s_k = np.asarray(Xs_cap[:, is_keep].sum(1)).ravel().astype(np.float64)
            dr_x = float(np.median(np.asarray(Xr_raw[:, ix_keep].sum(1)).ravel()))
            for sd in seeds_t:
                F0_eb0, _ = run_frost_stage1(Fs_rep, T_idx, P_def, Fx_rep, tgt_frost, lab_ref, classes, F_ss, F_tt, seed=sd, device=device)
                Zc, _, Fm, _ = apply_frost_105(
                    F0_eb0, Fx_rep, T_idx, ref_idx, lab_ref, xy_s, xy_x, dep_s_k, dr_x,
                    r_max_um=r_max_um, gate_cache=gate_cache, fast_gate=True, device=gate_device,
                )
                if "frost_em" in want:
                    _score_method("frost_em", Zc, seed_val=sd)
                if "frost" in want:
                    _score_method("frost", Fm, seed_val=sd)

    df_c = pd.DataFrame(gene_rows)
    df_b = pd.DataFrame(bin_gene_rows)
    summary_rows: List[Dict[str, Any]] = []
    if not df_c.empty:
        for (mname, sd_), grp in df_c.groupby(["method", "seed"]):
            row: Dict[str, Any] = {"pair_id": pair_id, "method": mname, "seed": int(sd_)}
            for m in ("pcc", "ssim", "rmse", "js"):
                vals = grp[m].dropna().to_numpy(dtype=np.float64)
                row[f"{m}_med"] = float(np.median(vals)) if len(vals) else np.nan
            for m in ("pcc", "ssim", "rmse", "js"):
                vals = grp[m].dropna().to_numpy(dtype=np.float64)
                row[f"{m}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            row.update({"n_genes": int(len(grp)), "level": "cell", "n_bins": np.nan, "flag_lt30_bins": False, "bin_um": np.nan})
            summary_rows.append(row)
    if not df_b.empty:
        for (mname, sd_, bin_um), grp in df_b.groupby(["method", "seed", "bin_um"]):
            nb = int(grp["n_bins"].min())
            row = {"pair_id": pair_id, "method": mname, "seed": int(sd_)}
            for m in ("pcc", "ssim", "rmse", "js"):
                vals = grp[m].dropna().to_numpy(dtype=np.float64)
                row[f"{m}_med"] = float(np.median(vals)) if len(vals) else np.nan
            for m in ("pcc", "ssim", "rmse", "js"):
                vals = grp[m].dropna().to_numpy(dtype=np.float64)
                row[f"{m}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            row.update({"n_genes": int(len(grp)), "level": f"bin{int(bin_um)}", "n_bins": nb, "flag_lt30_bins": bool(nb < 30), "bin_um": float(bin_um)})
            summary_rows.append(row)

    return {
        "summary": pd.DataFrame(summary_rows),
        "per_gene_cell": df_c,
        "per_gene_bin": df_b,
        "qc": compute_spatial_qc(pair_id, tissue, xy_eval_um, expected_n_bins_200=n_bins_200),
    }


# ==============================================================================
# 4. COAD Marker-Channel FFT Affine Registration (run17.py)
# ==============================================================================
def load_or_register_coad_affine(
    src_assay: str,
    tgt_assay: str = "xenium5k",
    grid_um: float = 50.0,
    roots: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Load precomputed COAD `registration.json` if present, else compute marker-channel FFT affine transform."""
    reg_path = find_path(["registration.json"], roots=roots)
    if reg_path is not None:
        with open(reg_path, "r") as f:
            reg = json.load(f)
        if src_assay in reg and "marker" in reg[src_assay]:
            entry = dict(reg[src_assay]["marker"])
            entry["centroid_src"] = list(reg[src_assay]["centroid_src"])
            return entry
    return register_coad_marker_affine(src_assay, tgt_assay=tgt_assay, grid_um=grid_um, roots=roots)


def register_coad_marker_affine(
    src_assay: str,
    tgt_assay: str = "xenium5k",
    grid_um: float = 50.0,
    roots: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute marker-channel FFT affine alignment (`angle`, `flip`, `scale`, `tx_um`, `ty_um`) onto Xenium 5K."""
    epi_markers = ("EPCAM", "KRT8", "KRT18", "KRT19", "CDH1")
    imm_markers = ("PTPRC", "CD3E", "CD68", "MS4A1")

    def _load_full_markers(assay: str, epi_g: Sequence[str], imm_g: Sequence[str]):
        p_full = find_path([f"spatch_coad/{assay}_tx/transcriptome/adata.h5ad"], roots=roots)
        if p_full is not None:
            X, obs, var, xy = read_h5ad_fast(p_full, obs_cols=("high_quality",))
            assert X is not None
            if "high_quality" in obs.columns:
                hq = obs["high_quality"].astype(int).to_numpy() == 1
                X, xy = X[hq], xy[hq]
        else:
            X, _, var, xy = load_lite_assay("coad", assay, roots=roots)
        sym = var["symbol"].astype(str).str.upper()
        ecols = np.flatnonzero(sym.isin(epi_g).to_numpy())
        icols = np.flatnonzero(sym.isin(imm_g).to_numpy())
        epi = np.asarray(X[:, ecols].astype(np.float32).log1p().mean(axis=1)).ravel() if len(ecols) else np.zeros(len(xy), np.float32)
        imm = np.asarray(X[:, icols].astype(np.float32).log1p().mean(axis=1)).ravel() if len(icols) else np.zeros(len(xy), np.float32)
        return xy.astype(np.float64), epi, imm, set(sym.tolist())

    def _raster(xy: np.ndarray, vals: np.ndarray, origin: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        ij = np.clip(np.floor((xy - origin) / grid_um).astype(int), 0, np.array(shape) - 1)
        flat = ij[:, 1] * shape[0] + ij[:, 0]
        n = shape[0] * shape[1]
        return np.stack([np.bincount(flat, weights=vals[:, c], minlength=n).reshape(shape[1], shape[0]) for c in range(vals.shape[1])]).astype(np.float32)

    def _zscore(chans: np.ndarray, tissue: np.ndarray) -> np.ndarray:
        out = np.zeros_like(chans)
        for i in range(len(chans)):
            v = chans[i][tissue]
            if v.size and v.std() > 1e-8:
                out[i][tissue] = (chans[i][tissue] - v.mean()) / v.std()
        return out

    def _transform_xy(xy: np.ndarray, angle_deg: float, flip: bool, scale: float, centroid: np.ndarray) -> np.ndarray:
        p = xy - centroid
        if flip:
            p = p * np.array([-1.0, 1.0])
        th = np.radians(angle_deg)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return (p @ rot.T) * scale

    xy_x, epi_x, imm_x, sym_x = _load_full_markers(tgt_assay, epi_markers, imm_markers)
    xy_s, epi_s, imm_s, sym_s = _load_full_markers(src_assay, epi_markers, imm_markers)
    common = sym_x & sym_s
    epi_g = [g for g in epi_markers if g in common]
    imm_g = [g for g in imm_markers if g in common]
    if len(epi_g) < len(epi_markers) or len(imm_g) < len(imm_markers):
        xy_x, epi_x, imm_x, _ = _load_full_markers(tgt_assay, epi_g, imm_g)
        xy_s, epi_s, imm_s, _ = _load_full_markers(src_assay, epi_g, imm_g)

    tgt_origin = xy_x.min(0)
    tgt_shape = tuple((np.ceil((xy_x.max(0) - tgt_origin) / grid_um) + 1).astype(int))
    dm_t = _raster(xy_x, np.stack([np.ones(len(xy_x), np.float32), epi_x, imm_x], axis=1), tgt_origin, tgt_shape)
    dens_t = dm_t[0]
    tgt_chans = np.stack([
        dens_t,
        np.divide(dm_t[1], dens_t, out=np.zeros_like(dens_t), where=dens_t > 0),
        np.divide(dm_t[2], dens_t, out=np.zeros_like(dens_t), where=dens_t > 0),
    ])
    tgt_z = _zscore(tgt_chans, dens_t > 0)

    centroid = xy_s.mean(0)
    dmv_s = np.stack([np.ones(len(xy_s), np.float32), epi_s, imm_s], axis=1)
    best: Optional[Dict[str, Any]] = None
    for angle in range(0, 360, 2):
        for flip in (False, True):
            for scale in [round(0.8 + 0.05 * i, 2) for i in range(10)]:
                txy = _transform_xy(xy_s, angle, flip, scale, centroid)
                s_org = txy.min(0)
                s_shp = tuple((np.ceil((txy.max(0) - s_org) / grid_um) + 1).astype(int))
                dm_s = _raster(txy, dmv_s, s_org, s_shp)
                ds_ = dm_s[0]
                chans_s = np.stack([
                    ds_,
                    np.divide(dm_s[1], ds_, out=np.zeros_like(ds_), where=ds_ > 0),
                    np.divide(dm_s[2], ds_, out=np.zeros_like(ds_), where=ds_ > 0),
                ])
                src_z = _zscore(chans_s, ds_ > 0)
                corr = None
                for c in range(len(src_z)):
                    r = fftconvolve(tgt_z[c], src_z[c][::-1, ::-1], mode="full")
                    corr = r if corr is None else corr + r
                py, px = np.unravel_index(np.argmax(corr), corr.shape)
                dy, dx_ = py - (s_shp[1] - 1), px - (s_shp[0] - 1)
                cand = {
                    "angle": angle,
                    "flip": flip,
                    "scale": scale,
                    "score": float(corr[py, px]),
                    "tx_um": round(float(tgt_origin[0] + dx_ * grid_um - s_org[0]), 1),
                    "ty_um": round(float(tgt_origin[1] + dy * grid_um - s_org[1]), 1),
                    "centroid_src": centroid.tolist(),
                }
                if best is None or cand["score"] > best["score"]:
                    best = cand
    assert best is not None
    return best


def apply_coad_affine(xy: np.ndarray, reg: Dict[str, Any]) -> np.ndarray:
    """Apply `register_coad_marker_affine` transform to `(n, 2)` spatial coordinates."""
    p = np.asarray(xy, dtype=np.float64) - np.asarray(reg["centroid_src"], dtype=np.float64)
    if reg["flip"]:
        p = p * np.array([-1.0, 1.0])
    th = np.radians(float(reg["angle"]))
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return (p @ rot.T) * float(reg["scale"]) + np.array([float(reg["tx_um"]), float(reg["ty_um"])])
