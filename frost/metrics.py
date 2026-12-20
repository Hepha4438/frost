"""Benchmark metrics: scIB v2 (batch_v2, bio_v2, total_v2), kNN label transfer, and spatial metrics.

All computations match research/scripts/run05.py, run04b.py, run11.py, run18.py, run22.py, and run45.py verbatim.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.neighbors import NearestNeighbors

from frost.config import FROST_HYPERPARAMS
from frost.io import unit_rows
from frost.stage2 import build_spatial_graph


def mode_rows(arr: np.ndarray) -> np.ndarray:
    """Vectorized row-wise mode with ties broken by smallest sorted label (matches run18.mode_rows)."""
    a = np.asarray(arr)
    classes, codes = np.unique(a.ravel(), return_inverse=True)
    codes = codes.reshape(a.shape)
    cnt = np.zeros((a.shape[0], len(classes)), np.int32)
    np.add.at(cnt, (np.repeat(np.arange(a.shape[0]), a.shape[1]), codes.ravel()), 1)
    return classes[cnt.argmax(1)]


def balanced_accuracy_on_groups(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Sequence[str],
) -> Optional[float]:
    """Balanced accuracy restricted to `groups`, rounded to 4 decimals (matches run05.bacc_on)."""
    m = np.isin(y_true, list(groups))
    return round(float(balanced_accuracy_score(y_true[m], y_pred[m])), 4) if m.sum() else None


def pick_holdout_subset(
    idx: np.ndarray,
    n_max: int = 10000,
    seed: int = 0,
) -> np.ndarray:
    """Deterministically subsample up to `n_max` indices in sorted order (matches run04b.pick)."""
    idx = np.asarray(idx)
    return idx if len(idx) <= n_max else np.sort(idx[np.random.RandomState(seed).choice(len(idx), n_max, replace=False)])


def build_scib_eval_indices(
    holdout_idx: np.ndarray,
    lab_src: np.ndarray,
    lab_ref: np.ndarray,
    groups: Sequence[str],
    n_max: int = 1000,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-class balanced evaluation indices from holdout source and full reference (matches run11.build_eval_idx)."""
    rng = np.random.RandomState(seed)
    idx_s, idx_t = [], []
    holdout_idx = np.asarray(holdout_idx)
    lab_src = np.asarray(lab_src)
    lab_ref = np.asarray(lab_ref)
    for c in groups:
        pool_s = holdout_idx[lab_src[holdout_idx] == c]
        pool_t = np.where(lab_ref == c)[0]
        k = min(n_max, len(pool_s), len(pool_t))
        if k == 0:
            continue
        idx_s.append(rng.choice(pool_s, k, replace=False))
        idx_t.append(rng.choice(pool_t, k, replace=False))
    if not idx_s or not idx_t:
        raise ValueError(f"build_scib_eval_indices: no groups from {list(groups)[:8]} present on both sides.")
    return np.concatenate(idx_s), np.concatenate(idx_t)


def transferred_labels(
    F_aligned: np.ndarray,
    Fx_ref: np.ndarray,
    ref_idx: np.ndarray,
    lab_ref: np.ndarray,
    eval_idx: np.ndarray,
    k: int = 15,
) -> np.ndarray:
    """Predict query cell labels via cosine kNN majority vote over reference cells (matches run45.transferred_labels)."""
    mu = Fx_ref.mean(0)
    nn = (
        NearestNeighbors(n_neighbors=k, n_jobs=4)
        .fit(unit_rows(Fx_ref[ref_idx] - mu))
        .kneighbors(unit_rows(np.asarray(F_aligned, np.float32)[eval_idx] - mu), return_distance=False)
    )
    return mode_rows(np.asarray(lab_ref)[ref_idx][nn])


def moran_i(Wn, y: np.ndarray) -> float | np.ndarray:
    """Global Moran's I for row-standardized matrix Wn (1D scalar or 2D column vector; matches run45.moran_i)."""
    y = np.asarray(y, np.float64)
    one_d = y.ndim == 1
    Y = y[:, None] if one_d else y
    Z = Y - Y.mean(0, keepdims=True)
    num = np.einsum("ij,ij->j", Z, Wn @ Z)
    den = np.einsum("ij,ij->j", Z, Z)
    out = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return float(out[0]) if one_d else out


def compute_pas_graph(nn_idx: np.ndarray, ok: np.ndarray, lab: np.ndarray) -> Tuple[Optional[float], int]:
    """Radius-capped plurality-neighbor PAS excluding isolated/unlabeled cells (matches run45.pas)."""
    lab = np.asarray(lab)
    codes, _ = pd.factorize(lab)
    nb = np.where(ok, codes[nn_idx], -1)
    keep = ok.any(1) & (codes >= 0)
    maj = np.full(len(lab), -1)
    for i in np.where(keep)[0]:
        v = nb[i][nb[i] >= 0]
        if len(v) == 0:
            keep[i] = False
            continue
        maj[i] = np.bincount(v).argmax()
    n_drop = int(len(lab) - keep.sum())
    if keep.sum() == 0:
        return None, n_drop
    return float((maj[keep] != codes[keep]).mean()), n_drop


def compute_pas_knn(xy: np.ndarray, lab: np.ndarray, k: int = 10) -> Optional[float]:
    """SpatialPCA-style Euclidean kNN PAS: abnormal if same-label count < k / 2.0 (matches run45.pas_chuan)."""
    lab = np.asarray(lab)
    n = len(lab)
    kk = int(min(k, n - 1))
    if kk < 1:
        return None
    _, idx = NearestNeighbors(n_neighbors=kk + 1).fit(xy).kneighbors(xy)
    same = (lab[idx[:, 1:]] == lab[:, None]).sum(1)
    return round(float((same < kk / 2.0).mean()), 4)


def compute_spatial_metrics(
    F_aligned: np.ndarray,
    Fx_ref: np.ndarray,
    ref_idx: np.ndarray,
    lab_ref: np.ndarray,
    lab_qry_true: np.ndarray,
    xy_qry: np.ndarray,
    q_idx: np.ndarray,
    r_max_um: float = 100.0,
) -> Dict[str, Any]:
    """Compute ST-ARI, radius-capped PAS (k=15), PAS10, and PAS15 on holdout subset `q_idx` (matches run45)."""
    dd = transferred_labels(F_aligned, Fx_ref, ref_idx, lab_ref, q_idx, k=15)
    lab_true_q = np.asarray(lab_qry_true)[q_idx]
    xy_q = np.asarray(xy_qry[q_idx], dtype=np.float64)

    _, nn_q, ok_q, _, _ = build_spatial_graph(xy_q, k=15, r_max=r_max_um)
    pas_p, n_iso = compute_pas_graph(nn_q, ok_q, dd)
    pas_t, _ = compute_pas_graph(nn_q, ok_q, lab_true_q)

    # Exact run45.st_chuan filtering of missing labels prior to ARI / PAS10
    p_ = np.asarray(dd).astype(str)
    t_ = np.asarray(lab_true_q).astype(str)
    valid = ~(pd.isna(p_) | pd.isna(t_))
    p_, t_, xy_v = p_[valid], t_[valid], xy_q[valid]

    st_ari = round(float(adjusted_rand_score(t_, p_)), 4) if len(p_) >= 20 else None
    pas10_pred = compute_pas_knn(xy_v, p_, k=10) if len(p_) >= 20 else None
    pas10_true = compute_pas_knn(xy_v, t_, k=10) if len(p_) >= 20 else None
    pas15_pred = compute_pas_knn(xy_v, p_, k=15) if len(p_) >= 20 else None
    pas15_true = compute_pas_knn(xy_v, t_, k=15) if len(p_) >= 20 else None

    return {
        "st_ari": st_ari,
        "pas_pred": None if pas_p is None else round(pas_p, 4),
        "pas_true": None if pas_t is None else round(pas_t, 4),
        "pas_abs_dev": None if (pas_p is None or pas_t is None) else round(abs(pas_p - pas_t), 4),
        "pas10_pred": pas10_pred,
        "pas10_true": pas10_true,
        "pas10_abs_dev": None if (pas10_pred is None or pas10_true is None) else round(abs(pas10_pred - pas10_true), 4),
        "pas15_pred": pas15_pred,
        "pas15_true": pas15_true,
        "pas15_abs_dev": None if (pas15_pred is None or pas15_true is None) else round(abs(pas15_pred - pas15_true), 4),
        "n_isolated": n_iso,
    }


def compute_scib_v2(
    F_aligned: np.ndarray,
    Fx_ref: np.ndarray,
    lab_src_ev: np.ndarray,
    lab_tgt_ev: np.ndarray,
    idx_src: np.ndarray,
    idx_tgt: np.ndarray,
    scib_k: int = 90,
    seed: int = 0,
) -> Dict[str, Any]:
    """Evaluate scIB-metrics pack using individual functions and Leiden clustering (matches run11.metrics_pack)."""
    import scib_metrics as sm
    from scib_metrics.nearest_neighbors import pynndescent

    mu = Fx_ref.mean(0)
    X = unit_rows(np.vstack([F_aligned[idx_src] - mu, Fx_ref[idx_tgt] - mu])).astype(np.float32)
    labels = np.concatenate([np.asarray(lab_src_ev)[idx_src], np.asarray(lab_tgt_ev)[idx_tgt]])
    batch = np.array(["src"] * len(idx_src) + ["tgt"] * len(idx_tgt))
    out: Dict[str, Any] = {}
    warns = []

    def safe(name: str, fn):
        if not hasattr(sm, name):
            warns.append(f"scib_metrics missing {name}")
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fn()
        except Exception as exc:
            warns.append(f"{name} error: {exc!r}")
            return None

    nn = pynndescent(X, n_neighbors=min(scib_k, len(X) - 1), random_state=seed)
    out["ilisi"] = safe("ilisi_knn", lambda: round(float(sm.ilisi_knn(nn, batch)), 4))
    out["clisi"] = safe("clisi_knn", lambda: round(float(sm.clisi_knn(nn, labels)), 4))
    out["kbet"] = safe("kbet_per_label", lambda: round(float(sm.kbet_per_label(nn, batch, labels)), 4))
    na = safe("nmi_ari_cluster_labels_leiden", lambda: sm.nmi_ari_cluster_labels_leiden(nn, labels, n_jobs=1))
    out["nmi"], out["ari"] = (round(float(na["nmi"]), 4), round(float(na["ari"]), 4)) if na else (None, None)
    out["asw"] = safe("silhouette_label", lambda: round(float(sm.silhouette_label(X, labels)), 4))
    out["bras"] = safe("bras", lambda: round(float(sm.bras(X, labels, batch)), 4))
    out["graph_conn"] = safe("graph_connectivity", lambda: round(float(sm.graph_connectivity(nn, labels)), 4))
    out["batch_asw"] = safe("silhouette_batch", lambda: round(float(sm.silhouette_batch(X, labels, batch)), 4))
    out["iso_labels"] = safe("isolated_labels", lambda: round(float(sm.isolated_labels(X, labels, batch)), 4))

    bm = [out[k_] for k_ in ("ilisi", "kbet", "bras") if out[k_] is not None]
    om = [out[k_] for k_ in ("nmi", "ari", "clisi", "asw") if out[k_] is not None]
    out["batch"] = round(float(np.mean(bm)), 4) if bm else None
    out["bio"] = round(float(np.mean(om)), 4) if om else None
    out["total"] = round(0.4 * out["batch"] + 0.6 * out["bio"], 4) if (out["batch"] is not None and out["bio"] is not None) else None

    b2 = [out[k_] for k_ in ("bras", "ilisi", "kbet", "graph_conn") if out.get(k_) is not None]
    o2 = [out[k_] for k_ in ("iso_labels", "nmi", "ari", "asw", "clisi") if out.get(k_) is not None]
    out["batch_v2"] = round(float(np.mean(b2)), 4) if b2 else None
    out["bio_v2"] = round(float(np.mean(o2)), 4) if o2 else None
    out["total_v2"] = round(0.4 * out["batch_v2"] + 0.6 * out["bio_v2"], 4) if (out["batch_v2"] is not None and out["bio_v2"] is not None) else None
    out["n_eval"] = {"src": int(len(idx_src)), "tgt": int(len(idx_tgt))}
    out["_warnings"] = warns
    return out


def evaluate_alignment(
    F_aligned: np.ndarray,
    Fx_ref: np.ndarray,
    holdout_idx: np.ndarray,
    ref_idx: np.ndarray,
    lab_src_ev: np.ndarray,
    lab_tgt_ev: np.ndarray,
    lab_qry_raw: np.ndarray,
    lab_ref_raw: np.ndarray,
    xy_qry: np.ndarray,
    groups_ev: Sequence[str],
    r_max_um: float,
    seed: int = 0,
    scib_k: int = 90,
) -> Dict[str, Any]:
    """Compute complete benchmark metric dict matching `per_seed_25pairs.csv` schema."""
    q_idx = pick_holdout_subset(holdout_idx, n_max=int(FROST_HYPERPARAMS["n_holdout_eval_q"]), seed=0)
    idx_src, idx_tgt = build_scib_eval_indices(
        holdout_idx, lab_src_ev, lab_tgt_ev, groups_ev,
        n_max=int(FROST_HYPERPARAMS["n_max_class_scib"]), seed=0,
    )

    q_eval = holdout_idx[np.isin(np.asarray(lab_src_ev)[holdout_idx], list(groups_ev))]
    pred_ev = transferred_labels(F_aligned, Fx_ref, ref_idx, lab_tgt_ev, q_eval, k=15)
    xfer_main = balanced_accuracy_on_groups(np.asarray(lab_src_ev)[q_eval], pred_ev, groups_ev)

    scib = compute_scib_v2(F_aligned, Fx_ref, lab_src_ev, lab_tgt_ev, idx_src, idx_tgt, scib_k=scib_k, seed=0)
    spatial = compute_spatial_metrics(F_aligned, Fx_ref, ref_idx, lab_ref_raw, lab_qry_raw, xy_qry, q_idx, r_max_um=r_max_um)
    return {
        "seed": int(seed),
        "batch_v2": scib["batch_v2"],
        "bio_v2": scib["bio_v2"],
        "total_v2": scib["total_v2"],
        "xfer_main": xfer_main,
        **spatial,
        "scib_warnings": scib["_warnings"],
    }
