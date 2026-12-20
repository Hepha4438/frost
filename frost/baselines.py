"""Linear/nearest-neighbor alignment baselines and auxiliary label-target sampling.

All computations match the original research pipeline (run05.py, run05c.py, run07.py,
run16.py, run21.py, run23c.py, run38.py) verbatim.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from frost.io import unit_rows
from frost.representations import lognorm_cp10k, shared_gene_cols


def _matrix_power_sym(C: np.ndarray, power: float, eig_floor: float = 1e-12) -> np.ndarray:
    """Symmetric matrix power matching run23c._mat_pow."""
    vals, vecs = np.linalg.eigh(C)
    vals = np.clip(vals, eig_floor, None)
    return (vecs * vals ** power) @ vecs.T


def align_raw(Fs: np.ndarray, Fx: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Identity baseline (unaligned query features)."""
    return np.asarray(Fs, dtype=np.float32)


def align_center(Fs: np.ndarray, Fx: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Mean centering: shift query training mean to match reference mean (matches run05.base_center)."""
    return Fs - Fs[train_idx].mean(0) + Fx.mean(0)


def align_coral(
    Fs: np.ndarray,
    Fx: np.ndarray,
    train_idx: np.ndarray,
    ridge: float = 0.01,
    eig_floor: float = 1e-12,
) -> np.ndarray:
    """Correlation Alignment (CORAL) with relative trace-scaled ridge (matches run23c.coral)."""
    Fs64 = Fs.astype(np.float64)
    Fx64 = Fx.astype(np.float64)
    mu_s = Fs64[train_idx].mean(0)
    mu_x = Fx64.mean(0)
    Cs = np.cov(Fs64[train_idx], rowvar=False)
    Cx = np.cov(Fx64, rowvar=False)
    d = Cs.shape[0]
    Cs += ridge * np.trace(Cs) / d * np.eye(d)
    Cx += ridge * np.trace(Cx) / d * np.eye(d)
    A = _matrix_power_sym(Cs, -0.5, eig_floor) @ _matrix_power_sym(Cx, 0.5, eig_floor)
    return ((Fs64 - mu_s) @ A + mu_x).astype(np.float32)


def align_mnn_ref(
    Fs: np.ndarray,
    Fx: np.ndarray,
    train_idx: np.ndarray,
    k: int = 20,
) -> Tuple[np.ndarray, int]:
    """Reference-anchored Mutual Nearest Neighbors (MNN-ref) Gaussian-weighted correction (matches run16.mnn_ref_correction)."""
    mu = Fx.mean(0)
    Fs_n = unit_rows(Fs - mu)
    Fx_n = unit_rows(Fx - mu)
    FsT_n = Fs_n[train_idx]

    kx = min(k, len(Fx_n))
    ks = min(k, len(FsT_n))
    s2x = NearestNeighbors(n_neighbors=kx, n_jobs=4).fit(Fx_n).kneighbors(FsT_n, return_distance=False)
    x2s = NearestNeighbors(n_neighbors=ks, n_jobs=4).fit(FsT_n).kneighbors(Fx_n, return_distance=False)
    x2s_set = [set(row) for row in x2s]

    corr_by_local: dict[int, list[np.ndarray]] = {}
    for i in range(len(train_idx)):
        for j in s2x[i]:
            if i in x2s_set[j]:
                corr_by_local.setdefault(i, []).append(Fx[j] - Fs[train_idx[i]])

    n_paired = len(corr_by_local)
    if not corr_by_local:
        return Fs.copy().astype(np.float32), 0

    paired_local = np.array(sorted(corr_by_local))
    paired_corr = np.stack([np.mean(corr_by_local[i], axis=0) for i in paired_local])
    paired_global = train_idx[paired_local]
    kk = min(k + 1, len(paired_global))
    d_p, _ = NearestNeighbors(n_neighbors=kk, n_jobs=4).fit(Fs_n[paired_global]).kneighbors(Fs_n[paired_global])
    sigma = float(np.median(d_p[:, -1])) + 1e-8

    P = Fs_n[paired_global].astype(np.float32)
    C_ = paired_corr.astype(np.float32)
    out = Fs.astype(np.float32).copy()
    for a in range(0, len(Fs_n), 4096):
        d2 = pairwise_distances(Fs_n[a:a + 4096].astype(np.float32), P, squared=True)
        w = np.exp(-d2 / (2 * sigma ** 2))
        w /= w.sum(1, keepdims=True) + 1e-12
        out[a:a + 4096] += w @ C_
    return out, n_paired


def vote_fraction(nb: np.ndarray, lab: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Neighbor vote proportions over `classes` (matches run07.vote_frac)."""
    ci = pd.Index(classes).get_indexer(lab)
    assert (ci >= 0).all(), "Reference labels missing from classes."
    n, k = nb.shape
    P = np.zeros((n, len(classes)), np.float32)
    np.add.at(P, (np.repeat(np.arange(n), k), ci[nb].ravel()), 1)
    return P / k


def compute_auxiliary_celltype_probs(
    Fs: np.ndarray,
    Fx: np.ndarray,
    train_idx: np.ndarray,
    lab_ref: np.ndarray,
    classes: np.ndarray,
    k: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute auxiliary soft cell-type probabilities via mean-centered cosine kNN vote (matches run21.aux_center)."""
    center_map = align_center(Fs, Fx, train_idx)
    mu = Fx.mean(0)
    nb = (
        NearestNeighbors(n_neighbors=k, n_jobs=4)
        .fit(unit_rows(Fx - mu))
        .kneighbors(unit_rows(center_map - mu), return_distance=False)
    )
    P = vote_fraction(nb, lab_ref, classes)
    hard = np.asarray(classes)[P.argmax(1)]
    return P, hard


def sample_stratified_target_with_floor(
    lab_src_train_aux: np.ndarray,
    lab_ref: np.ndarray,
    floor: int = 200,
    n_tgt: int = 20000,
    seed: int = 1,
) -> np.ndarray:
    """Stratified target subsampling with per-class minimum floor (matches run21.strat_target_floor)."""
    rng = np.random.RandomState(seed)
    comp = pd.Series(lab_src_train_aux).value_counts(normalize=True)
    alloc: dict[str, int] = {}
    for c in np.unique(lab_ref):
        f = float(comp.get(c, 0.0))
        pool = np.where(lab_ref == c)[0]
        if len(pool) == 0:
            continue
        alloc[c] = min(len(pool), max(min(floor, len(pool)), int(round(f * n_tgt))))
    total = sum(alloc.values())
    if total > n_tgt:
        scale = n_tgt / total
        for c in alloc:
            pool_n = int((lab_ref == c).sum())
            alloc[c] = max(min(floor, pool_n), int(round(alloc[c] * scale)))
    tgt = [rng.choice(np.where(lab_ref == c)[0], n_c, replace=False) for c, n_c in alloc.items() if n_c > 0]
    return np.sort(np.concatenate(tgt))


def compute_mix_ref_indices(
    lab_src_coarse: np.ndarray,
    holdout_idx: np.ndarray,
    lab_ref_coarse: np.ndarray,
    n_mix: int = 6000,
    n_ref: int = 20000,
    seed: int = 0,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Draw mixing subsets and reference index using the exact RandomState(0) sequence of run05c.mix_ref."""
    rng = np.random.RandomState(seed)
    cs = pd.Series(lab_src_coarse[holdout_idx]).value_counts()
    cx = pd.Series(lab_ref_coarse).value_counts()
    shared_c = [c for c in cs.index if c in cx.index and cs[c] >= 50 and cx[c] >= 50]
    per = max(1, n_mix // max(len(shared_c), 1))
    mix_s, mix_x = [], []
    for c in shared_c:
        k = min(per, cs[c], cx[c])
        mix_s.append(rng.choice(holdout_idx[lab_src_coarse[holdout_idx] == c], k, replace=False))
        mix_x.append(rng.choice(np.where(lab_ref_coarse == c)[0], k, replace=False))
    mix_s_arr = np.concatenate(mix_s)
    mix_x_arr = np.concatenate(mix_x)
    ref = np.sort(rng.choice(len(lab_ref_coarse), min(n_ref, len(lab_ref_coarse)), replace=False))
    return shared_c, mix_s_arr, mix_x_arr, ref


def compute_lr_auxiliary_celltype_probs(
    X_qry: sp.csr_matrix,
    var_qry: pd.DataFrame,
    X_ref: sp.csr_matrix,
    var_ref: pd.DataFrame,
    lab_ref: np.ndarray,
    classes: np.ndarray,
    c_reg: float = 0.5,
    max_iter: int = 500,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Compute USHER (run38.maux_lr / run05c.fit_label_model) auxiliary probs via shared-gene LogisticRegression."""
    iq, ir, common = shared_gene_cols(var_qry, var_ref)
    if not common:
        raise ValueError("No overlapping uppercase gene symbols between query and reference.")

    Ys = lognorm_cp10k(X_qry[:, iq])
    Yx = lognorm_cp10k(X_ref[:, ir])

    scaler = StandardScaler(with_mean=False).fit(Yx)
    clf = LogisticRegression(max_iter=max_iter, C=c_reg, n_jobs=4).fit(
        scaler.transform(Yx), np.asarray(lab_ref, dtype=str)
    )
    pr = clf.predict_proba(scaler.transform(Ys))

    cls_list = list(classes)
    P = np.zeros((Ys.shape[0], len(cls_list)), dtype=np.float32)
    for j, c in enumerate(clf.classes_):
        if c in cls_list:
            P[:, cls_list.index(c)] = pr[:, j]
    hard = np.asarray(cls_list, dtype=object)[P.argmax(axis=1)]
    return P, hard, len(common)
