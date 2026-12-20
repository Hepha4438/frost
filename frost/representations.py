"""Transcriptomic PCA and spatial niche feature representations for FROST.

All computations match the original research pipeline (run04.py, run08.py, run31.py) verbatim.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def lognorm_cp10k(X: sp.csr_matrix) -> sp.csr_matrix:
    """Library-size normalize to 10,000 counts per cell and apply log1p (matches run04.lognorm)."""
    lib = np.asarray(X.sum(1)).ravel().copy()
    lib[lib == 0] = 1
    Y = (sp.diags(1e4 / lib) @ X).tocsr().astype(np.float32)
    Y.data = np.log1p(Y.data)
    return Y


def select_hvg_indices(
    X_lognorm: sp.csr_matrix,
    n_hvg: int = 2000,
) -> np.ndarray:
    """Seurat-style dispersion-normalized HVG selection across 20 mean bins (matches run04.hvg)."""
    mu = np.asarray(X_lognorm.mean(0)).ravel()
    ex2 = np.asarray(X_lognorm.multiply(X_lognorm).mean(0)).ravel()
    var = np.maximum(ex2 - mu ** 2, 0)
    ok = np.where(mu > 0)[0]
    if len(ok) <= n_hvg:
        return ok
    disp = np.log(var[ok] / mu[ok] + 1e-12)
    bins = pd.qcut(mu[ok], 20, labels=False, duplicates="drop")
    s = pd.Series(disp)
    z = s.groupby(bins).transform(lambda v: (v - v.mean()) / (v.std() if v.std() > 0 else 1.0)).fillna(0).to_numpy()
    return np.sort(ok[np.argsort(-z)[:n_hvg]])


def standardize_clipped(
    X: sp.csr_matrix | np.ndarray,
    clip_val: float = 10.0,
) -> np.ndarray:
    """Densify, z-score per gene, and apply one-sided upper clip at `clip_val` (matches run04.pca_expr)."""
    Z = X.toarray() if sp.issparse(X) else np.asarray(X).copy()
    Z -= Z.mean(0)
    sd = Z.std(0)
    sd[sd == 0] = 1
    Z /= sd
    np.clip(Z, None, clip_val, out=Z)
    return Z


def pca_expr(
    X: sp.csr_matrix,
    n_hvg: int = 2000,
    n_pcs: int = 50,
    seed: int = 0,
) -> Tuple[np.ndarray, int]:
    """Log-normalize, select Seurat-style HVGs, upper-clip z-score, and run randomized PCA (matches run04.pca_expr)."""
    Y = lognorm_cp10k(X)
    g = select_hvg_indices(Y, n_hvg)
    Z = standardize_clipped(Y[:, g], clip_val=10.0)
    n_pc = min(n_pcs, Z.shape[1] - 1, Z.shape[0] - 1)
    P = PCA(n_pc, svd_solver="randomized", random_state=seed).fit_transform(Z).astype(np.float32)
    return P, int(len(g))


def shared_gene_cols(
    var_a: pd.DataFrame,
    var_b: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return sorted shared uppercase gene symbols and first-occurrence column indices (matches run08.gene_cols)."""
    sa = var_a["symbol"].str.upper()
    sb = var_b["symbol"].str.upper()
    fa = pd.Series(np.arange(len(sa)), index=sa.values)[~sa.duplicated().values]
    fb = pd.Series(np.arange(len(sb)), index=sb.values)[~sb.duplicated().values]
    genes = sorted(set(fa.index) & set(fb.index))
    return fa.loc[genes].to_numpy(), fb.loc[genes].to_numpy(), genes


def compute_shared_gene_pca(
    X_ref: sp.csr_matrix,
    var_ref: pd.DataFrame,
    X_qry: sp.csr_matrix,
    var_qry: pd.DataFrame,
    n_hvg: int = 2000,
    n_pcs: int = 50,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Compute joint PCA over shared genes stacked as [ref; qry] (matches run08.pca_cell).

    Returns (F_qry, F_ref, n_shared_genes).
    """
    ix, is_, genes = shared_gene_cols(var_ref, var_qry)
    if not genes:
        raise ValueError("No overlapping uppercase gene symbols between query and reference.")
    Xj = sp.vstack([X_ref[:, ix], X_qry[:, is_]]).tocsr()
    P, _ = pca_expr(Xj, n_hvg=n_hvg, n_pcs=n_pcs, seed=seed)
    nx = X_ref.shape[0]
    return P[nx:], P[:nx], len(genes)


def compute_niche_count_sum(
    X_full_raw: sp.csr_matrix,
    xy_full: np.ndarray,
    subset_positions: np.ndarray,
    k_niche: int = 15,
    n_out: Optional[int] = None,
    valid_out_rows: Optional[np.ndarray] = None,
) -> sp.csr_matrix:
    """Sum raw counts of k spatial nearest neighbors (excluding self) (matches run08.build_niche)."""
    q = np.asarray(subset_positions, dtype=np.int64)
    k_eff = min(k_niche, len(xy_full) - 1)
    _, idx = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=4).fit(xy_full).kneighbors(xy_full[q])
    keep = idx != q[:, None]
    keep[keep.sum(1) > k_eff, -1] = False
    nb = idx[keep].reshape(len(q), k_eff)

    if valid_out_rows is None:
        valid = np.arange(len(q), dtype=np.int64)
        total_rows = len(q) if n_out is None else int(n_out)
    else:
        valid = np.asarray(valid_out_rows, dtype=np.int64)
        total_rows = len(q) if n_out is None else int(n_out)

    rows = np.repeat(valid, k_eff)
    W = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, nb.ravel())), shape=(total_rows, X_full_raw.shape[0]))
    return (W @ X_full_raw).tocsr()


def compute_niche_pca(
    niche_qry_counts: sp.csr_matrix,
    niche_ref_counts: sp.csr_matrix,
    n_hvg: int = 2000,
    n_pcs: int = 50,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute JOINT PCA-50 over stacked [niche_ref; niche_qry] counts (matches run08.niche_pca).

    Returns (niche_qry, niche_ref).
    """
    Xj = sp.vstack([niche_ref_counts, niche_qry_counts]).tocsr()
    P, _ = pca_expr(Xj, n_hvg=n_hvg, n_pcs=n_pcs, seed=seed)
    nx = niche_ref_counts.shape[0]
    return P[nx:], P[:nx]


def build_augmented_structure_features(
    F_qry: np.ndarray,
    F_ref: np.ndarray,
    niche_qry: np.ndarray,
    niche_ref: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Construct variance-matched joint expression + niche structural features [F, s * niche] (matches run31.struct_feats)."""
    s = float(np.mean(np.linalg.norm(F_ref, axis=1))) / float(np.mean(np.linalg.norm(niche_ref, axis=1)))
    F_ss = np.hstack([F_qry, s * niche_qry])
    F_tt = np.hstack([F_ref, s * niche_ref])
    return F_ss, F_tt, s
