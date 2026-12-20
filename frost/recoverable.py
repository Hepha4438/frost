"""Recoverable-class sets for SPATCH tissues (COAD/OV/HCC), regenerated from lite data.

Faithful port of research/scripts/run04b.py section C (kernels 04b / 26c / 27c): per spatial assay,
PCA(expression) -> checkerboard T/H -> kNN(15, cosine) vote recall on T -> classes with recall >= TAU and n_T >= 50.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .io import load_full_obs_origin, load_lite_assay, make_checkerboard_split, unit_rows
from .representations import pca_expr

SPATCH_ASSAYS = ("xenium5k", "cosmx6k", "visiumhd_ffpe", "stereoseq", "visiumhd_ff")
K_NN, N_MAX, TAU, MIN_N_T, TILE_UM, SEED = 15, 20000, 0.5, 50, 500.0, 0


def _pick(idx: np.ndarray, n_max: int, seed: int = 0) -> np.ndarray:
    return idx if len(idx) <= n_max else np.sort(idx[np.random.RandomState(seed).choice(len(idx), n_max, replace=False)])


def _vote_recall(nn: np.ndarray, lab: np.ndarray):
    classes, codes = np.unique(np.asarray(lab).astype(str), return_inverse=True)
    cnt = np.zeros((len(lab), len(classes)))
    np.add.at(cnt, (np.repeat(np.arange(len(lab)), nn.shape[1]), codes[nn].ravel()), 1)
    pred = cnt.argmax(1)
    n = np.bincount(codes, minlength=len(classes))
    rec = np.array([(pred[codes == i] == i).mean() if n[i] else np.nan for i in range(len(classes))])
    return pd.Series(rec, index=classes), pd.Series(n, index=classes)


def compute_recoverable_classes(tissue: str, roots: Optional[Sequence[str]] = None,
                                assays: Sequence[str] = SPATCH_ASSAYS) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for a in assays:
        try:
            X, obs, _, xy = load_lite_assay(tissue, a, roots=roots, reorder_to_emb=True)
        except FileNotFoundError:
            continue
        lab = obs["label"].to_numpy().astype(str)
        org = load_full_obs_origin(tissue, a, roots=roots)
        split = make_checkerboard_split(xy, tile_um=TILE_UM, origin=org)["split"]
        P, _ = pca_expr(X, seed=SEED)
        T = _pick(np.where(split == "T")[0], N_MAX)
        A = unit_rows(P[T]).astype(np.float64)
        nn = NearestNeighbors(n_neighbors=K_NN + 1, n_jobs=int(os.environ.get("NN_JOBS", 4))).fit(A).kneighbors(A, return_distance=False)[:, 1:]
        recT, nT = _vote_recall(nn, lab[T])
        out[a] = sorted(c for c in recT.index if recT[c] >= TAU and nT[c] >= MIN_N_T)
    return out


def write_recoverable_json(tissue: str, out_dir: str, roots: Optional[Sequence[str]] = None) -> str:
    rec = compute_recoverable_classes(tissue, roots=roots)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "recoverable_classes.json")
    json.dump(rec | {"_tau": TAU}, open(p, "w"), indent=2, ensure_ascii=False)
    return p
