"""Dataset I/O, embedding discovery, checkerboard spatial split, and label mapping."""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp


DEFAULT_INPUT_ROOTS: Tuple[str, ...] = (
    os.environ.get("FROST_INPUT_ROOT", "").strip() or "/kaggle/input",
    os.environ.get("FROST_WORK_DIR", "").strip() or "/kaggle/working",
)

# Exact run04.LABEL_COL (default column is "annotation" unless overridden here)
LABEL_COLUMN_BY_ASSAY: Dict[str, str] = {
    "scrna": "major_annotation",
}

# Exact run04b.COARSE for SPATCH COAD (16 fine classes -> 6 coarse groups)
COAD_COARSE_MAP: Dict[str, str] = {
    "Epithelial": "Epithelial",
    "Fibroblast": "Stromal",
    "SMC": "Stromal",
    "Endothelial": "Endothelial",
    "Plasma": "Plasma",
    "B": "Lymphoid",
    "CD4T": "Lymphoid",
    "CD8T": "Lymphoid",
    "Tprolif": "Lymphoid",
    "Macrophage": "Myeloid",
    "Monocyte": "Myeloid",
    "Neutrophil": "Myeloid",
    "Mast": "Myeloid",
    "cDC2": "Myeloid",
    "mregDC": "Myeloid",
    "pDC": "Myeloid",
}

# Extra classes added in run04b.COARSE for SPATCH OV and HCC
SPATCH_EXTRA_COARSE_MAP: Dict[str, str] = {
    "NK": "Lymphoid",
    "DC": "Myeloid",
    "Hepatocyte": "Epithelial",
    "Kupffer": "Myeloid",
}

_DLPFC_LABELS: Tuple[str, ...] = ("Layer1", "Layer2", "Layer3", "Layer4", "Layer5", "Layer6", "WM")
_NSCLC_LABELS: Tuple[str, ...] = (
    "tumor", "neutrophil", "fibroblast", "plasmablast", "NK/T cell",
    "endothelial", "myeloid", "epithelial", "B-cell", "mast",
)
_CV_DEFAULT_LABELS: Tuple[str, ...] = ("epithelial", "stromal", "endothelial", "myeloid", "T/NK", "B")


def unit_rows(E: np.ndarray) -> np.ndarray:
    """L2-normalize rows in float64 with floor 1e-12 (matches run04._unit)."""
    arr = np.asarray(E, dtype=np.float64)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True).clip(1e-12)


def get_coarse_map(
    tissue: str,
    recoverable_dict: Optional[Dict[str, Sequence[str]]] = None,
) -> Dict[str, str]:
    """Return the exact label-to-coarse mapping used in run04b.COARSE for `tissue`."""
    t = tissue.lower()
    if t == "dlpfc":
        return {c: c for c in _DLPFC_LABELS}
    if t == "nsclc":
        return {c: c for c in _NSCLC_LABELS}
    if t.startswith(("cvhrt", "cvsea", "cvrcc")):
        if recoverable_dict is None:
            return {}
        labs = sorted(set().union(*[set(v) for k, v in recoverable_dict.items() if not str(k).startswith("_")]))
        return {c: c for c in labs}
    if t.startswith("cv"):
        return {c: c for c in _CV_DEFAULT_LABELS}
    mapping = dict(COAD_COARSE_MAP)
    if t != "coad":
        mapping.update(SPATCH_EXTRA_COARSE_MAP)
    return mapping


def to_coarse_labels(
    labels: np.ndarray,
    tissue: str,
    recoverable_dict: Optional[Dict[str, Sequence[str]]] = None,
) -> np.ndarray:
    """Map fine labels to coarse groups with unmapped labels set to 'Other' (matches run04b.to_coarse)."""
    cmap = get_coarse_map(tissue, recoverable_dict=recoverable_dict)
    return np.array([cmap.get(x, "Other") for x in np.asarray(labels)])


def find_path(
    patterns: Sequence[str],
    roots: Optional[Sequence[str]] = None,
    ignore_substrings: Tuple[str, ...] = ("_smoke", "archive", "backup"),
    prefer_substring: Optional[str] = None,
    accept: Optional[Callable[[str], bool]] = None,
) -> Optional[str]:
    """Locate the first existing path matching any glob pattern across search roots (optionally filtered by `accept`)."""
    search_roots = [r for r in (roots or DEFAULT_INPUT_ROOTS) if r and os.path.exists(r)]
    all_hits: List[str] = []
    for root in search_roots:
        for pat in patterns:
            hits = sorted(glob.glob(os.path.join(root, "**", pat.lstrip("/")), recursive=True))
            hits = [h for h in hits if not any(bad in h for bad in ignore_substrings)]
            if accept is not None:
                hits = [h for h in hits if accept(h)]
            all_hits.extend(hits)
    if not all_hits:
        return None
    if prefer_substring:
        for h in all_hits:
            if prefer_substring in h:
                return h
    return all_hits[0]


def decode_h5_strings(arr: np.ndarray) -> np.ndarray:
    """Decode HDF5 byte/object arrays cleanly into unicode numpy arrays."""
    return np.array([x.decode("utf-8", errors="replace") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr])


def read_h5_column(obs_or_var: h5py.Group, col: str) -> np.ndarray:
    """Read an AnnData obs/var column (flat, categorical, or nullable; matches run04._h5_col)."""
    item = obs_or_var[col]
    if hasattr(item, "keys"):
        if "codes" in item:
            cats = item["categories"][()]
            cats = decode_h5_strings(cats) if cats.dtype.kind in "OSU" else cats
            codes = item["codes"][()]
            return np.array([cats[c] if c >= 0 else None for c in codes], dtype=object)
        if "values" in item:
            vals = item["values"][()]
            vals = decode_h5_strings(vals) if vals.dtype.kind in "OS" else vals
            if "mask" in item:
                vals = vals.astype(object)
                vals[item["mask"][()]] = None
            return vals
        raise ValueError(f"Unsupported HDF5 column encoding for {col!r}")
    vals = item[()]
    return decode_h5_strings(vals) if vals.dtype.kind in "OS" else vals


def _read_h5_x(Xg: Any) -> sp.csr_matrix:
    """Read AnnData X dataset or sparse CSR/CSC group into CSR matrix (matches run04._read_X)."""
    if isinstance(Xg, h5py.Dataset):
        return sp.csr_matrix(Xg[()])
    enc = Xg.attrs.get("encoding-type", "csr_matrix")
    if isinstance(enc, (bytes, np.bytes_)):
        enc = enc.decode("utf-8", errors="replace")
    shape = tuple(int(v) for v in Xg.attrs["shape"])
    ctor = sp.csc_matrix if "csc" in str(enc) else sp.csr_matrix
    return ctor((Xg["data"][()], Xg["indices"][()], Xg["indptr"][()]), shape=shape).tocsr()


def read_h5ad_fast(
    path: str,
    obs_cols: Sequence[str] = (),
    load_x: bool = True,
) -> Tuple[Optional[sp.csr_matrix], pd.DataFrame, pd.DataFrame, Optional[np.ndarray]]:
    """Read raw/lite H5AD directly via h5py into (CSR, obs, var, xy), matching run04.read_h5."""
    with h5py.File(path, "r") as f:
        def _idx(grp: h5py.Group) -> np.ndarray:
            key = grp.attrs.get("_index", "_index")
            if isinstance(key, (bytes, np.bytes_)):
                key = key.decode("utf-8", errors="replace")
            return decode_h5_strings(grp[key][()])

        obs = pd.DataFrame(index=_idx(f["obs"]))
        for col in obs_cols:
            if col in f["obs"]:
                obs[col] = read_h5_column(f["obs"], col)

        var = pd.DataFrame(index=_idx(f["var"]))
        var["symbol"] = var.index.astype(str)
        for gc_col in ("gene_ids", "gene_id", "ensembl"):
            if gc_col in f["var"]:
                var["ensembl"] = read_h5_column(f["var"], gc_col)
                break

        xy: Optional[np.ndarray] = None
        if "obsm" in f and "spatial" in f["obsm"]:
            try:
                xy = np.asarray(f["obsm"]["spatial"][()])[:, :2].astype(float)
            except Exception:
                xy = None

        X: Optional[sp.csr_matrix] = _read_h5_x(f["X"]) if (load_x and "X" in f) else None
    return X, obs, var, xy


_SPATCH_TISSUE_DIRS = ("coad", "ov", "hcc")


def _emb_of_tissue(path: str, tissue: str) -> bool:
    """False if `path` lies under `<other spatch tissue>/emb_*/` (several tissues can be mounted at once; assay names collide)."""
    parts = path.split(os.sep)
    for i, part in enumerate(parts[1:], start=1):
        if part.startswith("emb_") and parts[i - 1] in _SPATCH_TISSUE_DIRS and parts[i - 1] != tissue:
            return False
        if part.startswith("emb_"):
            # `<P>/emb_*/`: if P holds lite dirs of other tissues but none of this tissue, the embedding belongs to another tissue
            # (e.g. cvlung/emb_scgpt/visiumhd_obs.csv must not be used for cvcrc1/visiumhd; assay names collide across tissues)
            base = os.sep.join(parts[:i])
            lites = [d for d in glob.glob(os.path.join(base, "scen1_*_lite")) + glob.glob(os.path.join(base, "spatch_*_lite"))]
            if lites and not any(os.path.basename(d) in (f"scen1_{tissue}_lite", f"spatch_{tissue}_lite") for d in lites):
                return False
    return True


def find_embedding_obs_ids(
    tissue: str,
    assay: str,
    rep: str = "scgpt",
    roots: Optional[Sequence[str]] = None,
) -> Optional[pd.Index]:
    """Return ordered cell IDs from `<rep>/<assay>_obs.csv` if present (matches run04.emb_ids)."""
    patterns = [
        f"{tissue}/emb_{rep}/{assay}_obs.csv",
        f"emb_{rep}/{tissue}_{assay}_obs.csv",
        f"emb_{rep}/{assay}_obs.csv",
    ]
    path = find_path(patterns, roots=roots, prefer_substring=tissue, accept=lambda p: _emb_of_tissue(p, tissue))
    if path is None:
        return None
    return pd.read_csv(path, index_col=0, dtype=str).index.astype(str)


def load_lite_assay(
    tissue: str,
    assay: str,
    roots: Optional[Sequence[str]] = None,
    emb_order_ids: Optional[pd.Index] = None,
    reorder_to_emb: bool = False,
) -> Tuple[sp.csr_matrix, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load preprocessed subsampled assay `<assay>_sub.h5ad`, matching run04.load_assay.

    Filters `high_quality == 1` when present, aligns cell order to `emb_order_ids` if supplied,
    and computes `total_counts` / `n_genes` directly from the float32 CSR count matrix.
    """
    prefixes = [f"scen1_{tissue}_lite", f"spatch_{tissue}_lite"]
    patterns = [f"{pfx}/{assay}_sub.h5ad" for pfx in prefixes]
    path = find_path(patterns, roots=roots)
    if path is None:
        raise FileNotFoundError(f"Could not find lite assay {assay}_sub.h5ad for tissue={tissue}")

    lab_col = LABEL_COLUMN_BY_ASSAY.get(assay, "annotation")
    X, obs, var, xy = read_h5ad_fast(path, obs_cols=(lab_col, "high_quality", "x", "y", "label", "cell_type", "layer"))
    assert X is not None
    if "high_quality" in obs:
        keep = obs["high_quality"].astype(int).to_numpy() == 1
        X = X[keep]
        obs = obs.loc[keep]
        xy = xy[keep] if xy is not None else None

    obs.index = obs.index.astype(str)
    ids = emb_order_ids
    if ids is None and reorder_to_emb:
        ids = find_embedding_obs_ids(tissue, assay, rep="scgpt", roots=roots)
    if ids is not None:
        pos = pd.Index(obs.index).get_indexer(ids)
        if (pos < 0).any():
            raise ValueError(f"[{assay}] {int((pos < 0).sum())} embedding cells missing from lite h5ad")
        X = X[pos]
        obs = obs.iloc[pos]
        xy = xy[pos] if xy is not None else None

    X = sp.csr_matrix(X, dtype=np.float32)
    out_obs = pd.DataFrame(index=obs.index)
    chosen_lab = lab_col
    if chosen_lab not in obs.columns:
        for cand in ("label", "annotation", "cell_type", "layer"):
            if cand in obs.columns:
                chosen_lab = cand
                break
    out_obs["label"] = obs[chosen_lab].astype(str).to_numpy()
    out_obs["total_counts"] = np.asarray(X.sum(1)).ravel()
    out_obs["n_genes"] = np.asarray((X > 0).sum(1)).ravel()
    if "x" in obs.columns and "y" in obs.columns:
        out_obs["x"] = pd.to_numeric(obs["x"]).to_numpy()
        out_obs["y"] = pd.to_numeric(obs["y"]).to_numpy()
        xy_out = out_obs[["x", "y"]].to_numpy(dtype=np.float64)
    elif xy is not None:
        out_obs["x"] = xy[:, 0]
        out_obs["y"] = xy[:, 1]
        xy_out = xy.astype(np.float64)
    else:
        raise ValueError(f"[{assay}] Missing spatial coordinates (x/y and obsm/spatial).")
    return X, out_obs, var, xy_out


def load_full_obs_origin(
    tissue: str,
    assay: str,
    roots: Optional[Sequence[str]] = None,
) -> Optional[Tuple[float, float]]:
    """Return global (min_x, min_y) origin from <assay>_obs_full.parquet if present."""
    patterns = [
        f"scen1_{tissue}_lite/{assay}_obs_full.parquet",
        f"spatch_{tissue}_lite/{assay}_obs_full.parquet",
    ]
    path = find_path(patterns, roots=roots)
    if path is None:
        return None
    df = pd.read_parquet(path, columns=["x", "y"])
    return float(df["x"].min()), float(df["y"].min())


def make_checkerboard_split(
    xy: np.ndarray,
    tile_um: float = 500.0,
    origin: Optional[Tuple[float, float]] = None,
) -> Dict[str, np.ndarray]:
    """Deterministic 500 um spatial checkerboard partition into training T and holdout H."""
    ox, oy = origin if origin is not None else (float(xy[:, 0].min()), float(xy[:, 1].min()))
    ix = np.floor((xy[:, 0] - ox) / tile_um).astype(int)
    iy = np.floor((xy[:, 1] - oy) / tile_um).astype(int)
    is_T = ((ix + iy) % 2) == 0
    return {
        "T": np.where(is_T)[0],
        "H": np.where(~is_T)[0],
        "split": np.where(is_T, "T", "H"),
        "tile_ix": ix,
        "tile_iy": iy,
    }


def load_full_assay(
    tissue: str,
    assay: str,
    roots: Optional[Sequence[str]] = None,
) -> Optional[Tuple[sp.csr_matrix, pd.DataFrame, pd.DataFrame, np.ndarray]]:
    """Load full-tissue H5AD (`<assay>_tx/transcriptome/adata.h5ad`) for exact niche computation."""
    prefixes = [f"scen1_{tissue}", f"spatch_{tissue}"]
    patterns = [f"{pfx}/{assay}_tx/transcriptome/adata.h5ad" for pfx in prefixes]
    path = find_path(patterns, roots=roots)
    if path is None:
        return None
    X, obs, var, xy = read_h5ad_fast(path, obs_cols=("high_quality", "x", "y"))
    assert X is not None
    if "high_quality" in obs.columns:
        hq = obs["high_quality"].astype(int).to_numpy() == 1
        X = X[hq]
        obs = obs.iloc[hq].copy()
        if xy is not None:
            xy = xy[hq]
    if xy is None:
        xy = obs[["x", "y"]].to_numpy(dtype=np.float64)
    return X.tocsr(), obs, var, xy.astype(np.float64)


def load_precomputed_embedding(
    tissue: str,
    assay: str,
    rep: str,
    obs_index: pd.Index,
    roots: Optional[Sequence[str]] = None,
) -> Optional[np.ndarray]:
    """Load precomputed embedding aligned to obs_index (supports *_final.npy + *_obs.csv and *_ids.npy)."""
    patterns = [
        f"{tissue}/emb_{rep}/{assay}_final.npy",
        f"emb_{rep}/{tissue}_{assay}_final.npy",
        f"emb_{rep}/{tissue}_{assay}.npy",
        f"{tissue}/{assay}_{rep}.npy",
        f"emb_{rep}/{assay}_final.npy",
    ]
    path = find_path(patterns, roots=roots, prefer_substring=tissue, accept=lambda p: _emb_of_tissue(p, tissue))
    if path is None:
        return None
    arr = np.load(path).astype(np.float32)

    obs_csv = path.replace("_final.npy", "_obs.csv")
    idx_npy = path[:-4] + "_ids.npy"
    if os.path.exists(obs_csv):
        obs_df = pd.read_csv(obs_csv, index_col=0, dtype=str)
        pos = pd.Index(obs_df.index.astype(str)).get_indexer(obs_index.astype(str))
        if (pos < 0).any():
            raise ValueError(f"Embedding {path} missing {int((pos < 0).sum())} cell IDs vs {obs_csv}")
        arr = arr[pos]
    elif os.path.exists(idx_npy):
        saved_ids = decode_h5_strings(np.load(idx_npy, allow_pickle=True))
        pos = pd.Index(saved_ids).get_indexer(obs_index.astype(str))
        if (pos < 0).any():
            raise ValueError(f"Embedding {path} missing {int((pos < 0).sum())} cell IDs")
        arr = arr[pos]
    elif len(arr) != len(obs_index):
        raise ValueError(f"Embedding length mismatch for {path}: {len(arr)} != {len(obs_index)}")
    return arr


def load_all_recoverable_classes(
    tissue: str,
    roots: Optional[Sequence[str]] = None,
    generate_if_missing: bool = False,
) -> Optional[Dict[str, List[str]]]:
    """Load full `recoverable_classes.json` dict (excluding `_`-prefixed note keys)."""
    patterns = [
        f"scen1_{tissue}_lite/recoverable_classes.json",
        f"spatch_{tissue}_lite/recoverable_classes.json",
        f"{tissue}/scen1_{tissue}_lite/recoverable_classes.json",
        f"{tissue}/recoverable_classes.json",
        f"*{tissue}*recoverable_classes.json",
    ]
    path = find_path(patterns, roots=roots, prefer_substring=tissue)
    if path is None and generate_if_missing and tissue in ("coad", "ov", "hcc"):
        # SPATCH lite prepared without the file: regenerate with the run04b section C logic (cached in /tmp)
        path = os.path.join("/tmp", f"frost_recoverable_{tissue}", "recoverable_classes.json")
        if not os.path.exists(path):
            from .recoverable import write_recoverable_json
            path = write_recoverable_json(tissue, os.path.dirname(path), roots=roots)
    if path is None:
        return None
    with open(path, "r") as f:
        raw = json.load(f)
    return {k: list(v) for k, v in raw.items() if not str(k).startswith("_")}


def load_recoverable_classes(
    tissue: str,
    pair_key: str,
    target_assay: Optional[str] = None,
    roots: Optional[Sequence[str]] = None,
    generate_if_missing: bool = False,
) -> Optional[List[str]]:
    """Load shared recoverable class list from `recoverable_classes.json`."""
    data = load_all_recoverable_classes(tissue, roots=roots, generate_if_missing=generate_if_missing)
    if data is None:
        return None
    if pair_key in data:
        return list(data[pair_key])
    q_assay = pair_key.split(":", 1)[-1].split("/")[0]
    if q_assay in data:
        if target_assay and target_assay in data:
            return sorted(set(data[q_assay]) & set(data[target_assay]))
        for tgt in ("dlpfc_ref", "nsclc_ref", "xenium5k", "xenium", "ref"):
            if tgt in data and tgt != q_assay:
                return sorted(set(data[q_assay]) & set(data[tgt]))
        others = [k for k in data if k != q_assay]
        if len(others) == 1:
            return sorted(set(data[q_assay]) & set(data[others[0]]))
    return None
