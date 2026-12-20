"""
Celltype-based sampling utilities for optimal transport alignment.

This module handles celltype probability loading and geosketch-based batching
strategies for the alignment process.
"""

import logging
import os
import numpy as np
import anndata as ad
from typing import List, Tuple, Optional, Dict, Any
from gs_utils import geosketch_subsample, geosketch_target_batches, geosketch_stratified_pairing

import pandas as pd

def _load_celltype_probs(
    adata: ad.AnnData,
    celltype_probs_layer: str,
    cell_type_col: str,
    subset_indices: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Load cell type probabilities from AnnData object.

    Tries to load from adata.obsm[celltype_probs_layer] first.
    If not present, creates one-hot encoding from adata.obs[cell_type_col].

    Parameters
    ----------
    adata : ad.AnnData
        AnnData object containing cell type information
    celltype_probs_layer : str
        Key in .obsm to look for cell type probabilities
    cell_type_col : str
        Column in .obs to use for one-hot encoding if celltype_probs_layer not found
    subset_indices : np.ndarray, optional
        Indices to subset the cell type data (after loading)

    Returns
    -------
    celltype_probs : np.ndarray
        Cell type probabilities matrix (n_cells, n_celltypes)
    """
    if celltype_probs_layer in adata.obsm:
        # Load from obsm (DataFrame or array)
        celltype_data = adata.obsm[celltype_probs_layer]
        if isinstance(celltype_data, pd.DataFrame):
            celltype_probs = celltype_data.values
        else:
            celltype_probs = np.array(celltype_data)
        logging.info(f"Loaded cell type probabilities from .obsm['{celltype_probs_layer}']: shape {celltype_probs.shape}")
    else:
        # One-hot encode from categorical column
        logging.info(f"Cell type probabilities not found in .obsm['{celltype_probs_layer}'], one-hot encoding from .obs['{cell_type_col}']")
        if cell_type_col not in adata.obs:
            raise ValueError(f"Cell type column '{cell_type_col}' not found in .obs and '{celltype_probs_layer}' not found in .obsm")

        # Get cell types and create one-hot encoding
        cell_types = adata.obs[cell_type_col].values
        unique_types = np.unique(cell_types)
        n_types = len(unique_types)
        type_to_idx = {ct: i for i, ct in enumerate(unique_types)}

        celltype_probs = np.zeros((len(cell_types), n_types), dtype=np.float32)
        for i, ct in enumerate(cell_types):
            celltype_probs[i, type_to_idx[ct]] = 1.0

        logging.info(f"One-hot encoded cell types: {len(unique_types)} types, shape {celltype_probs.shape}")

    # Subset if requested
    if subset_indices is not None:
        celltype_probs = celltype_probs[subset_indices]
        logging.info(f"Subsetted cell type probabilities: shape {celltype_probs.shape}")

    return celltype_probs



XY_SOURCE = None   # toa do khong gian cua te bao NGUON, cung thu tu va cung so luong voi adata_a


def _ban_va_khong_gian(xy, P, seed):
    """Chia te bao nguon thanh P ban va khong gian lien ke (KMeans tren toa do)."""
    from sklearn.cluster import KMeans
    nhan = KMeans(n_clusters=P, n_init=5, random_state=int(seed) % (2**31 - 1)).fit_predict(
        np.asarray(xy, np.float64))
    return [np.where(nhan == i)[0] for i in range(P)]


def _ghep_theo_ban_va(adata_a, adata_b, sketch_size, obsm_key, pca_components, seed, fix):
    """Ghep hai tang: chia NGUON theo ban va khong gian truoc, roi ghep phan tang TRONG tung ban va.

    Vi sao hai tang chu khong thay the: `geosketch_stratified_pairing` ghep theo khong gian
    EMBEDDING va do chinh la co che lam USHER chay duoc. Thay no bang ban va khong gian la vut co
    che do di. Hai tang giu nguyen co che, chi lam moi nhom nam TRONG mot vi moi truong.

    Vi sao dang ky lat KHONG can: viec chia chi o PHIA NGUON. `sampling_strategy='spatial'` co san
    thi dung CHUNG bien cua so cho hai ben ("For affine-aligned data") nen doi dang ky affine cheo
    lat -- do duoc 0/4. Day khong doi gi ca.

    RANG BUOC CUNG: `sketch_size` la so te bao MOI NHOM, va nhom nho hon no bi LOAI cho ca hai
    phia. Nen ban va co it hon `sketch_size` te bao sinh ra 0 nhom. Voi |T| ~ 11042 va SKETCH=2000
    thi P <= 5. P qua lon -> lo RONG -> chay xong ra rac. Ham nay chan truoc va bao to.

    P=1 goi DUNG ham goc mot lan -> tai lap dung FROST hien tai (tu kiem re nhat cua ca y nay).
    """
    P = int(os.environ.get("USHER_PATCH_N", 1))
    if P <= 1 or XY_SOURCE is None:
        return geosketch_stratified_pairing(adata_a, adata_b, sketch_size=sketch_size,
                                            obsm_key=obsm_key, pca_components=pca_components,
                                            seed=seed, fix=fix), "P=1 (goc)"
    n_a = adata_a.n_obs
    if len(XY_SOURCE) != n_a:
        logging.warning("ban va: XY_SOURCE %d != adata_a %d -> ve duong goc", len(XY_SOURCE), n_a)
        return geosketch_stratified_pairing(adata_a, adata_b, sketch_size=sketch_size,
                                            obsm_key=obsm_key, pca_components=pca_components,
                                            seed=seed, fix=fix), "lech kich thuoc -> P=1"
    _v = os.environ.get("USHER_PATCH_SKETCH", "").strip()      # "" la mac dinh -> dung sketch_size
    sk_bv = int(_v) if _v else int(sketch_size)
    if n_a // P < sk_bv:
        logging.warning("ban va: |nguon|/P = %d < sketch %d -> MOI ban va se cho 0 nhom. "
                        "Giam USHER_PATCH_N hoac dat USHER_PATCH_SKETCH nho hon.", n_a // P, sk_bv)
    sg, tg, dem = [], [], []
    for pid, pidx in enumerate(_ban_va_khong_gian(XY_SOURCE, P, seed)):
        if len(pidx) < sk_bv:
            logging.warning("ban va %d: %d te bao < sketch %d -> bo ban va nay", pid, len(pidx), sk_bv)
            dem.append(0); continue
        s_p, t_p = geosketch_stratified_pairing(
            adata_a[pidx].copy(), adata_b, sketch_size=sk_bv, obsm_key=obsm_key,
            pca_components=pca_components, seed=int(seed) + pid, fix=fix)
        for g in s_p:
            sg.append(np.asarray(pidx)[np.asarray(g)])   # anh xa VE chi so toan cuc
        tg.extend(t_p)
        dem.append(len(s_p))
    if not sg:
        logging.warning("ban va: 0 nhom o MOI ban va -> ve duong goc de khong chay ra rac")
        return geosketch_stratified_pairing(adata_a, adata_b, sketch_size=sketch_size,
                                            obsm_key=obsm_key, pca_components=pca_components,
                                            seed=seed, fix=fix), "0 nhom -> P=1"
    return (sg, tg), f"P={P} sketch={sk_bv} nhom/ban va={dem} tong={len(sg)}"


def prepare_celltype_batches(
    adata_a: ad.AnnData,
    adata_b: ad.AnnData,
    sketch_size: int = 1000,
    use_stratified_pairing: bool = False,
    stratified_pairing_fix: bool = True,
    celltype_probs_layer: str = 'X_celltype_probs',
    cell_type_col: Optional[str] = None,
    sketch_obsm_key: str = 'X_umap',
    sketch_pca_components: int = 50,
    e_step_method: str = 'ot',
    seed: int = 2025,
    **kwargs
) -> Tuple[List[Tuple[Optional[np.ndarray], np.ndarray]], Dict[str, Any], Optional[np.ndarray]]:
    """
    Prepare batches for celltype-based sampling strategy.

    Parameters
    ----------
    adata_a : ad.AnnData
        Source dataset
    adata_b : ad.AnnData
        Target dataset
    sketch_size : int
        Group/batch size for sampling
    use_stratified_pairing : bool
        Whether to use stratified pairing (paired source-target groups)
    stratified_pairing_fix : bool
        Whether to use fixed groups across iterations
    celltype_probs_layer : str
        Key in .obsm for cell type probabilities
    cell_type_col : str, optional
        Column name containing cell type information
    sketch_obsm_key : str
        Key in .obsm for embeddings to use for geosketch
    sketch_pca_components : int
        Number of PCA components if sketch_obsm_key not found
    e_step_method : str
        E-step method ('ot', 'gw', or 'fgw') - determines if celltype probs are loaded
    seed : int
        Random seed for reproducibility
    **kwargs
        Additional parameters (ignored)

    Returns
    -------
    batches : List[Tuple[Optional[np.ndarray], np.ndarray]]
        List of (source_indices, target_indices) pairs
    auxiliary_data : Dict[str, Any]
        Dictionary containing:
        - celltype_probs_a: Source celltype probabilities (if applicable)
        - celltype_probs_b: Target celltype probabilities (if applicable)
        - source_groups: Source group indices (if stratified pairing)
        - target_groups: Target group indices (if stratified pairing)
        - n_source: Number of source cells after sampling
        - n_target: Number of target cells
    sketch_to_original : np.ndarray or None
        Mapping from sketched to original indices for source (if subsampled)
    """
    n_a_orig = len(adata_a)
    n_b_orig = len(adata_b)

    # Load celltype probabilities if needed for OT or FGW methods
    celltype_probs_a = None
    celltype_probs_b = None
    if e_step_method in ['ot', 'fgw']:
        logging.info(f"Loading cell type probabilities for {e_step_method} method...")
        celltype_probs_a = _load_celltype_probs(adata_a, celltype_probs_layer, cell_type_col)
        celltype_probs_b = _load_celltype_probs(adata_b, celltype_probs_layer, cell_type_col)

        if celltype_probs_a is not None:
            logging.info(f"Source cell type probs: {celltype_probs_a.shape}")
        if celltype_probs_b is not None:
            logging.info(f"Target cell type probs: {celltype_probs_b.shape}")

    batches = []
    sketch_to_original = None
    source_groups = None
    target_groups = None

    if use_stratified_pairing:
        # STRATIFIED PAIRING: Geosketch both source and target into k paired groups
        logging.info(f"=== Using STRATIFIED PAIRING sampling strategy ===")
        logging.info(f"Sketch size: {sketch_size}, Fix: {stratified_pairing_fix}")

        (source_groups, target_groups), _mota_bv = _ghep_theo_ban_va(
            adata_a, adata_b, sketch_size=sketch_size, obsm_key=sketch_obsm_key,
            pca_components=sketch_pca_components, seed=seed, fix=stratified_pairing_fix)

        logging.info(f"Stratified pairing: {len(source_groups)} paired groups created "
                     f"| ban va: {_mota_bv}")

        # Create batch pairs
        batches = list(zip(source_groups, target_groups))
        n_source = n_a_orig  # Using full source dataset

    else:
        # ORIGINAL APPROACH: Sample source once, batch target
        logging.info(f"=== Using ORIGINAL sampling strategy ===")
        logging.info(f"Source sketch size: {sketch_size}, Target batch size: {sketch_size}")

        # 1. Sample source (reference) to reduce size
        if n_a_orig > sketch_size:
            logging.info(f"Geosketching source from {n_a_orig} to {sketch_size} cells...")
            sketch_to_original = geosketch_subsample(
                adata_a, sketch_size, obsm_key=sketch_obsm_key, pca_components=sketch_pca_components
            )
            n_source = len(sketch_to_original)

            # Subset celltype probabilities for source
            if celltype_probs_a is not None:
                celltype_probs_a = celltype_probs_a[sketch_to_original]
                logging.info(f"Subsetted source cell type probs to {celltype_probs_a.shape}")
        else:
            n_source = n_a_orig
            logging.info(f"No source sampling (size {n_a_orig} <= {sketch_size})")

        # 2. Sample target into batches
        target_batches = geosketch_target_batches(
            adata_b, sketch_size, obsm_key=sketch_obsm_key, pca_components=sketch_pca_components
        )

        logging.info(f"Created {len(target_batches)} target batches")

        # Create batch pairs (None for source means use all source cells)
        batches = [(None, target_batch) for target_batch in target_batches]

    # Prepare auxiliary data
    auxiliary_data = {
        'celltype_probs_a': celltype_probs_a,
        'celltype_probs_b': celltype_probs_b,
        'source_groups': source_groups,
        'target_groups': target_groups,
        'n_source': n_source,
        'n_target': n_b_orig
    }

    return batches, auxiliary_data, sketch_to_original
