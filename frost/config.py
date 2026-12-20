"""Canonical benchmark configuration, dataset registry, and paper hyperparameters for FROST."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# ==============================================================================
# 1. Exact upstream USHER reference (never redistributed inside frost_release)
# ==============================================================================
USHER_REPO_URL = "https://github.com/rohitsinghlab/usher.git"
USHER_COMMIT_SHA = "5e9d97a22faa479ee2b854dbb9c359e71433bab2"
USHER_LICENSE = "CC-BY-NC-SA-4.0"


# ==============================================================================
# 2. Hyperparameters matching Methods / Supplementary Table S1
# ==============================================================================
FROST_HYPERPARAMS = {
    # General benchmark constants
    "checkerboard_tile_um": 500.0,
    "n_holdout_eval_q": 10000,
    "n_target_sample": 20000,
    "n_ref_eval": 20000,
    "n_mix_eval": 6000,
    "n_max_class_scib": 1000,
    "target_strat_floor": 200,
    "knn_k_aux": 15,
    "knn_k_transfer": 15,
    "knn_k_niche": 15,
    "niche_n_hvg": 2000,
    "niche_n_pcs": 50,
    "pca_n_hvg": 2000,
    "pca_n_pcs": 50,
    # Stage 1: FROST-EM (Fused Gromov-Wasserstein + linear amortized M-step)
    "stage1": {
        "e_step_method": "fgw",
        "m_step_method": "global",
        "sampling_strategy": "celltype",
        "sketch_size": 4300,
        "sketch_obsm_key": "X_none",
        "use_stratified_pairing": True,
        "stratified_pairing_fix": True,
        "alpha": 0.3,
        "gamma": 0.4,
        "epsilon": 0.1,
        "knn_k": 30,
        "metric": "cosine",
        "m_step_metric": "euclidean",
        "lambda_cross": 0.9,
        "lambda_var": 0.1,
        "lambda_id": 0.3,
        "id_mode": "linear",
        "entropy_percentile": 90.0,
        "confidence_percentile": 10.0,
        "use_linear_assignment": True,
        "hungarian_capacity": 3,
        "hungarian_tau_prob": 5e-5,
        "steps_per_iter": 100,
        "lr": 1e-3,
        "n_iters": 10,
        "hidden_dim": None,
        "struct_cache_mode": "custom",
    },
    # Upstream USHER baseline (unmodified upstream repo)
    "upstream_usher": {
        "e_step_method": "fgw",
        "m_step_method": "global",
        "sampling_strategy": "celltype",
        "sketch_size": 4300,
        "sketch_obsm_key": "X_none",
        "use_stratified_pairing": True,
        "stratified_pairing_fix": True,
        "alpha": 0.3,
        "gamma": 0.4,
        "epsilon": 0.05,
        "knn_k": 30,
        "metric": "cosine",
        "m_step_metric": "euclidean",
        "lambda_cross": 0.9,
        "lambda_var": 0.1,
        "entropy_percentile": 90.0,
        "confidence_percentile": 10.0,
        "use_linear_assignment": True,
        "steps_per_iter": 100,
        "lr": 1e-3,
        "n_iters": 25,
        "hidden_dim": 512,
    },
    # Stage 2: CORAL -> bilateral smooth -> NCA group-lasso gate + ngpl + variance lock
    "stage2": {
        "coral_ridge": 0.01,
        "coral_eig_floor": 1e-12,
        "bilateral_alpha": 0.3,
        "bilateral_c": 0.5,
        "spatial_k": 15,
        "nca_lambdas": (0.0, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0),
        "nca_subsample": 20000,
        "nca_candidates": 50,
        "nca_steps": 300,
        "nca_batch_size": 1024,
        "nca_lr": 0.05,
        "nca_rel_tol": 1.005,
        "ngpl_max_w": 0.8,
        "var_scale_clip": (0.5, 2.0),
    },
    # Evaluation metrics
    "metrics": {
        "scib_k": 90,
        "st_moran_min": 0.10,
        "pas_k": 10,
        "pas15_k": 15,
    },
}


def target_spatial_radius_um(tissue: str) -> float:
    """Spatial graph edge cutoff R_max in microns: 200 um for spot Visium V1 (DLPFC, Heart, RCC), 100 um otherwise."""
    t = tissue.lower()
    if t == "dlpfc" or t.startswith("cvhrt") or t.startswith("cvrcc"):
        return 200.0
    return 100.0


TARGET_SPATIAL_RADIUS_UM = target_spatial_radius_um


# ==============================================================================
# 3. Original public sources & redistribution license audit
# ==============================================================================
SOURCE_REGISTRY = {
    "dlpfc": {
        "citation": "Maynard et al. 2021 (spatialLIBD) / Xu et al. 2025",
        "license": "CC-BY-4.0",
        "redistributable": True,
        "origin_type": "spatialLIBD / DeepGFT Zenodo",
        "kaggle_public_ref": "hepha4438/77d-usher",
    },
    "nsclc": {
        "citation": "He et al. 2022 (NanoString CosMx NSCLC)",
        "license": "CC-BY-4.0 + NanoString CosMx data terms",
        "redistributable": False,
        "origin_type": "zenodo",
        "url": "https://zenodo.org/records/15487520/files/cosmx_lung.zip?download=1",
    },
    "heart_kanemaru": {
        "citation": "Kanemaru et al. 2023 (Human Heart Visium V1)",
        "license": "CC-BY-4.0 (CELLxGENE)",
        "redistributable": True,
        "origin_type": "cellxgene",
        "url": "https://datasets.cellxgene.cziscience.com/95f8699a-3783-4371-9526-7115186e6875.h5ad",
    },
    "spatch": {
        "citation": "Ren et al. 2025 (SPATCH COAD / OV / HCC)",
        "license": "Academic portal (no explicit CC-BY redistribution license)",
        "redistributable": False,
        "origin_type": "spatch_aliyun",
        "portal": "http://spatch.pku-genomics.org",
    },
    "tma_wang": {
        "citation": "Wang et al. 2025 (nTMA / tTMA1 / tTMA2)",
        "license": "CC-BY-4.0 (Zenodo), downloaded directly from original Zenodo source per project policy",
        "redistributable": False,
        "origin_type": "zenodo",
        "url_h5ad": "https://zenodo.org/records/16848917/files/h5ad.zip?download=1",
        "url_source_data": "https://zenodo.org/records/16848917/files/Source_Data.zip?download=1",
    },
    "cervilla_2026": {
        "citation": "Cervilla et al. 2026 (Xenium 5K + Visium HD)",
        "license": "CC-BY-4.0 (Zenodo)",
        "redistributable": True,
        "origin_type": "zenodo",
        "url_xenium": "https://zenodo.org/api/records/18000256/files/xenium5K_{t}.zip/content",
        "url_visiumhd": "https://zenodo.org/api/records/17999961/files/visiumhd_{t}.zip/content",
    },
    "crc_10x": {
        "citation": "Oliveira & Sukovich et al. 2025 (10x CRC)",
        "license": "GEO public (GSE280314 / GSE280315)",
        "redistributable": True,
        "origin_type": "geo",
    },
    "rcc_cellxgene": {
        "citation": "CELLxGENE Renal Cell Carcinoma Visium",
        "license": "CC-BY-4.0 (CELLxGENE)",
        "redistributable": True,
        "origin_type": "cellxgene",
        "url": "https://datasets.cellxgene.cziscience.com/8ed77943-b258-4fca-887b-2a309cde0535.h5ad",
    },
    "scgpt_spatial_v1": {
        "citation": "Wang et al. / bowang-lab scGPT-spatial V1",
        "license": "Apache-2.0 / MIT (model weights on Figshare)",
        "redistributable": True,
        "origin_type": "figshare",
        "figshare_doi": "10.6084/m9.figshare.28356068",
        "repo_url": "https://github.com/bowang-lab/scGPT-spatial.git",
        "commit": "f9442d777ba47cd3dcac8253833a233ff5bf7262",  # last commit of the repo (2025-02-13); it was HEAD during every release run of Dec 2026
    },
}


# ==============================================================================
# 4. Canonical 25 Benchmark Pairs (KB1 + KB2)
# ==============================================================================
@dataclass(frozen=True)
class PairSpec:
    """Specification of a single cross-slice / cross-platform benchmark pair."""

    paper_name: str
    group: str          # "KB1" or "KB2"
    subgroup: str       # "kb1", "spatch", or "tma"
    tissue: str         # TISSUE identifier used in IO (e.g. "dlpfc", "coad", "cvt1crc")
    combo: str          # "<query_assay>/<rep>"
    target_assay: str   # Reference assay key (e.g. "dlpfc_ref", "xenium5k", "ref")
    label_track: str    # "shared" or "coarse"
    r_max_um: float
    source_key: str     # Key in SOURCE_REGISTRY


BENCHMARK_25_PAIRS: Tuple[PairSpec, ...] = (
    # --- KB1 (8 pairs) ---
    PairSpec("DLPFC 151509 (scGPT)", "KB1", "kb1", "dlpfc", "dlpfc151509/scgpt", "dlpfc_ref", "shared", 200.0, "dlpfc"),
    PairSpec("DLPFC 151672 (scGPT)", "KB1", "kb1", "dlpfc", "dlpfc151672/scgpt", "dlpfc_ref", "shared", 200.0, "dlpfc"),
    PairSpec("DLPFC Br5292 (scGPT)", "KB1", "kb1", "dlpfc", "dlpfc_q5292/scgpt", "dlpfc_ref", "shared", 200.0, "dlpfc"),
    PairSpec("NSCLC Lung13 (PCA)", "KB1", "kb1", "nsclc", "lung13/pca", "nsclc_ref", "shared", 100.0, "nsclc"),
    PairSpec("Heart hrtah1 (PCA)", "KB1", "kb1", "cvhrtah1", "q/pca", "ref", "shared", 200.0, "heart_kanemaru"),
    PairSpec("Heart hrtav14 (PCA)", "KB1", "kb1", "cvhrtav14", "q/pca", "ref", "shared", 200.0, "heart_kanemaru"),
    PairSpec("Heart hrtd8 (PCA)", "KB1", "kb1", "cvhrtd8", "q/pca", "ref", "shared", 200.0, "heart_kanemaru"),
    PairSpec("Heart hrtah6 (PCA)", "KB1", "kb1", "cvhrtah6", "q/pca", "ref", "shared", 200.0, "heart_kanemaru"),
    # --- KB2 SPATCH (12 pairs) ---
    PairSpec("COAD CosMx 6K", "KB2", "spatch", "coad", "cosmx6k/pca", "xenium5k", "shared", 100.0, "spatch"),
    PairSpec("COAD VisiumHD FF", "KB2", "spatch", "coad", "visiumhd_ff/scgpt", "xenium5k", "shared", 100.0, "spatch"),
    PairSpec("COAD VisiumHD FFPE", "KB2", "spatch", "coad", "visiumhd_ffpe/pca", "xenium5k", "shared", 100.0, "spatch"),
    PairSpec("COAD Stereo-seq", "KB2", "spatch", "coad", "stereoseq/scgpt", "xenium5k", "coarse", 100.0, "spatch"),
    PairSpec("OV CosMx 6K", "KB2", "spatch", "ov", "cosmx6k/pca", "xenium5k", "shared", 100.0, "spatch"),
    PairSpec("OV VisiumHD FF", "KB2", "spatch", "ov", "visiumhd_ff/scgpt", "xenium5k", "shared", 100.0, "spatch"),
    PairSpec("OV VisiumHD FFPE", "KB2", "spatch", "ov", "visiumhd_ffpe/scgpt", "xenium5k", "shared", 100.0, "spatch"),
    PairSpec("OV Stereo-seq", "KB2", "spatch", "ov", "stereoseq/scgpt", "xenium5k", "coarse", 100.0, "spatch"),
    PairSpec("HCC CosMx 6K", "KB2", "spatch", "hcc", "cosmx6k/pca", "xenium5k", "shared", 100.0, "spatch"),
    PairSpec("HCC VisiumHD FF", "KB2", "spatch", "hcc", "visiumhd_ff/pca", "xenium5k", "shared", 100.0, "spatch"),
    PairSpec("HCC VisiumHD FFPE", "KB2", "spatch", "hcc", "visiumhd_ffpe/scgpt", "xenium5k", "shared", 100.0, "spatch"),
    PairSpec("HCC Stereo-seq", "KB2", "spatch", "hcc", "stereoseq/scgpt", "xenium5k", "coarse", 100.0, "spatch"),
    # --- KB2 Wang TMA (5 pairs) ---
    PairSpec("nTMA Ovarian (CosMx)", "KB2", "tma", "cvtmaovarian", "cosmx/pca", "xenium", "shared", 100.0, "tma_wang"),
    PairSpec("nTMA Prostate (CosMx)", "KB2", "tma", "cvtmaprostate", "cosmx/pca", "xenium", "shared", 100.0, "tma_wang"),
    PairSpec("tTMA2 Kidney (CosMx)", "KB2", "tma", "cvt2kidney", "cosmx/pca", "xenium", "shared", 100.0, "tma_wang"),
    PairSpec("tTMA2 Lymphoma (CosMx)", "KB2", "tma", "cvt2nonhodgkinslymphoma", "cosmx/pca", "xenium", "shared", 100.0, "tma_wang"),
    PairSpec("tTMA1 CRC (MERSCOPE)", "KB2", "tma", "cvt1crc", "merscope/pca", "xenium", "shared", 100.0, "tma_wang"),
)

PAPER_NAME_BY_KEY: Dict[Tuple[str, str], str] = {
    (p.tissue, p.combo): p.paper_name for p in BENCHMARK_25_PAIRS
}

ARMS_CANONICAL: Tuple[str, ...] = (
    "raw",
    "center",
    "CORAL",
    "MNN-ref",
    "USHER",
    "FROST_1.0",
    "FROST_1.0.3",
    "FROST_1.0.5",
)

# Gate extra cohort metadata (SEA-AD excluded per release scope)
GATE_EXTRA_COHORTS: Dict[str, Dict[str, object]] = {
    "rcc_3": {
        "tissues": ["cvrccpd45816", "cvrccpd47171", "cvrccpd47512"],
        "target_assay": "ref",
        "r_max_um": 200.0,
        "source": "rcc_cellxgene",
    },
    "heart_extra_2": {
        "tissues": ["cvhrtd3", "cvhrtd7"],
        "target_assay": "ref",
        "r_max_um": 200.0,
        "source": "heart_kanemaru",
    },
    "cervilla_4": {
        "tissues": ["crc", "lung", "lymphoma", "ovary"],
        "target_assay": "xenium5k",
        "r_max_um": 100.0,
        "source": "cervilla_2026",
    },
    "crc_10x_3": {
        "tissues": ["crc1", "crc2", "crc5"],
        "target_assay": "xenium",
        "r_max_um": 100.0,
        "source": "crc_10x",
    },
    "ntma_extra_7": {
        "tissues": [f"cvtma{x}" for x in ("bladder", "colon", "heart", "kidney", "liver", "skin", "thyroid")],
        "target_assay": "xenium",
        "r_max_um": 100.0,
        "source": "tma_wang",
    },
    "ttma_extra_16": {
        "tissues": [
            "cvt1brc", "cvt1hnscc", "cvt1nsclc", "cvt1ov", "cvt1bladder", "cvt1melanoma",
            "cvt2dcisgrade2", "cvt2lnbcelllymphoma", "cvt2squamouscellcarcinoma", "cvt2bladder", "cvt2colonca", "cvt2liver",
            "cvt2melanoma", "cvt2ovarian", "cvt2pancreas", "cvt2renal",
        ],
        "target_assay": "xenium",
        "r_max_um": 100.0,
        "source": "tma_wang",
    },
}

# Active 78-row (dataset, tissue, combo, target_assay, r_max_um) table matching Table 2 / Table S8 (excluding dropped SEA-AD)
GATE_78_SPECS: Tuple[Tuple[str, str, str, str, float], ...] = (
    # SPATCH COAD (6), OV (7), HCC (6)
    ("SPATCH COAD", "coad", "cosmx6k/pca", "xenium5k", 100.0),
    ("SPATCH COAD", "coad", "visiumhd_ff/scgpt", "xenium5k", 100.0),
    ("SPATCH COAD", "coad", "visiumhd_ffpe/pca", "xenium5k", 100.0),
    ("SPATCH COAD", "coad", "stereoseq/scgpt", "xenium5k", 100.0),
    ("SPATCH COAD", "coad", "visiumhd_ff/pca", "xenium5k", 100.0),
    ("SPATCH COAD", "coad", "stereoseq/pca", "xenium5k", 100.0),
    ("SPATCH OV", "ov", "cosmx6k/pca", "xenium5k", 100.0),
    ("SPATCH OV", "ov", "visiumhd_ff/scgpt", "xenium5k", 100.0),
    ("SPATCH OV", "ov", "visiumhd_ffpe/scgpt", "xenium5k", 100.0),
    ("SPATCH OV", "ov", "stereoseq/scgpt", "xenium5k", 100.0),
    ("SPATCH OV", "ov", "visiumhd_ff/pca", "xenium5k", 100.0),
    ("SPATCH OV", "ov", "visiumhd_ffpe/pca", "xenium5k", 100.0),
    ("SPATCH OV", "ov", "stereoseq/pca", "xenium5k", 100.0),
    ("SPATCH HCC", "hcc", "cosmx6k/pca", "xenium5k", 100.0),
    ("SPATCH HCC", "hcc", "visiumhd_ff/pca", "xenium5k", 100.0),
    ("SPATCH HCC", "hcc", "visiumhd_ffpe/scgpt", "xenium5k", 100.0),
    ("SPATCH HCC", "hcc", "stereoseq/scgpt", "xenium5k", 100.0),
    ("SPATCH HCC", "hcc", "visiumhd_ffpe/pca", "xenium5k", 100.0),
    ("SPATCH HCC", "hcc", "stereoseq/pca", "xenium5k", 100.0),
    # DLPFC (6) & NSCLC (2)
    ("DLPFC", "dlpfc", "dlpfc151509/pca", "dlpfc_ref", 200.0),
    ("DLPFC", "dlpfc", "dlpfc151509/scgpt", "dlpfc_ref", 200.0),
    ("DLPFC", "dlpfc", "dlpfc151672/pca", "dlpfc_ref", 200.0),
    ("DLPFC", "dlpfc", "dlpfc151672/scgpt", "dlpfc_ref", 200.0),
    ("DLPFC", "dlpfc", "dlpfc_q5292/pca", "dlpfc_ref", 200.0),
    ("DLPFC", "dlpfc", "dlpfc_q5292/scgpt", "dlpfc_ref", 200.0),
    ("NSCLC", "nsclc", "lung13/pca", "nsclc_ref", 100.0),
    ("NSCLC", "nsclc", "lung13/scgpt", "nsclc_ref", 100.0),
    # Cervilla (8) & 10x CRC (3)
    ("Cervilla lung", "cvlung", "visiumhd/pca", "xenium5k", 100.0),
    ("Cervilla lung", "cvlung", "visiumhd/scgpt", "xenium5k", 100.0),
    ("Cervilla ovary", "cvovarian", "visiumhd/pca", "xenium5k", 100.0),
    ("Cervilla ovary", "cvovarian", "visiumhd/scgpt", "xenium5k", 100.0),
    ("Cervilla lymphoma", "cvlymphoma", "visiumhd/pca", "xenium5k", 100.0),
    ("Cervilla lymphoma", "cvlymphoma", "visiumhd/scgpt", "xenium5k", 100.0),
    ("Cervilla CRC", "cvcolorectal", "visiumhd/pca", "xenium5k", 100.0),
    ("Cervilla CRC", "cvcolorectal", "visiumhd/scgpt", "xenium5k", 100.0),
    ("10x CRC P1", "cvcrc1", "visiumhd/pca", "xenium", 100.0),
    ("10x CRC P2", "cvcrc2", "visiumhd/pca", "xenium", 100.0),
    ("10x CRC P5", "cvcrc5", "visiumhd/pca", "xenium", 100.0),
    # tTMA1 (10) & tTMA2 (12) & nTMA (9)
    ("tTMA1 bladder", "cvt1bladder", "merscope/pca", "xenium", 100.0),
    ("tTMA1 CRC", "cvt1crc", "merscope/pca", "xenium", 100.0),
    ("tTMA1 HNSCC", "cvt1hnscc", "merscope/pca", "xenium", 100.0),
    ("tTMA1 melanoma", "cvt1melanoma", "merscope/pca", "xenium", 100.0),
    ("tTMA1 BRC", "cvt1brc", "cosmx/pca", "xenium", 100.0),
    ("tTMA1 BRC", "cvt1brc", "merscope/pca", "xenium", 100.0),
    ("tTMA1 NSCLC", "cvt1nsclc", "cosmx/pca", "xenium", 100.0),
    ("tTMA1 NSCLC", "cvt1nsclc", "merscope/pca", "xenium", 100.0),
    ("tTMA1 OV", "cvt1ov", "cosmx/pca", "xenium", 100.0),
    ("tTMA1 OV", "cvt1ov", "merscope/pca", "xenium", 100.0),
    ("tTMA2 non-Hodgkin", "cvt2nonhodgkinslymphoma", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 colon", "cvt2colonca", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 DCIS", "cvt2dcisgrade2", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 pancreas", "cvt2pancreas", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 kidney", "cvt2kidney", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 renal", "cvt2renal", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 SCC", "cvt2squamouscellcarcinoma", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 bladder", "cvt2bladder", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 ovarian", "cvt2ovarian", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 liver", "cvt2liver", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 LN B-cell", "cvt2lnbcelllymphoma", "cosmx/pca", "xenium", 100.0),
    ("tTMA2 melanoma", "cvt2melanoma", "cosmx/pca", "xenium", 100.0),
    ("nTMA bladder", "cvtmabladder", "cosmx/pca", "xenium", 100.0),
    ("nTMA colon", "cvtmacolon", "cosmx/pca", "xenium", 100.0),
    ("nTMA heart", "cvtmaheart", "cosmx/pca", "xenium", 100.0),
    ("nTMA kidney", "cvtmakidney", "cosmx/pca", "xenium", 100.0),
    ("nTMA liver", "cvtmaliver", "cosmx/pca", "xenium", 100.0),
    ("nTMA ovarian", "cvtmaovarian", "cosmx/pca", "xenium", 100.0),
    ("nTMA prostate", "cvtmaprostate", "cosmx/pca", "xenium", 100.0),
    ("nTMA skin", "cvtmaskin", "cosmx/pca", "xenium", 100.0),
    ("nTMA thyroid", "cvtmathyroid", "cosmx/pca", "xenium", 100.0),
    # Heart (6), RCC (3), SEA-AD (8)
    ("tim hrtah1", "cvhrtah1", "q/pca", "ref", 200.0),
    ("tim hrtah6", "cvhrtah6", "q/pca", "ref", 200.0),
    ("tim hrtav14", "cvhrtav14", "q/pca", "ref", 200.0),
    ("tim hrtd3", "cvhrtd3", "q/pca", "ref", 200.0),
    ("tim hrtd7", "cvhrtd7", "q/pca", "ref", 200.0),
    ("tim hrtd8", "cvhrtd8", "q/pca", "ref", 200.0),
    ("RCC rccpd45816", "cvrccpd45816", "q/pca", "ref", 200.0),
    ("RCC rccpd47171", "cvrccpd47171", "q/pca", "ref", 200.0),
    ("RCC rccpd47512", "cvrccpd47512", "q/pca", "ref", 200.0),
)

DEFAULT_VERIFY_TOL = 5e-4
