"""FROST Stage-1 EM aligner (eb0): calls vendored FDS/src_cuda exactly as run31/run38/run20 did."""

from __future__ import annotations

import atexit
import gc
import logging
import os
import random
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import torch

from frost.config import FROST_HYPERPARAMS

_VENDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_src_cuda")
_USHER_FILES = (
    "run_usher.py",
    "e_step_utils.py",
    "m_step_utils.py",
    "model_utils.py",
    "graph_utils.py",
    "celltype_utils.py",
    "gs_utils.py",
    "geosketch_standalone.py",
    "spatial_utils.py",
    "plot_utils.py",
    "struct_cache.py",
    "aux_spatial.py",
)
_MOD_NAMES = tuple(os.path.splitext(f)[0] for f in _USHER_FILES)

# Exact 15 patches from research/scripts/build22.py applied to unchanged FDS/src_cuda at runtime.
_RSC = (
    "import rapids_singlecell as rsc",
    "try:\n    import rapids_singlecell as rsc\nexcept Exception:\n    rsc = None   # chỉ dùng để vẽ UMAP debug",
)
_SC = (
    "import scanpy as sc",
    "try:\n    import scanpy as sc\nexcept Exception:\n    sc = None",
)
_NEW_LOSS = '''        _id_mode = os.environ.get("USHER_ID_MODE", "full")
        if _id_mode == "linear":
            assert isinstance(model.net, nn.Linear), "USHER_ID_MODE=linear chỉ hợp lệ khi model.net là nn.Linear (hidden_dim=None)"
            _id_term = F.mse_loss(source_transformed - model.net.bias, source_features)
        else:
            _id_term = F.mse_loss(source_transformed, source_features)
        loss = lambda_cross * loss_cross + lambda_var * loss_var + float(os.environ.get("USHER_LAMBDA_ID", 0)) * _id_term'''
_FGW_MAUX_OLD = (
    "        aux_source_torch = torch.from_numpy(aux_features_source).float().to(device)\n"
    "        aux_target_torch = torch.from_numpy(aux_features_target).float().to(device)\n"
    "        M_aux = torch.cdist(aux_source_torch, aux_target_torch, p=2)\n"
    "        M_aux = M_aux / (M_aux.max().clamp(min=1e-8))\n"
)
_FGW_MAUX_NEW = _FGW_MAUX_OLD + "        import aux_spatial as _asp\n        M_aux = _asp.combine(M_aux, src_idx, tgt_idx)\n"
_SINK_MAUX_OLD = (
    "        aux_source_torch = torch.from_numpy(aux_features_source).to(device).float()\n"
    "        aux_target_torch = torch.from_numpy(aux_features_target).to(device).float()\n"
    "        M_aux = torch.cdist(aux_source_torch, aux_target_torch, p=2)\n"
    "\n"
    "        if torch.isnan(M_aux).any():\n"
    "            logging.warning(\"M_aux contains NaN values.\")\n"
    "            \n"
    "        M_aux = M_aux / (M_aux.max().clamp(min=1e-8))\n"
)
_SINK_MAUX_NEW = _SINK_MAUX_OLD + (
    "        import aux_spatial as _asp\n"
    "        M_aux = _asp.combine(M_aux, None, None)   # compute_transport_ot: không có src_idx/tgt_idx, "
    "không dùng thực tế (e_step_method luôn 'fgw')\n"
)
_BUILD22_PATCHES: Tuple[Tuple[str, str, str], ...] = (
    ("run_usher.py", *_RSC),
    ("plot_utils.py", *_RSC),
    ("run_usher.py", *_SC),
    ("plot_utils.py", *_SC),
    (
        "run_usher.py",
        'if True:\n        from model_utils import save_alignment_model\n        dir_path = "../datasets/scGPT_example/"',
        'if os.environ.get("USHER_SAVE_DIR"):\n        from model_utils import save_alignment_model\n        dir_path = os.environ["USHER_SAVE_DIR"]',
    ),
    (
        "run_usher.py",
        "e_step_method=e_step_method, seed=2025\n",
        'e_step_method=e_step_method, seed=2025 + int(os.environ.get("USHER_SEED", 0))\n',
    ),
    ("run_usher.py", "seed=2025 + it", 'seed=2025 + int(os.environ.get("USHER_SEED", 0)) + it'),
    ("run_usher.py", "max_workers=min(len(batches), 4)", 'max_workers=min(len(batches), int(os.environ.get("USHER_EM_WORKERS", 4)))'),
    ("m_step_utils.py", "import logging\n", "import logging, os\n"),
    ("m_step_utils.py", "        loss = lambda_cross * loss_cross + lambda_var * loss_var", _NEW_LOSS),
    (
        "e_step_utils.py",
        "    low_rank_dim: int = 64  # Kích thước Low-Rank\n) -> torch.Tensor:",
        "    low_rank_dim: int = 64,  # Kích thước Low-Rank\n    src_idx=None, tgt_idx=None\n) -> torch.Tensor:",
    ),
    (
        "e_step_utils.py",
        "    if use_knn_graph:\n        C1 = compute_knn_graph_distance(features_source_lr, k=knn_k, metric=metric, device=device)",
        "    import struct_cache as _sc\n    if _sc.MODE != 'off' and src_idx is not None and tgt_idx is not None:\n"
        "        C1 = _sc.source_C(src_idx, features_source_lr, knn_k, device, compute_knn_graph_distance, metric)\n"
        "        C2 = _sc.target_C(tgt_idx, features_target_lr, knn_k, device)\n"
        "    elif use_knn_graph:\n        C1 = compute_knn_graph_distance(features_source_lr, k=knn_k, metric=metric, device=device)",
    ),
    (
        "e_step_utils.py",
        "            use_knn_graph=use_knn_graph, device=device, iteration=iteration, verbose=verbose\n        )\n    else:",
        "            use_knn_graph=use_knn_graph, device=device, iteration=iteration, verbose=verbose,\n"
        "            src_idx=source_indices, tgt_idx=target_indices\n        )\n    else:",
    ),
    ("e_step_utils.py", _FGW_MAUX_OLD, _FGW_MAUX_NEW),
    ("e_step_utils.py", _SINK_MAUX_OLD, _SINK_MAUX_NEW),
)

_EXPERIMENTAL_ENV_KEYS = (
    "USHER_UOT",
    "USHER_UOT_TAU",
    "USHER_GAMMA_TC",
    "USHER_LAM_KHOI",
    "USHER_KAPPA_PM",
    "USHER_LAM_GRP",
    "USHER_CE_CACH",
    "USHER_KEEP_PI",
    "USHER_MOE_K",
    "USHER_MOE_R",
    "USHER_NC_K",
    "USHER_GN_K",
    "USHER_PATCH_N",
    "USHER_PATCH_SKETCH",
    "USHER_SAVE_DIR",
)

_STAGED_DIRS: Dict[bool, str] = {}


def _stage_patched_src_cuda(cpu_mode: bool) -> str:
    """Copy vendored unchanged src_cuda files to a temp dir and apply the exact 15 build22 patches."""
    if cpu_mode in _STAGED_DIRS and os.path.isdir(_STAGED_DIRS[cpu_mode]):
        return _STAGED_DIRS[cpu_mode]

    dst = tempfile.mkdtemp(prefix="frost_em_src_cuda_")
    atexit.register(lambda d=dst: shutil.rmtree(d, ignore_errors=True))

    for fn in _USHER_FILES:
        src = os.path.join(_VENDOR_DIR, fn)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing vendored src_cuda file: {src}")
        shutil.copy2(src, os.path.join(dst, fn))

    for fn, old, new in _BUILD22_PATCHES:
        fp = os.path.join(dst, fn)
        with open(fp, "r", encoding="utf-8") as f:
            txt = f.read()
        count = txt.count(old)
        assert count == 1, f"{fn}: expected patch target once, found {count}: {old[:60]!r}"
        with open(fp, "w", encoding="utf-8") as f:
            f.write(txt.replace(old, new, 1))

    if cpu_mode:
        # Exact CPU safety rewrite from kaggle_push/tools/build_kb2.py:96-99 (never alters GPU path).
        for fn in _USHER_FILES:
            fp = os.path.join(dst, fn)
            with open(fp, "r", encoding="utf-8") as f:
                t = f.read()
            t = t.replace('else "mps"', 'else "cpu"')
            t = t.replace("else 'mps'", "else 'cpu'")
            t = t.replace('device="cuda"', 'device="cpu"')
            t = t.replace("device='cuda'", "device='cpu'")
            t = t.replace('device="cuda:0"', 'device="cpu"')
            t = t.replace(".cuda()", '.to("cpu")')
            t = t.replace(".to('cuda')", '.to("cpu")')
            t = t.replace('.to("cuda")', '.to("cpu")')
            t = t.replace("torch.cuda.synchronize()", "None")
            t = t.replace("torch.cuda.current_stream().synchronize()", "None")
            with open(fp, "w", encoding="utf-8") as f:
                f.write(t)

    _STAGED_DIRS[cpu_mode] = dst
    return dst


def run_frost_stage1(
    Fs: np.ndarray,
    train_idx: np.ndarray,
    P_aux: np.ndarray,
    Fx: np.ndarray,
    tgt_idx: np.ndarray,
    lab_ref: np.ndarray,
    classes: np.ndarray,
    F_struct_src: Optional[np.ndarray],
    F_struct_tgt: Optional[np.ndarray],
    seed: int = 0,
    cfg: Optional[Dict[str, Any]] = None,
    device: Optional[str] = None,
    em_workers: int = 4,
    lam: float = 0.3,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run FROST Stage-1 amortized EM alignment (eb0) via vendored FDS/src_cuda.

    Matches research/scripts/run31.usher_struct -> run20.usher_variant_T -> src_cuda/run_usher.py.
    """
    hp = dict(FROST_HYPERPARAMS["stage1"])
    if cfg:
        hp.update(cfg)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cpu_mode = (device == "cpu") or (not torch.cuda.is_available())
    if cpu_mode:
        device = "cpu"

    staged_dir = _stage_patched_src_cuda(cpu_mode=cpu_mode)

    Fs32 = np.asarray(Fs, dtype=np.float32)
    Fx32 = np.asarray(Fx, dtype=np.float32)
    train_idx = np.asarray(train_idx)
    tgt_idx = np.asarray(tgt_idx)
    cls_list = list(classes)

    Pt = np.zeros((len(tgt_idx), len(cls_list)), np.float32)
    Pt[np.arange(len(tgt_idx)), [cls_list.index(c) for c in lab_ref[tgt_idx]]] = 1
    adata_a = ad.AnnData(X=Fs32[train_idx], obs=pd.DataFrame(index=[f"s{i}" for i in train_idx]))
    adata_b = ad.AnnData(X=Fx32[tgt_idx], obs=pd.DataFrame({"ct": lab_ref[tgt_idx]}, index=[f"t{i}" for i in tgt_idx]))
    adata_a.obs["ct"] = "unknown"
    adata_a.obsm["X_celltype_probs"] = P_aux[train_idx].astype(np.float32)
    adata_b.obsm["X_celltype_probs"] = Pt

    saved_path = list(sys.path)
    saved_env: Dict[str, Optional[str]] = {
        k: os.environ.get(k)
        for k in ("USHER_SEED", "USHER_EM_WORKERS", "USHER_ID_MODE", "USHER_LAMBDA_ID") + _EXPERIMENTAL_ENV_KEYS
    }
    saved_mods = {m: sys.modules.pop(m, None) for m in _MOD_NAMES}

    for k in _EXPERIMENTAL_ENV_KEYS:
        os.environ.pop(k, None)
    os.environ["USHER_SEED"] = str(seed)
    os.environ["USHER_EM_WORKERS"] = str(em_workers)
    os.environ["USHER_ID_MODE"] = str(hp.get("id_mode", "linear"))
    os.environ["USHER_LAMBDA_ID"] = str(hp.get("lambda_id", lam))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not cpu_mode:
        torch.cuda.manual_seed_all(seed)

    sys.path.insert(0, staged_dir)
    info: Dict[str, Any] = {}
    try:
        import aux_spatial as asp
        import run_usher as U
        import struct_cache as SC

        logging.getLogger().setLevel(logging.WARNING)
        cache_mode = str(hp.get("struct_cache_mode", "custom"))
        f_s_sub = None if F_struct_src is None else F_struct_src[train_idx]
        f_t_sub = None if F_struct_tgt is None else F_struct_tgt[tgt_idx]
        asp.reset(0.0, 100.0, None, None)
        SC.FUSE_BETA = 0.0
        SC.XY_SRC = None
        SC.XY_TGT = None
        SC.reset(cache_mode, f_s_sub, f_t_sub)

        sketch_size = min(int(hp["sketch_size"]), len(train_idx), len(tgt_idx))
        t0 = time.time()
        model, _, _, T_full, mean, std = U.align_features_fgw(
            adata_a,
            adata_b,
            e_step_method=str(hp["e_step_method"]),
            m_step_method=str(hp["m_step_method"]),
            sampling_strategy=str(hp["sampling_strategy"]),
            sketch_size=sketch_size,
            sketch_obsm_key=str(hp["sketch_obsm_key"]),
            use_stratified_pairing=bool(hp["use_stratified_pairing"]),
            stratified_pairing_fix=bool(hp["stratified_pairing_fix"]),
            cell_type_col="ct",
            celltype_probs_layer="X_celltype_probs",
            alpha=float(hp["alpha"]),
            gamma=float(hp["gamma"]),
            epsilon=float(hp["epsilon"]),
            knn_k=int(hp["knn_k"]),
            metric=str(hp["metric"]),
            m_step_metric=str(hp["m_step_metric"]),
            lambda_cross=float(hp["lambda_cross"]),
            lambda_var=float(hp["lambda_var"]),
            entropy_percentile=float(hp["entropy_percentile"]),
            confidence_percentile=float(hp["confidence_percentile"]),
            use_linear_assignment=bool(hp["use_linear_assignment"]),
            steps_per_iter=int(hp["steps_per_iter"]),
            lr=float(hp["lr"]),
            n_iters=int(hp["n_iters"]),
            hidden_dim=hp["hidden_dim"],
            device=device,
            verbose=False,
        )
        info["em_seconds"] = round(time.time() - t0, 1)
        info["cache_stats"] = dict(SC.STATS)
        info["seed"] = int(seed)
        info["n_iters"] = int(hp["n_iters"])
        info["sketch_size"] = sketch_size
        info["device"] = device

        SC.reset("off")
        del T_full
        if not cpu_mode:
            torch.cuda.empty_cache()

        dev_t = torch.device(device)
        with torch.no_grad():
            model.eval()
            x = torch.from_numpy(Fs32).to(dev_t)
            y = model((x - mean) / std) * std + mean if mean is not None else model(x)
            out = y.cpu().numpy()
        del model
    finally:
        for m in _MOD_NAMES:
            sys.modules.pop(m, None)
            if saved_mods[m] is not None:
                sys.modules[m] = saved_mods[m]
        sys.path[:] = saved_path
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out, info
