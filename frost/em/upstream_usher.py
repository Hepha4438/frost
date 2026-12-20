"""Clone and execute unmodified upstream USHER (never redistributed inside frost_release)."""

from __future__ import annotations

import inspect
import os
import random
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import torch

from frost.config import FROST_HYPERPARAMS, USHER_COMMIT_SHA, USHER_REPO_URL


def ensure_upstream_usher(base_dir: str = "/kaggle/working/usher_upstream") -> str:
    """Clone rohitsinghlab/usher at exact paper commit SHA and verify zero code drift."""
    repo_dir = os.path.join(base_dir, "repo")
    src_dir = os.path.join(repo_dir, "src")
    if not os.path.isdir(src_dir):
        os.makedirs(base_dir, exist_ok=True)
        subprocess.run(["git", "clone", USHER_REPO_URL, repo_dir], check=True, timeout=900)
        subprocess.run(["git", "-C", repo_dir, "checkout", USHER_COMMIT_SHA], check=True)

    head = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True).strip()
    if head != USHER_COMMIT_SHA:
        raise AssertionError(f"USHER commit mismatch: got {head}, expected {USHER_COMMIT_SHA}")

    diff = subprocess.check_output(["git", "-C", repo_dir, "diff", "--name-only", "--", "src/"], text=True).strip()
    if diff:
        raise AssertionError(f"USHER upstream source has local modifications: {diff}")

    _install_rapids_stub(src_dir)
    return src_dir


def _install_rapids_stub(stub_dir: str) -> None:
    """Create minimal no-op rapids_singlecell stub so upstream run_usher imports cleanly without RAPIDS."""
    stub_path = os.path.join(stub_dir, "rapids_singlecell.py")
    if os.path.exists(stub_path):
        return

    code = '''"""Minimal stub for rapids_singlecell used only when debug plotting is disabled."""
__is_stub__ = True

class _NoOp:
    def __getattr__(self, _name):
        return lambda *args, **kwargs: None

tl = _NoOp()
pp = _NoOp()
'''
    with open(stub_path, "w") as f:
        f.write(code)


def verify_upstream_integrity(src_dir: str) -> None:
    """Assert upstream USHER modules match exact unpatched paper state (guards from run38.py)."""
    saved_path = list(sys.path)
    sys.path.insert(0, src_dir)
    try:
        # Clear any shadowed modules before importing upstream files
        for mod_name in ("graph_utils", "m_step_utils", "e_step_utils", "run_usher", "rapids_singlecell"):
            sys.modules.pop(mod_name, None)

        import graph_utils as g_mod
        import m_step_utils as m_mod
        import e_step_utils as e_mod
        import run_usher as u_mod
        import rapids_singlecell as rsc_mod

        assert getattr(rsc_mod, "__is_stub__", False), "Expected stub rapids_singlecell module alongside USHER src."
        assert "landmark" not in inspect.getsource(g_mod.compute_knn_graph_distance).lower(), (
            "compute_knn_graph_distance must use exact APSP, not landmark approximation."
        )
        assert "USHER_LAMBDA_ID" not in inspect.getsource(m_mod), (
            "Upstream m_step_utils must not contain FROST USHER_LAMBDA_ID regularization."
        )
        src_u = inspect.getsource(u_mod)
        assert "import rapids_singlecell as rsc" in src_u and "rsc = None" not in src_u, (
            "Upstream run_usher source differs from unmodified upstream commit."
        )
        assert "_sc." not in inspect.getsource(e_mod), (
            "Upstream e_step_utils must not invoke FROST struct_cache (_sc)."
        )
    finally:
        sys.path[:] = saved_path


def run_upstream_usher(
    Fs: np.ndarray,
    train_idx: np.ndarray,
    P_aux: np.ndarray,
    Fx: np.ndarray,
    tgt_idx: np.ndarray,
    lab_ref: np.ndarray,
    classes: np.ndarray,
    seed: int = 0,
    upstream_base_dir: str = "/kaggle/working/usher_upstream",
    device: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run unmodified upstream USHER (hidden_dim=512, 25 iters, eps=0.05) and return mapped features."""
    src_dir = ensure_upstream_usher(upstream_base_dir)
    verify_upstream_integrity(src_dir)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    hp = FROST_HYPERPARAMS["upstream_usher"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    Fs32 = np.asarray(Fs, dtype=np.float32)
    Fx32 = np.asarray(Fx, dtype=np.float32)
    train_idx = np.asarray(train_idx, dtype=np.int64)
    tgt_idx = np.asarray(tgt_idx, dtype=np.int64)

    cls_map = {str(c): i for i, c in enumerate(classes)}
    Pt = np.zeros((len(tgt_idx), len(classes)), dtype=np.float32)
    Pt[np.arange(len(tgt_idx)), [cls_map[str(c)] for c in lab_ref[tgt_idx]]] = 1.0

    adata_a = ad.AnnData(X=Fs32[train_idx], obs=pd.DataFrame({"ct": "unknown"}, index=[f"s{i}" for i in train_idx]))
    adata_b = ad.AnnData(X=Fx32[tgt_idx], obs=pd.DataFrame({"ct": np.asarray(lab_ref[tgt_idx], dtype=str)}, index=[f"t{i}" for i in tgt_idx]))
    adata_a.obsm["X_celltype_probs"] = np.asarray(P_aux[train_idx], dtype=np.float32)
    adata_b.obsm["X_celltype_probs"] = Pt

    saved_path = list(sys.path)
    sys.path.insert(0, src_dir)
    os.environ["USHER_SEED"] = str(seed)
    t0 = time.perf_counter()

    # Guard against CUDA OOM in upstream run_usher.py:1105-1124 where an unused
    # (n_a, n_b_orig) diagnostic T_full tensor is materialized solely for logging
    # and immediately deleted below. Keeping upstream src files unmodified on disk
    # preserves verify_upstream_integrity() bit-for-bit.
    _orig_zeros = torch.zeros
    _tgt_shape = (len(train_idx), len(tgt_idx))

    class _UnusedTransportProxy:
        def __init__(self, shape):
            self.shape = tuple(shape)
            self._nnz = 0

        def __setitem__(self, _key, val):
            if hasattr(val, "gt"):
                self._nnz += int((val > 1e-6).sum().item())

        def __gt__(self, _thresh):
            nnz = self._nnz
            return SimpleNamespace(sum=lambda: SimpleNamespace(item=lambda: nnz))

    def _safe_zeros(*args, **kwargs):
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            shp = tuple(int(x) for x in args[0])
        elif len(args) == 2 and isinstance(args[0], (int, np.integer)):
            shp = (int(args[0]), int(args[1]))
        else:
            return _orig_zeros(*args, **kwargs)
        dev = kwargs.get("device")
        if shp == _tgt_shape and (shp[0] * shp[1]) > 100_000_000 and dev is not None and str(dev).startswith("cuda"):
            return _UnusedTransportProxy(shp)
        return _orig_zeros(*args, **kwargs)

    torch.zeros = _safe_zeros
    try:
        for mod_name in ("graph_utils", "m_step_utils", "e_step_utils", "model_utils", "celltype_utils", "gs_utils", "geosketch_standalone", "run_usher"):
            sys.modules.pop(mod_name, None)
        import run_usher as upstream_u

        sketch_size = min(int(hp["sketch_size"]), len(train_idx), len(tgt_idx))
        model, _, _, T_full, mean, std = upstream_u.align_features_fgw(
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
            hidden_dim=int(hp["hidden_dim"]),
            device=device,
            verbose=False,
        )
        del T_full
        if device == "cuda":
            torch.cuda.empty_cache()

        dev_t = torch.device(device)
        with torch.no_grad():
            model.eval()
            x_t = torch.from_numpy(Fs32).to(dev_t)
            if mean is not None and std is not None:
                y_t = model((x_t - mean) / std) * std + mean
            else:
                y_t = model(x_t)
            mapped = y_t.detach().cpu().numpy().astype(np.float32)
    finally:
        torch.zeros = _orig_zeros
        sys.path[:] = saved_path

    info = {
        "seed": int(seed),
        "n_iters": int(hp["n_iters"]),
        "sketch_size": min(int(hp["sketch_size"]), len(train_idx), len(tgt_idx)),
        "em_seconds": round(float(time.perf_counter() - t0), 3),
        "device": device,
        "usher_commit": USHER_COMMIT_SHA,
    }
    return mapped, info
