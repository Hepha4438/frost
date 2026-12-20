"""FROST Stage-2 spatial smoothing, NCA microenvironment gate, and moment-locked calibration.

All computations match research/scripts/run45.py verbatim.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F_
from sklearn.neighbors import NearestNeighbors

from frost.baselines import align_coral
from frost.config import FROST_HYPERPARAMS
from frost.io import unit_rows


def build_spatial_graph(
    xy: np.ndarray,
    k: int = 15,
    r_max: float = 100.0,
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray, float, np.ndarray]:
    """Construct symmetric radius-capped kNN spatial graph, row-normalized by symmetric degree (matches run45.spatial_graph).

    Returns (Wn, nn_idx, ok, cut_fraction, sym_deg).
    """
    n = len(xy)
    k_eff = min(k, n - 1)
    d, idx = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=4).fit(xy).kneighbors(xy)
    d, idx = d[:, 1:], idx[:, 1:]
    ok = d <= r_max
    cut = float(1.0 - ok.mean())
    rows = np.repeat(np.arange(n), k_eff)[ok.ravel()]
    cols = idx.ravel()[ok.ravel()]
    W = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, n))
    W = W.maximum(W.T)
    deg = np.asarray(W.sum(1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    Wn = sp.diags(inv.astype(np.float32)) @ W
    return Wn.tocsr(), idx, ok, cut, deg


def build_bilateral_weights(
    idx: np.ndarray,
    ok: np.ndarray,
    Z: np.ndarray,
    c: float = 0.5,
    h: Optional[float] = None,
) -> Tuple[sp.csr_matrix, np.ndarray, float, float]:
    """Build symmetric float64 feature-preserving bilateral smoothing operator (matches run45.bilateral_W).

    Returns (Wn_float32, isolated_mask, median_dz, mean_n_eff).
    """
    n, k = idx.shape
    Zf = np.asarray(Z, np.float32)
    dz = np.linalg.norm(Zf[idx.ravel()].reshape(n, k, -1) - Zf[:, None, :], axis=2)
    med = float(np.median(dz[ok])) if ok.any() else 1.0
    bw = max(c * med, 1e-8) if h is None else max(float(h), 1e-8)
    w = np.exp(-(dz.astype(np.float64) ** 2) / (2.0 * bw * bw))
    m = ok.ravel() & (w.ravel() > 0.0)
    rows = np.repeat(np.arange(n), k)[m]
    cols = idx.ravel()[m]
    W = sp.csr_matrix((w.ravel()[m], (rows, cols)), shape=(n, n), dtype=np.float64)
    W = W.maximum(W.T)
    deg = np.asarray(W.sum(1)).ravel()
    alive = deg > np.finfo(np.float64).tiny
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=alive)
    Wn = (sp.diags(inv) @ W).tocsr()
    q = Wn.copy()
    q.data = q.data ** 2
    s2 = np.asarray(q.sum(1)).ravel()
    ne = float(np.mean(np.divide(1.0, s2, out=np.zeros_like(s2), where=s2 > 0)[alive])) if alive.any() else 0.0
    Wn = Wn.astype(np.float32)
    Wn.data[~np.isfinite(Wn.data)] = 0.0
    return Wn, ~alive, med, ne


def apply_frost_10(
    F0_eb0: np.ndarray,
    Fx: np.ndarray,
    train_idx: np.ndarray,
    ridge: float = 0.01,
) -> np.ndarray:
    """FROST 1.0 (FROST-EM): Stage-1 linear EM map followed by relative-ridge CORAL."""
    return np.asarray(align_coral(np.asarray(F0_eb0, np.float32), Fx, train_idx, ridge=ridge), np.float32)


def apply_frost_103(
    Zc: np.ndarray,
    idx_all: np.ndarray,
    ok_all: np.ndarray,
    alpha: float = 0.3,
    c: float = 0.5,
) -> np.ndarray:
    """FROST 1.0.3 (FROST-EM+S): CORAL followed by single-step spatial bilateral smoothing (matches run45._base14)."""
    Wb, isob, _, _ = build_bilateral_weights(idx_all, ok_all, Zc, c=c)
    WZ = np.asarray(Wb @ Zc, np.float32)
    Z3 = (1.0 - alpha) * Zc + alpha * WZ
    Z3[isob] = Zc[isob]
    return Z3


def fit_nca_microenv_gate(
    Fx: np.ndarray,
    xy_ref: np.ndarray,
    lab_ref: np.ndarray,
    r_max_um: float,
    lambdas: Iterable[float] = FROST_HYPERPARAMS["stage2"]["nca_lambdas"],
    fast: bool = False,
    shuffle_descriptor: bool = False,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Fit NCA group-lasso microenvironment gate on reference (matches run45._hoc18).

    Defaults to CPU and full lambda grid to match the paper's 25-pair benchmark and 86-row gate table.
    Pass `device="auto"` to use CUDA when available (matching downstream imputation's compute_frost_105_postproc).
    """
    t0 = time.perf_counter()
    hp = FROST_HYPERPARAMS["stage2"]
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    Fx32 = np.asarray(Fx, dtype=np.float32)
    mu14 = Fx32.mean(0)
    lab14 = np.asarray(lab_ref).astype(str)

    Wx14 = build_spatial_graph(xy_ref, k=int(hp["spatial_k"]), r_max=r_max_um)[0]
    isox14 = np.asarray(Wx14.sum(1)).ravel() <= 0
    codesx14 = pd.factorize(pd.Series(lab14))[0]
    Kx14 = int(codesx14.max()) + 1
    OH14 = np.zeros((len(Fx32), Kx14), np.float32)
    OH14[np.arange(len(Fx32)), codesx14] = 1.0
    Cx14 = np.asarray(Wx14 @ OH14, np.float32)
    Cx14[isox14] = OH14[isox14]
    cm14 = Cx14.mean(0)

    Dxe15 = unit_rows(Fx32 - mu14)
    Dxn15 = unit_rows(Cx14 - cm14)

    # Exact run45._hoc18 RNG sequence: draw sub first, then permute Dxn15 with the same generator when shuffling.
    r_ = np.random.default_rng(1)
    sub = r_.choice(len(Fx32), min(len(Fx32), int(hp["nca_subsample"])), replace=False)
    Nn = Dxn15[r_.permutation(len(Dxn15))] if shuffle_descriptor else Dxn15
    cand = (
        NearestNeighbors(n_neighbors=int(hp["nca_candidates"]) + 1, n_jobs=-1)
        .fit(np.hstack([Dxe15, Nn]))
        .kneighbors(np.hstack([Dxe15, Nn])[sub], return_distance=False)[:, 1:]
    )

    Et = torch.from_numpy(np.ascontiguousarray(Dxe15, np.float32)).to(dev)
    Nt = torch.from_numpy(np.ascontiguousarray(Nn, np.float32)).to(dev)
    y = torch.from_numpy(codesx14.astype(np.int64)).to(dev)
    st = torch.from_numpy(sub.astype(np.int64)).to(dev)
    ct = torch.from_numpy(cand.astype(np.int64)).to(dev)
    fr = np.bincount(codesx14[sub], minlength=Kx14).astype(np.float32)
    cw = torch.from_numpy(np.where(fr > 0, fr.sum() / np.maximum(fr, 1) / Kx14, 0).astype(np.float32)).to(dev)

    ntr = int(0.8 * len(sub))
    idx_tr = torch.arange(ntr)
    idx_va = torch.arange(ntr, len(sub)).to(dev)
    bs = int(hp["nca_batch_size"])

    def _loss(la: torch.Tensor, b: torch.Tensor, lt: torch.Tensor, bi: torch.Tensor) -> torch.Tensor:
        i_ = st[bi]
        c_ = ct[bi]
        dE = ((Et[i_][:, None, :] - Et[c_]) ** 2 * F_.softplus(la)).sum(-1)
        dN = ((Nt[i_][:, None, :] - Nt[c_]) ** 2 * b).sum(-1)
        att = torch.softmax(-torch.exp(lt) * (dE + dN), 1)
        pr = (att * (y[c_] == y[i_][:, None]).float()).sum(1).clamp_min(1e-8)
        return -(cw[y[i_]] * pr.log()).mean()

    lams = tuple(float(x) for x in lambdas)
    lam_order = (
        [min(lams), max(lams)] + [l for l in lams if l not in (min(lams), max(lams))]
        if (fast and len(lams) >= 2)
        else list(lams)
    )

    kq = []
    lr = float(hp["nca_lr"])
    for n18, lam in enumerate(lam_order):
        torch.manual_seed(0)
        la = torch.zeros(Et.shape[1], requires_grad=True, device=dev)
        b = torch.full((Nt.shape[1],), 0.69, requires_grad=True, device=dev)
        lt = torch.tensor(float(np.log(10.0)), requires_grad=True, device=dev)
        opt = torch.optim.Adam([la, b, lt], lr=lr)
        for _ in range(int(hp["nca_steps"])):
            bi = idx_tr[torch.randint(0, ntr, (bs,))]
            if dev != "cpu":
                bi = bi.to(dev)
            loss = _loss(la, b, lt, bi)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                nb = float(b.norm())
                if nb > 0:
                    b.mul_(max(0.0, 1.0 - lr * lam / nb))
                b.clamp_(min=0.0)
        with torch.no_grad():
            lv = float(np.mean([float(_loss(la, b, lt, idx_va[k:k + bs])) for k in range(0, len(idx_va), bs)]))
            A_ = (torch.exp(lt) * F_.softplus(la)).cpu().numpy()
            B_ = (torch.exp(lt) * b).cpu().numpy()
        if dev != "cpu":
            torch.cuda.synchronize()
        kq.append((lam, lv, A_, B_))
        if fast and n18 == 1 and kq[1][1] <= float(hp["nca_rel_tol"]) * min(kq[0][1], kq[1][1]):
            break

    if dev != "cpu":
        del Et, Nt, y, st, ct, cw, idx_va
        torch.cuda.empty_cache()

    lmin = min(k_[1] for k_ in kq)
    lam_sel, lv_sel, A_sel, B_sel = max([k_ for k_ in kq if k_[1] <= lmin * float(hp["nca_rel_tol"])], key=lambda k_: k_[0])
    sa = np.sqrt(A_sel).astype(np.float32)
    sb = np.sqrt(np.maximum(B_sel, 0)).astype(np.float32)

    kn = NearestNeighbors(n_neighbors=15, n_jobs=-1).fit(np.hstack([Dxe15 * sa, Dxn15 * sb]))
    kt = NearestNeighbors(n_neighbors=15, n_jobs=-1).fit(Dxe15 * sa)

    w_micro = round(float(B_sel.sum()), 3)
    k_nz = int((B_sel > 1e-6).sum())
    return {
        "gate_on": bool(w_micro > 0.0),
        "lam": float(lam_sel),
        "val_loss": float(lv_sel),
        "w_microenv": w_micro,
        "w_expr": round(float(A_sel.sum()), 3),
        "k_nonzero": k_nz,
        "sa": sa,
        "sb": sb,
        "kn": kn,
        "kt": kt,
        "mu_ref": mu14,
        "cm_ref": cm14,
        "codes_x": codesx14,
        "Kx": Kx14,
        "seconds": round(time.perf_counter() - t0, 3),
        "device": dev,
    }


def apply_frost_105(
    F0_eb0: np.ndarray,
    Fx: np.ndarray,
    train_idx: np.ndarray,
    ref_idx: np.ndarray,
    lab_ref: np.ndarray,
    xy_qry: np.ndarray,
    xy_ref: np.ndarray,
    dep_qry: np.ndarray,
    med_dep_ref: float,
    r_max_um: float,
    gate_cache: Optional[Dict[tuple, Dict[str, Any]]] = None,
    fast_gate: bool = False,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run full FROST Stage-2 pipeline returning (FROST_1.0, FROST_1.0.3, FROST_1.0.5, gate_meta)."""
    Fx32 = np.asarray(Fx, dtype=np.float32)
    lab14 = np.asarray(lab_ref).astype(str)
    ref14 = np.asarray(ref_idx)

    Zc = apply_frost_10(F0_eb0, Fx32, train_idx)
    Wn_all, idx_all, ok_all, _, _ = build_spatial_graph(xy_qry, k=15, r_max=r_max_um)
    iso = np.asarray(Wn_all.sum(1)).ravel() <= 0
    Z3 = apply_frost_103(Zc, idx_all, ok_all)

    Wx14 = build_spatial_graph(xy_ref, k=15, r_max=r_max_um)[0]
    isox14 = np.asarray(Wx14.sum(1)).ravel() <= 0
    codesx14 = pd.factorize(pd.Series(lab14))[0]
    Kx14 = int(codesx14.max()) + 1
    OH14 = np.zeros((len(Fx32), Kx14), np.float32)
    OH14[np.arange(len(Fx32)), codesx14] = 1.0
    Cx14 = np.asarray(Wx14 @ OH14, np.float32)
    Cx14[isox14] = OH14[isox14]

    cache_key = (
        int(Fx32.shape[0]),
        int(Fx32.shape[1]),
        round(float(Fx32[:50].sum()), 3),
        round(float(Cx14.sum()), 3),
        float(r_max_um),
        bool(fast_gate),
        str(device),
    )
    if gate_cache is not None and cache_key in gate_cache:
        gate = gate_cache[cache_key]
        reused = True
    else:
        gate = fit_nca_microenv_gate(Fx32, xy_ref, lab14, r_max_um=r_max_um, fast=fast_gate, device=device)
        if gate_cache is not None:
            gate_cache[cache_key] = gate
        reused = False

    mu14 = gate["mu_ref"]
    cm14 = gate["cm_ref"]
    g14 = 2.0 * float(med_dep_ref) / (float(med_dep_ref) + np.asarray(dep_qry, dtype=np.float64))

    nn_t = gate["kt"].kneighbors(unit_rows(Z3 - mu14) * gate["sa"], return_distance=False)
    Pq = np.zeros((len(Z3), Kx14), np.float32)
    np.add.at(Pq, (np.repeat(np.arange(len(Z3)), 15), codesx14[nn_t].ravel()), 1.0 / 15.0)
    Pq_sm = np.asarray(Wn_all @ Pq, np.float32)
    Pq_sm[iso] = Pq[iso]

    nn_d = gate["kn"].kneighbors(
        np.hstack([unit_rows(Z3 - mu14) * gate["sa"], unit_rows(Pq_sm - cm14) * gate["sb"]]),
        return_distance=False,
    )
    pur = np.array([np.bincount(r_).max() for r_ in codesx14[nn_d]], np.float32) / 15.0
    w = np.clip(0.5 * g14 * pur, 0.0, float(FROST_HYPERPARAMS["stage2"]["ngpl_max_w"])).astype(np.float32)[:, None]
    Zd = Z3 + np.asarray(w * (Fx32[nn_d].mean(1) - Fx32[nn_t].mean(1)), np.float32)

    cls14, code14 = np.unique(lab14[ref14], return_inverse=True)
    K14 = len(cls14)
    Fr14 = Fx32[ref14]
    mur14 = np.stack([Fr14[code14 == c].mean(0) for c in range(K14)]).astype(np.float32)
    varr14 = np.stack([Fr14[code14 == c].var(0) for c in range(K14)]).astype(np.float32)
    knn14 = NearestNeighbors(n_neighbors=15, n_jobs=-1).fit(unit_rows(Fr14 - mu14))

    nnd = knn14.kneighbors(unit_rows(Zd - mu14), return_distance=False)
    P_mat = np.zeros((len(Zd), K14), np.float32)
    np.add.at(P_mat, (np.repeat(np.arange(len(Zd)), 15), code14[nnd].ravel()), 1.0 / 15.0)
    wq = P_mat.sum(0)
    muq = (P_mat.T @ Zd) / np.maximum(wq, 1e-6)[:, None]
    varq = (P_mat.T @ (Zd * Zd)) / np.maximum(wq, 1e-6)[:, None] - muq * muq
    lo_clip, hi_clip = FROST_HYPERPARAMS["stage2"]["var_scale_clip"]
    sc = np.clip(np.sqrt(varr14 / np.maximum(varq, 1e-8)), lo_clip, hi_clip).astype(np.float32)
    sc = np.where((wq > 1.0)[:, None], sc, 1.0).astype(np.float32)

    Fv = np.zeros_like(Zd)
    for c in range(K14):
        pc = P_mat[:, c]
        if pc.max() <= 0:
            continue
        Fv += pc[:, None] * (np.where(wq[c] > 1.0, mur14[c], muq[c]) + sc[c] * (Zd - muq[c]))

    lab0 = np.array([np.bincount(r, minlength=K14).argmax() for r in code14[nnd]])
    nnf = knn14.kneighbors(unit_rows(Fv - mu14), return_distance=False)
    lab1 = np.array([np.bincount(r, minlength=K14).argmax() for r in code14[nnf]])
    d_lock = np.where((lab1 != lab0)[:, None], 0.0, Fv - Zd).astype(np.float32)
    Fm = np.asarray(Zd + d_lock, np.float32)

    meta = {
        "gate_on": gate["gate_on"],
        "lam": gate["lam"],
        "w_microenv": gate["w_microenv"],
        "k_nonzero": gate["k_nonzero"],
        "reused": reused,
        "r_max_um": r_max_um,
        "label_flip_frac": float((lab1 != lab0).mean()),
    }
    return Zc, Z3, Fm, meta
