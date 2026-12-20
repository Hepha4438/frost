"""Downstream evaluation: zero-shot reference-trained malignant cell & tissue classification.

Ports downstream/malignant/run_downstream_malignant.py faithfully (including REF_ST_ARI gate,
spatial_block_bootstrap, tma_binary_metrics, tma_group_bootstrap, and core-level TMA evaluation).
"""

from __future__ import annotations

import io
import os
import re
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from frost.io import (
    COAD_COARSE_MAP,
    decode_h5_strings,
    find_path,
    load_lite_assay,
    read_h5_column,
    unit_rows,
)
from frost.metrics import transferred_labels


# Reference st_ari from paper/notes/per_seed_25pairs.csv (seeds 0,1,2) for exact reproducibility verification.
REF_ST_ARI: Dict[str, Dict[str, Dict[str, List[float]]]] = {
    "nsclc": {
        "lung13/pca": {
            "raw": [0.5539, 0.5539, 0.5539],
            "center": [0.6248, 0.6248, 0.6248],
            "CORAL": [0.3290, 0.3290, 0.3290],
            "MNN-ref": [0.5694, 0.5694, 0.5694],
            "USHER": [0.6204, 0.6164, 0.6144],
            "FROST_EM": [0.4934, 0.4973, 0.4907],
            "FROST_105": [0.5250, 0.5286, 0.5271],
        }
    },
    "coad": {
        "cosmx6k/pca": {
            "raw": [0.3671, 0.3671, 0.3671],
            "center": [0.6804, 0.6804, 0.6804],
            "CORAL": [0.5877, 0.5877, 0.5877],
            "MNN-ref": [0.6484, 0.6484, 0.6484],
            "USHER": [0.6572, 0.6650, 0.6608],
            "FROST_EM": [0.7511, 0.7527, 0.7543],
            "FROST_105": [0.7822, 0.7799, 0.7817],
        },
        "visiumhd_ff/scgpt": {
            "raw": [0.6858, 0.6858, 0.6858],
            "center": [0.6738, 0.6738, 0.6738],
            "CORAL": [0.3654, 0.3654, 0.3654],
            "MNN-ref": [0.6880, 0.6880, 0.6880],
            "USHER": [0.6010, 0.5939, 0.5950],
            "FROST_EM": [0.5800, 0.5836, 0.5758],
            "FROST_105": [0.6032, 0.6089, 0.6019],
        },
        "visiumhd_ffpe/pca": {
            "raw": [0.7016, 0.7016, 0.7016],
            "center": [0.7951, 0.7951, 0.7951],
            "CORAL": [0.6990, 0.6990, 0.6990],
            "MNN-ref": [0.7523, 0.7523, 0.7523],
            "USHER": [0.6657, 0.6703, 0.6727],
            "FROST_EM": [0.7427, 0.7438, 0.7436],
            "FROST_105": [0.7773, 0.7804, 0.7769],
        },
        "stereoseq/scgpt": {
            "raw": [0.6456, 0.6456, 0.6456],
            "center": [0.6828, 0.6828, 0.6828],
            "CORAL": [0.5083, 0.5083, 0.5083],
            "MNN-ref": [0.6582, 0.6582, 0.6582],
            "USHER": [0.7006, 0.6977, 0.6955],
            "FROST_EM": [0.6814, 0.6833, 0.6787],
            "FROST_105": [0.7009, 0.7035, 0.6973],
        },
    },
    "ov": {
        "cosmx6k/pca": {
            "CORAL": [0.5375, 0.5375, 0.5375], "FROST_EM": [0.6768, 0.6786, 0.6813],
            "FROST_105": [0.7061, 0.7071, 0.7088], "MNN-ref": [0.6514, 0.6514, 0.6514],
            "USHER": [0.6614, 0.6559, 0.6527], "center": [0.6774, 0.6774, 0.6774], "raw": [0.4235, 0.4235, 0.4235],
        },
        "stereoseq/scgpt": {
            "CORAL": [0.3995, 0.3995, 0.3995], "FROST_EM": [0.6747, 0.6742, 0.6772],
            "FROST_105": [0.7012, 0.7015, 0.7016], "MNN-ref": [0.6888, 0.6888, 0.6888],
            "USHER": [0.6917, 0.6891, 0.6844], "center": [0.6972, 0.6972, 0.6972], "raw": [0.5913, 0.5913, 0.5913],
        },
        "visiumhd_ff/scgpt": {
            "CORAL": [0.3457, 0.3457, 0.3457], "FROST_EM": [0.5827, 0.5835, 0.5833],
            "FROST_105": [0.5883, 0.5869, 0.5885], "MNN-ref": [0.5709, 0.5709, 0.5709],
            "USHER": [0.6359, 0.6375, 0.6397], "center": [0.6000, 0.6000, 0.6000], "raw": [0.5524, 0.5524, 0.5524],
        },
        "visiumhd_ffpe/scgpt": {
            "CORAL": [0.7117, 0.7117, 0.7117], "FROST_EM": [0.8746, 0.8731, 0.8716],
            "FROST_105": [0.8775, 0.8764, 0.8757], "MNN-ref": [0.8897, 0.8897, 0.8897],
            "USHER": [0.8242, 0.8199, 0.8218], "center": [0.8727, 0.8727, 0.8727], "raw": [0.8893, 0.8893, 0.8893],
        },
    },
    "hcc": {
        "cosmx6k/pca": {
            "CORAL": [0.4961, 0.4961, 0.4961], "FROST_EM": [0.6475, 0.6459, 0.6474],
            "FROST_105": [0.6778, 0.6768, 0.6788], "MNN-ref": [0.5077, 0.5077, 0.5077],
            "USHER": [0.4743, 0.4558, 0.4710], "center": [0.6660, 0.6660, 0.6660], "raw": [0.5571, 0.5571, 0.5571],
        },
        "stereoseq/scgpt": {
            "CORAL": [0.0874, 0.0874, 0.0874], "FROST_EM": [0.1443, 0.1388, 0.1448],
            "FROST_105": [0.1551, 0.1503, 0.1586], "MNN-ref": [0.2454, 0.2454, 0.2454],
            "USHER": [0.1673, 0.1760, 0.1704], "center": [0.1659, 0.1659, 0.1659], "raw": [0.1893, 0.1893, 0.1893],
        },
        "visiumhd_ff/pca": {
            "CORAL": [0.1041, 0.1041, 0.1041], "FROST_EM": [0.1194, 0.1185, 0.1217],
            "FROST_105": [0.1495, 0.1469, 0.1508], "MNN-ref": [0.5580, 0.5580, 0.5580],
            "USHER": [0.1404, 0.1297, 0.1397], "center": [0.2905, 0.2905, 0.2905], "raw": [0.5124, 0.5124, 0.5124],
        },
        "visiumhd_ffpe/scgpt": {
            "CORAL": [0.1341, 0.1341, 0.1341], "FROST_EM": [0.1619, 0.1620, 0.1575],
            "FROST_105": [0.1777, 0.1794, 0.1714], "MNN-ref": [0.5846, 0.5846, 0.5846],
            "USHER": [0.1768, 0.1716, 0.1761], "center": [0.2133, 0.2133, 0.2133], "raw": [0.5762, 0.5762, 0.5762],
        },
    },
    "cvt1crc": {
        "merscope/pca": {
            "raw": [0.7609, 0.7609, 0.7609],
            "center": [0.5561, 0.5561, 0.5561],
            "CORAL": [0.3945, 0.3945, 0.3945],
            "MNN-ref": [0.7634, 0.7634, 0.7634],
            "USHER": [0.4123, 0.4151, 0.4170],
            "FROST_EM": [0.4220, 0.4226, 0.4224],
            "FROST_105": [0.5701, 0.5658, 0.5643],
        }
    },
}

COAD_T_MARKERS = ("LGR5", "CDK4", "FGFR3", "TOP2A", "MKI67", "BMP7", "DACH1", "MYC", "AXIN2")
COAD_N_MARKERS = ("FCGBP", "KRT20", "MUC4", "DUOX2")

COAD_SPATIAL_CLUSTERS = {
    "xenium5k": ({"0", "2"}, {"4"}),
    "cosmx6k": ({"2", "4"}, {"1"}),
    "visiumhd_ffpe": ({"1", "6", "7"}, {"4"}),
}
COAD_SC_MAP = COAD_SPATIAL_CLUSTERS


def verify_ref_st_ari(
    tissue: str,
    combo: str,
    arm_maps: Dict[str, Any],
    Fx_ref: np.ndarray,
    ref_idx: np.ndarray,
    lab_ref: np.ndarray,
    lab_q: np.ndarray,
    q_idx: np.ndarray,
    seed: int = 0,
    tol: float = 5e-4,
    strict: bool = True,
) -> List[Dict[str, Any]]:
    """Reproducibility gate checking st_ari of each arm map against REF_ST_ARI (matches run_downstream_malignant.py:1602-1625)."""
    ref_ari_map = REF_ST_ARI.get(tissue, {}).get(combo, {})
    lab_true_q = np.asarray(lab_q).astype(str)[q_idx]
    rows: List[Dict[str, Any]] = []
    for arm, val in arm_maps.items():
        if arm not in ref_ari_map:
            continue
        maps_list = val if isinstance(val, (list, tuple)) else [val]
        for idx_m, Fm in enumerate(maps_list):
            sd = seed if not isinstance(val, (list, tuple)) else idx_m
            dd = np.asarray(transferred_labels(Fm, Fx_ref, ref_idx, lab_ref, q_idx, k=15)).astype(str)
            ari = round(float(adjusted_rand_score(lab_true_q, dd)), 4)
            expected = float(ref_ari_map[arm][sd])
            err = round(abs(ari - expected), 4)
            ok = abs(ari - expected) <= tol
            rows.append({
                "tissue": tissue,
                "combo": combo,
                "arm": arm,
                "seed": sd,
                "observed": ari,
                "expected": expected,
                "abs_error": err,
                "status": "PASS" if ok else "FAIL",
            })
            if not ok and strict and not (arm == "USHER" and tissue in ("ov", "hcc") and sd == 0):
                raise AssertionError(f"st_ari diff {tissue} {combo} {arm} s{sd}: got {ari} vs {expected}")
    return rows


def fast_auroc_auprc(y: np.ndarray, score: np.ndarray) -> Tuple[float, float]:
    """Exact tie-aware AUROC and AUPRC matching scikit-learn trapezoidal/step conventions."""
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")

    order = np.argsort(-score, kind="mergesort")
    y_sorted = y[order]
    s_sorted = score[order]
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[thresh_idx].astype(np.float64)
    fps = (1 + thresh_idx - tps).astype(np.float64)

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auroc = float(trap(tpr, fpr))

    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    auprc = float(np.sum((rec - rec_prev) * prec))
    return auroc, auprc


def evaluate_binary_and_spatial_grid(
    y_true: np.ndarray,
    prob: np.ndarray,
    pred: np.ndarray,
    xy: np.ndarray,
    grid_um: float = 100.0,
    min_cells: int = 5,
) -> Dict[str, Any]:
    """Compute cell-level AUROC/AUPRC/F1/bAcc plus 100 um spatial tumor-fraction grid Dice & IoU."""
    y_true = np.asarray(y_true, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.int64)
    auroc, auprc = fast_auroc_auprc(y_true, prob)

    tp = int(((y_true == 1) & (pred == 1)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    tn = int(((y_true == 0) & (pred == 0)).sum())
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1) if (2 * tp + fp + fn) > 0 else 0.0
    bacc = 0.5 * ((tp / max(tp + fn, 1)) + (tn / max(tn + fp, 1)))
    cell_iou = tp / max(tp + fp + fn, 1) if (tp + fp + fn) > 0 else 0.0

    gx = np.floor((xy[:, 0] - xy[:, 0].min()) / grid_um).astype(np.int64)
    gy = np.floor((xy[:, 1] - xy[:, 1].min()) / grid_um).astype(np.int64)
    agg = pd.DataFrame({"g": gx * 1000003 + gy, "yt": y_true, "yp": pred}).groupby("g").agg(
        n=("yt", "size"), ft=("yt", "mean"), fp=("yp", "mean")
    )
    agg = agg[agg["n"] >= min_cells]
    if len(agg) == 0:
        gdice = giou = gsoft = gpcc = float("nan")
    else:
        mt = (agg["ft"].to_numpy() > 0.5).astype(np.int64)
        mp = (agg["fp"].to_numpy() > 0.5).astype(np.int64)
        inter = int(((mt == 1) & (mp == 1)).sum())
        union = int(((mt == 1) | (mp == 1)).sum())
        denom = int(mt.sum() + mp.sum())
        gdice = (2.0 * inter / denom) if denom > 0 else float("nan")
        giou = (inter / union) if union > 0 else float("nan")
        ft = agg["ft"].to_numpy()
        fp_ = agg["fp"].to_numpy()
        gsoft = float(2.0 * np.minimum(ft, fp_).sum() / max(ft.sum() + fp_.sum(), 1e-12))
        gpcc = float(np.corrcoef(ft, fp_)[0, 1]) if ft.std() > 0 and fp_.std() > 0 else float("nan")

    return {
        "auroc": round(float(auroc), 4),
        "auprc": round(float(auprc), 4),
        "f1": round(float(f1), 4),
        "bacc": round(float(bacc), 4),
        "cell_dice": round(float(f1), 4),
        "cell_iou": round(float(cell_iou), 4),
        "grid_dice_100": round(float(gdice), 4) if not np.isnan(gdice) else None,
        "grid_iou_100": round(float(giou), 4) if not np.isnan(giou) else None,
        "grid_soft_dice_100": round(float(gsoft), 4) if not np.isnan(gsoft) else None,
        "grid_corr_100": round(float(gpcc), 4) if not np.isnan(gpcc) else None,
        "n_eval": int(len(y_true)),
        "pos_frac_true": round(float(y_true.mean()), 4),
        "pos_frac_pred": round(float(pred.mean()), 4),
    }


def make_reference_classifiers(Fx: np.ndarray, y_ref: np.ndarray, y_ref_multi: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Fit reference-only LogisticRegression and cosine 15-NN classifiers."""
    Fx32 = np.asarray(Fx, dtype=np.float32)
    scaler = StandardScaler().fit(Fx32)
    X_sc = scaler.transform(Fx32)
    lr = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=0).fit(X_sc, y_ref)

    mu_x = Fx32.mean(axis=0)
    knn = NearestNeighbors(n_neighbors=15, metric="euclidean", n_jobs=-1).fit(unit_rows(Fx32 - mu_x))

    multi = None
    if y_ref_multi is not None:
        lr_m = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=0).fit(X_sc, y_ref_multi)
        multi = (lr_m, np.asarray(y_ref_multi))

    return {"scaler": scaler, "lr": lr, "mu_x": mu_x, "knn": knn, "y_ref": np.asarray(y_ref, dtype=np.int64), "multi": multi}


def predict_reference_classifiers(
    clf: Dict[str, Any],
    Fm: np.ndarray,
    y_q_multi: Optional[np.ndarray] = None,
    pos_name: Optional[str] = None,
    need_knn: bool = True,
) -> Dict[str, Any]:
    """Apply frozen reference classifiers zero-shot to aligned query features."""
    Fm32 = np.asarray(Fm, dtype=np.float32)
    prob_lr = clf["lr"].predict_proba(clf["scaler"].transform(Fm32))[:, 1]
    pred_lr = (prob_lr >= 0.5).astype(np.int64)

    prob_knn = pred_knn = nn = None
    if need_knn:
        nn = clf["knn"].kneighbors(unit_rows(Fm32 - clf["mu_x"]), return_distance=False)
        prob_knn = clf["y_ref"][nn].mean(axis=1)
        pred_knn = (prob_knn >= 0.5).astype(np.int64)

    tme_fp_lr = tme_fp_knn = None
    if clf["multi"] is not None and y_q_multi is not None and pos_name is not None:
        lr_m, y_ref_m = clf["multi"]
        pred_m_lr = lr_m.predict(clf["scaler"].transform(Fm32))
        tme_fp_lr = {}
        tme_fp_knn = {} if need_knn else None
        if need_knn and nn is not None:
            cls_u, code_u = np.unique(y_ref_m, return_inverse=True)
            cnt = np.zeros((len(Fm32), len(cls_u)), dtype=np.int32)
            np.add.at(cnt, (np.repeat(np.arange(len(Fm32)), 15), code_u[nn].ravel()), 1)
            pred_m_knn = cls_u[cnt.argmax(axis=1)]
        for c in np.unique(y_q_multi):
            m = y_q_multi == c
            if m.any():
                tme_fp_lr[str(c)] = round(float((pred_m_lr[m] == pos_name).mean()), 4)
                if need_knn and tme_fp_knn is not None:
                    tme_fp_knn[str(c)] = round(float((pred_m_knn[m] == pos_name).mean()), 4)

    return {"lr": (prob_lr, pred_lr), "knn": (prob_knn, pred_knn), "tme_fp_lr": tme_fp_lr, "tme_fp_knn": tme_fp_knn}


def spatial_block_bootstrap(
    tile_ids: np.ndarray,
    y_true: np.ndarray,
    xy: np.ndarray,
    preds_by_arm_seed: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Paired spatial block bootstrap over 500 um checkerboard tiles (matches run_downstream_malignant.py:523-618)."""
    uniq_tiles, tile_inv = np.unique(tile_ids, return_inverse=True)
    n_tiles = len(uniq_tiles)
    tile_cells = [np.where(tile_inv == t)[0] for t in range(n_tiles)]
    rng = np.random.RandomState(seed)

    arms = list(preds_by_arm_seed.keys())
    deltas = {a: {m: [] for m in ("auroc", "auprc", "f1", "bacc", "cell_iou", "grid_dice_100")} for a in arms if a != "FROST_105"}
    abs_boots = {a: {m: [] for m in ("auroc", "auprc", "f1", "bacc", "cell_iou", "grid_dice_100")} for a in arms}

    for _ in range(n_boot):
        draw = rng.randint(0, n_tiles, size=n_tiles)
        idx = np.concatenate([tile_cells[t] for t in draw])
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        xy_b = xy[idx]
        gx = np.floor((xy_b[:, 0] - xy_b[:, 0].min()) / 100.0).astype(np.int64)
        gy = np.floor((xy_b[:, 1] - xy_b[:, 1].min()) / 100.0).astype(np.int64)
        draw_id = np.concatenate([np.full(len(tile_cells[t]), k, dtype=np.int64) for k, t in enumerate(draw)])
        gkey = draw_id * 1000000007 + gx * 1000003 + gy
        _, ginv = np.unique(gkey, return_inverse=True)
        ng = int(ginv.max()) + 1
        gn = np.bincount(ginv, minlength=ng)
        gt = np.bincount(ginv, weights=yt, minlength=ng)
        ok = gn >= 5
        mt = (gt[ok] > 0.5 * gn[ok]) if ok.any() else None

        arm_vals = {}
        for a in arms:
            seed_metrics = []
            for prob, pred in preds_by_arm_seed[a]:
                pb = prob[idx]
                pd_ = pred[idx]
                auroc, auprc = fast_auroc_auprc(yt, pb)
                tp = int(((yt == 1) & (pd_ == 1)).sum())
                fp = int(((yt == 0) & (pd_ == 1)).sum())
                fn = int(((yt == 1) & (pd_ == 0)).sum())
                tn = int(((yt == 0) & (pd_ == 0)).sum())
                f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
                bacc = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
                ciou = tp / max(tp + fp + fn, 1)
                if ok.any() and mt is not None:
                    gp = np.bincount(ginv, weights=pd_, minlength=ng)
                    mp = gp[ok] > 0.5 * gn[ok]
                    denom = int(mt.sum() + mp.sum())
                    gd = (2.0 * int((mt & mp).sum()) / denom) if denom > 0 else np.nan
                else:
                    gd = np.nan
                seed_metrics.append((auroc, auprc, f1, bacc, ciou, gd))
            arr = np.nanmean(seed_metrics, axis=0)
            arm_vals[a] = {
                "auroc": arr[0], "auprc": arr[1], "f1": arr[2],
                "bacc": arr[3], "cell_iou": arr[4], "grid_dice_100": arr[5],
            }
            for m, val in arm_vals[a].items():
                abs_boots[a][m].append(val)

        for a in deltas:
            for m in deltas[a]:
                deltas[a][m].append(arm_vals["FROST_105"][m] - arm_vals[a][m])

    n_valid = len(abs_boots["FROST_105"]["auroc"]) if "FROST_105" in abs_boots else 0
    summary: Dict[str, Any] = {"n_tiles": int(n_tiles), "n_boot": int(n_valid), "abs_ci": {}, "delta_frost_minus_arm": {}}
    for a in arms:
        summary["abs_ci"][a] = {}
        for m, vals in abs_boots[a].items():
            v = np.asarray(vals, dtype=np.float64)
            v = v[~np.isnan(v)]
            summary["abs_ci"][a][m] = {
                "mean": round(float(v.mean()), 4),
                "ci95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)],
            } if len(v) else None
    for a in deltas:
        summary["delta_frost_minus_arm"][a] = {}
        for m, vals in deltas[a].items():
            v = np.asarray(vals, dtype=np.float64)
            v = v[~np.isnan(v)]
            if len(v):
                p2 = 2.0 * min(float((v <= 0).mean()), float((v >= 0).mean()))
                summary["delta_frost_minus_arm"][a][m] = {
                    "mean_delta": round(float(v.mean()), 4),
                    "ci95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)],
                    "p_boot": round(float(min(p2, 1.0)), 6),
                }
            else:
                summary["delta_frost_minus_arm"][a][m] = None
    return summary


def tma_binary_metrics(y_true: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    """Binary classification metrics for TMA evaluation (matches run_downstream_malignant.py:757-770)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    if len(y_true) == 0 or np.unique(y_true).size < 2:
        return {key: np.nan for key in ("auroc", "auprc", "f1", "bacc")}
    auroc, auprc = fast_auroc_auprc(y_true, prob)
    pred = (prob >= 0.5).astype(np.int64)
    return {
        "auroc": float(auroc),
        "auprc": float(auprc),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "bacc": float(balanced_accuracy_score(y_true, pred)),
    }


def tma_group_bootstrap(
    y_true: np.ndarray,
    groups: np.ndarray,
    probs_by_arm: Dict[str, List[np.ndarray]],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """Patient- or core-level clustered bootstrap for TMA evaluation (matches run_downstream_malignant.py:772-843)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    groups = np.asarray(groups, dtype=str)
    unique_groups = np.unique(groups)
    group_rows = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rng = np.random.RandomState(seed)
    metrics = ("auroc", "auprc", "f1", "bacc")
    absolute = {arm: {metric: [] for metric in metrics} for arm in probs_by_arm}
    deltas = {arm: {metric: [] for metric in metrics} for arm in probs_by_arm if arm != "FROST_105"}
    valid = 0

    for _ in range(n_boot):
        draw = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_rows[group] for group in draw])
        y = y_true[idx]
        if np.unique(y).size < 2:
            continue
        valid += 1
        arm_values = {}
        for arm, seed_probs in probs_by_arm.items():
            seed_metrics = [tma_binary_metrics(y, prob[idx]) for prob in seed_probs]
            arm_values[arm] = {
                metric: float(np.mean([row[metric] for row in seed_metrics]))
                for metric in metrics
            }
            for metric in metrics:
                absolute[arm][metric].append(arm_values[arm][metric])
        for arm in deltas:
            for metric in metrics:
                deltas[arm][metric].append(arm_values["FROST_105"][metric] - arm_values[arm][metric])

    def summarize(values: List[float]) -> Optional[Dict[str, Any]]:
        arr = np.asarray(values, dtype=np.float64)
        if len(arr) == 0:
            return None
        return {
            "mean": round(float(arr.mean()), 4),
            "ci95": [round(float(x), 4) for x in np.percentile(arr, [2.5, 97.5])],
        }

    absolute_summary = {
        arm: {metric: summarize(values) for metric, values in by_metric.items()}
        for arm, by_metric in absolute.items()
    }
    delta_summary: Dict[str, Any] = {}
    for arm, by_metric in deltas.items():
        delta_summary[arm] = {}
        for metric, values in by_metric.items():
            arr = np.asarray(values, dtype=np.float64)
            if len(arr) == 0:
                delta_summary[arm][metric] = None
                continue
            p_two_sided = 2 * min(float((arr <= 0).mean()), float((arr >= 0).mean()))
            delta_summary[arm][metric] = {
                "mean_delta": round(float(arr.mean()), 4),
                "ci95": [round(float(x), 4) for x in np.percentile(arr, [2.5, 97.5])],
                "p_boot": round(min(p_two_sided, 1.0), 6),
            }
    return {
        "n_groups": int(len(unique_groups)),
        "groups": unique_groups.tolist(),
        "n_boot_requested": int(n_boot),
        "n_boot_valid": int(valid),
        "absolute": absolute_summary,
        "delta_frost_minus_arm": delta_summary,
    }


def compute_coad_marker_score(tissue: str, assay: str, target_ids: np.ndarray, roots: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, int, int]:
    """Compute log1p(CP10k) differential tumor vs normal epithelial marker score."""
    X, obs, var, _ = load_lite_assay(tissue, assay, roots=roots)
    pos = pd.Index(obs.index.astype(str)).get_indexer(target_ids)
    if (pos < 0).any():
        raise ValueError(f"Missing {int((pos < 0).sum())} IDs for {assay}")
    X = X[pos]
    sym = var["symbol"].astype(str).to_numpy()
    sym_idx = pd.Series(np.arange(len(sym)), index=sym)
    sym_idx = sym_idx[~sym_idx.index.duplicated()]
    t_cols = [int(sym_idx[g]) for g in COAD_T_MARKERS if g in sym_idx.index]
    n_cols = [int(sym_idx[g]) for g in COAD_N_MARKERS if g in sym_idx.index]

    tc = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    sf = 1e4 / np.maximum(tc, 1.0)
    st = np.log1p(X[:, t_cols].toarray().astype(np.float64) * sf[:, None]).mean(axis=1)
    sn = np.log1p(X[:, n_cols].toarray().astype(np.float64) * sf[:, None]).mean(axis=1)
    return (st - sn).astype(np.float64), len(t_cols), len(n_cols)


def calibrate_coad_reference_threshold(
    score_ref: np.ndarray,
    sc_ref: np.ndarray,
    lab_ref: np.ndarray,
    target_assay: str = "xenium5k",
) -> Tuple[float, Dict[str, Any]]:
    """Select tau_ref by maximizing balanced accuracy on clean Xenium 5K epithelial spatial clusters."""
    is_epi = np.asarray(lab_ref, dtype=str) == "Epithelial"
    tum_set, norm_set = COAD_SPATIAL_CLUSTERS[target_assay]
    mask_cal = is_epi & np.isin(sc_ref, list(tum_set | norm_set))
    y_cal = np.isin(sc_ref[mask_cal], list(tum_set)).astype(np.int64)

    taus = np.linspace(-1.0, 1.0, 41)
    baccs = [balanced_accuracy_score(y_cal, (score_ref[mask_cal] >= t).astype(int)) for t in taus]
    tau_ref = float(taus[int(np.argmax(baccs))])
    au_r, _ = fast_auroc_auprc(y_cal, score_ref[mask_cal])
    yp = (score_ref[mask_cal] >= tau_ref).astype(int)

    stats = {
        "assay": target_assay,
        "tau_ref": round(tau_ref, 3),
        "auroc_score_vs_sc": round(au_r, 4),
        "acc": round(float((yp == y_cal).mean()), 4),
        "bacc": round(float(balanced_accuracy_score(y_cal, yp)), 4),
        "kappa": round(float(cohen_kappa_score(y_cal, yp)), 4),
        "n_epi_sc_clean": int(mask_cal.sum()),
        "n_epi_total": int(is_epi.sum()),
    }
    return tau_ref, stats


def load_spatial_cluster_labels(tissue: str, assay: str, target_ids: np.ndarray, roots: Optional[Sequence[str]] = None) -> np.ndarray:
    """Load `spatial_cluster` column aligned to `target_ids` from lite or full h5ad."""
    candidates = [
        f"scen1_{tissue}_lite/{assay}_sub.h5ad",
        f"spatch_{tissue}_lite/{assay}_sub.h5ad",
        f"{assay}_sub.h5ad",
        f"scen1_{tissue}/{assay}_tx/transcriptome/adata.h5ad",
        f"spatch_{tissue}/{assay}_tx/transcriptome/adata.h5ad",
    ]
    for pat in candidates:
        path = find_path([pat], roots=roots)
        if path is None:
            continue
        with h5py.File(path, "r") as f:
            obs_g = f["obs"]
            if "spatial_cluster" not in obs_g:
                continue
            idx_k = obs_g.attrs.get("_index", "_index")
            if isinstance(idx_k, (bytes, np.bytes_)):
                idx_k = idx_k.decode()
            cell_ids = decode_h5_strings(obs_g[idx_k][()])
            sc_vals = read_h5_column(obs_g, "spatial_cluster")
        return pd.Series(sc_vals.astype(str), index=cell_ids.astype(str)).reindex(target_ids).to_numpy()
    raise FileNotFoundError(f"Could not find spatial_cluster for {tissue}/{assay}")


def _normalize_core_key(val: Any) -> Optional[str]:
    if pd.isna(val):
        return None
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)) and float(val).is_integer():
        return str(int(val))
    return re.sub(r"\.0+$", "", str(val).strip())


def load_tma_core_metadata(source_data_zip_url: str = "https://zenodo.org/records/16848917/files/Source_Data.zip?download=1") -> Dict[str, Dict[str, Any]]:
    """Fetch published tTMA1 tumor/normal & patient mapping from Zenodo 16848917 Source_Data.zip."""
    local_zip = find_path(["Source_Data.zip", "Fig_1.xlsx"])
    if local_zip and local_zip.endswith(".xlsx"):
        frame = pd.read_excel(local_zip, sheet_name="tTMA1_metadata")
    else:
        if local_zip:
            payload = open(local_zip, "rb").read()
        else:
            from frost.data_prep import download_file
            import tempfile
            _zp = download_file(source_data_zip_url, os.path.join(tempfile.mkdtemp(), "Source_Data.zip"), timeout=60, max_seconds=900)
            with open(_zp, "rb") as _fh:
                payload = _fh.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            books = [n for n in archive.namelist() if os.path.basename(n).lower() == "fig_1.xlsx" and not os.path.basename(n).startswith("._")]
            if len(books) != 1:
                raise RuntimeError(f"Expected single Fig_1.xlsx in Source_Data.zip, found {books}")
            frame = pd.read_excel(io.BytesIO(archive.read(books[0])), sheet_name="tTMA1_metadata")

    cols = {re.sub(r"[^a-z0-9]+", "", str(c).lower()): c for c in frame.columns}
    core_col = next(c for n, c in cols.items() if "core" in n and "index" in n)
    status_col = next(c for n, c in cols.items() if "tumor" in n and "normal" in n)
    patient_col = next(c for n, c in cols.items() if "patient" in n and "number" in n)

    out: Dict[str, Dict[str, Any]] = {}
    for _, row in frame[[core_col, status_col, patient_col]].iterrows():
        cid = _normalize_core_key(row[core_col])
        st = pd.to_numeric(row[status_col], errors="coerce")
        pid = _normalize_core_key(row[patient_col])
        if cid is not None and not pd.isna(st) and pid is not None:
            out[cid] = {"status": int(st), "patient_id": str(pid)}
    return out


def evaluate_tma_crc(
    Fx_ref: np.ndarray,
    lab_ref: np.ndarray,
    obs_ref_ids: pd.Index,
    arm_maps: Dict[str, np.ndarray],
    lab_q: np.ndarray,
    obs_q_ids: pd.Index,
    holdout_idx: np.ndarray,
    roots: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    return_bootstrap: bool = False,
) -> pd.DataFrame | Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate TMA CRC tumor vs normal classification at cell, cell_Q, and core levels with patient/core bootstraps."""
    core_map = load_tma_core_metadata()

    def _cell_cores(assay: str, target_ids: pd.Index) -> np.ndarray:
        path = find_path([f"scen1_cvt1crc_lite/{assay}_sub.h5ad", f"cvt1crc_{assay}_sub.h5ad"], roots=roots)
        if path is None:
            raise FileNotFoundError(f"Missing tTMA1 {assay}_sub.h5ad")
        with h5py.File(path, "r") as f:
            obs_g = f["obs"]
            idx_k = obs_g.attrs.get("_index", "_index")
            if isinstance(idx_k, (bytes, np.bytes_)):
                idx_k = idx_k.decode()
            cids = decode_h5_strings(obs_g[idx_k][()])
            col = "core" if "core" in obs_g else "section"
            vals = [_normalize_core_key(v) for v in read_h5_column(obs_g, col)]
        pos = pd.Index(cids).get_indexer(target_ids.astype(str))
        return np.asarray([vals[p] for p in pos], dtype=object)

    core_ref = _cell_cores("xenium", obs_ref_ids)
    core_q = _cell_cores("merscope", obs_q_ids)
    matched_cores = sorted((set(core_ref) & set(core_q)) - {None})

    ref_status = np.asarray([core_map[c]["status"] for c in core_ref], dtype=np.int64)
    q_status = np.asarray([core_map[c]["status"] for c in core_q], dtype=np.int64)
    q_patient = np.asarray([core_map[c]["patient_id"] for c in core_q], dtype=object)

    q_all = np.flatnonzero(np.isin(core_q, matched_cores))
    is_epi_q = np.char.lower(np.asarray(lab_q, dtype=str)) == "epithelial"
    is_epi_ref = np.char.lower(np.asarray(lab_ref, dtype=str)) == "epithelial"
    ref_match = np.isin(core_ref, matched_cores)

    primary_scope = "epithelial_primary"
    scopes = {
        primary_scope: (is_epi_ref & ref_match, q_all[is_epi_q[q_all]]),
        "all_cells_secondary": (ref_match, q_all),
    }

    rows: List[Dict[str, Any]] = []
    bootstrap: Dict[str, Any] = {}
    query_probs: Dict[str, Dict[str, List[np.ndarray]]] = {}

    for scope_idx, (scope, (ref_mask, eval_idx)) in enumerate(scopes.items()):
        clf = make_reference_classifiers(Fx_ref[ref_mask], ref_status[ref_mask])
        y_query = q_status[eval_idx]
        q_mask = np.isin(eval_idx, holdout_idx)
        y_query_q = y_query[q_mask]
        q_estimable = np.unique(y_query_q).size == 2

        probs_by_arm: Dict[str, List[np.ndarray]] = {}
        for arm, val in arm_maps.items():
            seed_maps = val if isinstance(val, (list, tuple)) else [val]
            arm_probs = []
            for seed, Fm in enumerate(seed_maps):
                prob, _ = predict_reference_classifiers(clf, Fm[eval_idx], need_knn=False)["lr"]
                arm_probs.append(np.asarray(prob, dtype=np.float64))
                r_cell = tma_binary_metrics(y_query, prob)
                rows.append({
                    "scope": scope, "level": "cell", "arm": arm, "seed": seed,
                    "n_eval": int(len(y_query)), "n_positive": int(y_query.sum()),
                    **{k: round(r_cell[k], 4) for k in ("auroc", "auprc", "f1", "bacc")},
                })
                r_q = tma_binary_metrics(y_query_q, prob[q_mask])
                rows.append({
                    "scope": scope, "level": "cell_Q", "arm": arm, "seed": seed,
                    "n_eval": int(len(y_query_q)), "n_positive": int(y_query_q.sum()),
                    **{k: round(r_q[k], 4) if np.isfinite(r_q[k]) else np.nan for k in ("auroc", "auprc", "f1", "bacc")},
                })
            probs_by_arm[arm] = arm_probs

        query_probs[scope] = probs_by_arm
        if n_boot > 0:
            bootstrap[scope] = {
                "cell": {
                    "patient": tma_group_bootstrap(y_query, q_patient[eval_idx], probs_by_arm, n_boot, 100 + scope_idx),
                    "core": tma_group_bootstrap(y_query, core_q[eval_idx], probs_by_arm, n_boot, 200 + scope_idx),
                },
                "cell_Q": None,
            }
            if q_estimable:
                qp = {a: [p[q_mask] for p in sp_list] for a, sp_list in probs_by_arm.items()}
                bootstrap[scope]["cell_Q"] = {
                    "patient": tma_group_bootstrap(y_query_q, q_patient[eval_idx[q_mask]], qp, n_boot, 500 + scope_idx),
                    "core": tma_group_bootstrap(y_query_q, core_q[eval_idx[q_mask]], qp, n_boot, 600 + scope_idx),
                }

    # Core-level evaluation on primary scope (mean predicted probability per core)
    prim_idx = scopes[primary_scope][1]
    core_eval_ids = sorted(set(core_q[prim_idx]))
    n_seeds = max(len(v) for v in query_probs[primary_scope].values())
    core_y_list, core_pat_list = [], []
    core_prob_by_arm: Dict[str, List[List[float]]] = {a: [[] for _ in range(len(query_probs[primary_scope][a]))] for a in query_probs[primary_scope]}
    for cid in core_eval_ids:
        crows = np.flatnonzero(core_q[prim_idx] == cid)
        core_y_list.append(int(np.unique(q_status[prim_idx[crows]])[0]))
        core_pat_list.append(str(np.unique(q_patient[prim_idx[crows]])[0]))
        for arm, sp_list in query_probs[primary_scope].items():
            for sd, prob in enumerate(sp_list):
                core_prob_by_arm[arm][sd].append(float(prob[crows].mean()))

    core_y = np.asarray(core_y_list, dtype=np.int64)
    core_pat = np.asarray(core_pat_list, dtype=str)
    core_probs_arr = {a: [np.asarray(p, dtype=np.float64) for p in sl] for a, sl in core_prob_by_arm.items()}
    for arm, sp_list in core_probs_arr.items():
        for sd, prob in enumerate(sp_list):
            r_core = tma_binary_metrics(core_y, prob)
            rows.append({
                "scope": primary_scope, "level": "core", "arm": arm, "seed": sd,
                "n_eval": int(len(core_y)), "n_positive": int(core_y.sum()),
                **{k: round(r_core[k], 4) if np.isfinite(r_core[k]) else np.nan for k in ("auroc", "auprc", "f1", "bacc")},
            })
    if n_boot > 0:
        bootstrap[primary_scope]["core"] = {
            "patient": tma_group_bootstrap(core_y, core_pat, core_probs_arr, n_boot, 300),
            "core": tma_group_bootstrap(core_y, np.asarray(core_eval_ids, dtype=str), core_probs_arr, n_boot, 400),
        }

    df = pd.DataFrame(rows)
    return (df, bootstrap) if return_bootstrap else df


def summarize_tier2a_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize Tier 2a across the 12 SPATCH pairs by classifier and arm (Table S22)."""
    t2a = df[df["task"] == "tier2a_proxy"]
    if t2a.empty:
        return pd.DataFrame()
    cols = [c for c in ("auroc", "auprc", "f1", "bacc", "cell_iou", "grid_dice_100", "grid_iou_100") if c in t2a.columns]
    return t2a.groupby(["classifier", "arm"])[cols].agg(["mean", "median", "std"]).round(4).reset_index()
