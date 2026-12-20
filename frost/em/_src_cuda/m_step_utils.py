"""
M-step utilities for learning feature transformations.
"""

import logging
from typing import List, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

XY_SOURCE = None     # toa do khong gian cua TOAN BO te bao nguon, cung thu tu voi features_source_all
XY_TARGET = None     # toa do khong gian cua TOAN BO te bao dich, cung thu tu voi features_target_all
CHI_SO_NGUON_GOP = None   # chi so NGUON toan cuc cua cac hang trong source_features_aggregated
CE_LO = None         # vong 73: [(hang_dau, n_hang, chi_so_dich_toan_cuc, hang_Pi)] cho M-step CE
CE_THONG_KE = None   # vong 73: chan doan lan M-step CE cuoi (tau, entropy) -> run52 ghi vao TIMING


def _tron_dich_theo_khong_gian(src_glob_idx, Y, tgt_glob_idx=None):
    """Lam tron dac trung DICH (muc tieu hoi quy cua M-step) theo lan can KHONG GIAN cua te bao NGUON.

    Vi sao dung o day: M-step lay `features_target[argmax_j T_ij]` -- gan CUNG. Nhieu cua argmax
    doc lap giua cac te bao, con dac trung dich THAT bien doi tron theo khong gian, nen trung binh
    hoa theo lan can khong gian la giam phuong sai dung vao nguon nhieu do.

    Day la toan tu tren HANG (te bao), khong phai tren COT (dac trung) -- da do duoc rang CORAL
    hap thu moi bo loc cot (nen mot chieu di 10 lan chi doi 0.0022 sau khi khop quay) nhung KHONG
    hap thu bo loc hang (lam tron alpha=0.3 lech 0.2827, phep quay khong rut di duoc gi).

    Khac lam tron HAU KY o cho co PHAN HOI: no doi MO HINH hoc duoc, mo hinh do ap cho MOI te bao
    ke ca te bao khong duoc chon, roi E-step vong sau dan Pi lai tu do. Lam tron hau ky khong lam
    duoc dieu nay.

    alpha=0 -> tra ve Y NGUYEN VEN (co tu kiem so hoc).
    """
    try:
        alpha = float(os.environ.get("USHER_ALPHA_M", 0.0))
    except ValueError:
        alpha = 0.0
    # Do thi lay toa do o DAU: "src" = lan can cua te bao NGUON; "tgt" = lan can, TRONG KHONG GIAN
    # DICH, cua chinh te bao dich da duoc argmax chon. Ban "tgt" khong gia dinh nguon tron: nhieu
    # nam o cho argmax chon NHAM te bao dich, nen trung binh hoa quanh te bao duoc chon la giam
    # dung nhieu do. Toa do dich cung la thu duy nhat trong ca pipeline TU dang ky voi chinh no.
    cach = os.environ.get("USHER_GRAPH_M", "src").strip().lower()
    xy_goc = XY_SOURCE if cach == "src" else XY_TARGET
    idx_goc = src_glob_idx if cach == "src" else tgt_glob_idx
    if alpha <= 0 or xy_goc is None or idx_goc is None or len(Y) < 3:
        return Y
    try:
        from sklearn.neighbors import NearestNeighbors
        k = int(os.environ.get("USHER_K_M", 15))
        r_max = float(os.environ.get("USHER_RMAX_M", 100.0))
        xy = np.asarray(xy_goc, np.float64)[np.asarray(idx_goc)]
        if xy.shape[0] != Y.shape[0]:
            logging.warning("tron M-step: xy %s vs Y %s -> bo qua", xy.shape, tuple(Y.shape))
            return Y
        k_eff = min(k, len(xy) - 1)
        d, idx = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=4).fit(xy).kneighbors(xy)
        d, idx = d[:, 1:], idx[:, 1:]
        ok = d <= r_max                          # CAT canh dai: bat buoc, te bao hai tile cach 500um
        dev = Y.device
        I = torch.as_tensor(idx, device=dev, dtype=torch.long)
        M = torch.as_tensor(ok, device=dev, dtype=Y.dtype)
        dem = M.sum(1, keepdim=True)
        tb = (Y[I] * M[:, :, None]).sum(1) / dem.clamp(min=1.0)
        co = (dem.squeeze(1) > 0)[:, None].to(Y.dtype)   # te bao co lap: giu nguyen
        a = alpha * co
        logging.info("tron M-step: do thi=%s alpha=%.3g k=%d r_max=%.0f | canh bi cat %.3f | co lap %d",
                     cach, alpha, k_eff, r_max, 1.0 - float(ok.mean()), int((dem == 0).sum()))
        return (1.0 - a) * Y + a * tb
    except Exception as e:
        logging.warning("tron M-step: loi %r -> bo qua", e)
        return Y


def compute_feature_scaler(
    features_target: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    feature_mean = features_target.mean(dim=0, keepdim=True)
    feature_std = features_target.std(dim=0, keepdim=True)
    feature_std = torch.clamp(feature_std, min=1e-6)
    logging.info(f"  [Feature Scaler] Computed from target:")
    logging.info(f"    Mean per feature: min={feature_mean.min():.6f}, max={feature_mean.max():.6f}, avg={feature_mean.mean():.6f}")
    logging.info(f"    Std per feature: min={feature_std.min():.6f}, max={feature_std.max():.6f}, avg={feature_std.mean():.6f}")
    return feature_mean, feature_std

def standardize_features(
    features: torch.Tensor,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor
) -> torch.Tensor:
    return (features - feature_mean) / feature_std

def unstandardize_features(
    features_standardized: torch.Tensor,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor
) -> torch.Tensor:
    return features_standardized * feature_std + feature_mean

def select_focused_cells(
    T: torch.Tensor,
    entropy_percentile: float = 30.0,
    confidence_percentile: float = 70.0
) -> Tuple[torch.Tensor, Dict]:
    n_source, n_target = T.shape
    T_safe = T.clamp(min=1e-10)
    entropy = -(T * torch.log(T_safe)).sum(dim=1)
    max_probs = T.max(dim=1)[0]
    entropy_threshold = torch.quantile(entropy, entropy_percentile / 100.0)
    confidence_threshold = torch.quantile(max_probs, confidence_percentile / 100.0)
    low_entropy_mask = entropy <= entropy_threshold
    high_confidence_mask = max_probs >= confidence_threshold
    focused_mask = low_entropy_mask & high_confidence_mask
    n_focused = focused_mask.sum().item()
    n_total = len(focused_mask)
    stats = {
        'n_focused': n_focused,
        'n_total': n_total,
        'pct_focused': 100 * n_focused / n_total if n_total > 0 else 0.0,
        'entropy_threshold': entropy_threshold.item(),
        'confidence_threshold': confidence_threshold.item(),
        'avg_entropy': entropy[focused_mask].mean().item() if n_focused > 0 else 0.0,
        'avg_confidence': max_probs[focused_mask].mean().item() if n_focused > 0 else 0.0
    }
    return focused_mask, stats

def aggregate_training_data_from_batches(
    batch_results: List[Dict],
    features_source_all: torch.Tensor,
    features_target_all: torch.Tensor,
    entropy_percentile: float = 30.0,
    confidence_percentile: float = 70.0
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    all_source_features = []
    all_target_features = []
    all_source_global = []        # chi so NGUON toan cuc, cung thu tu -> de lam tron theo khong gian
    all_target_global = []        # chi so DICH da duoc argmax chon, cung thu tu
    total_focused = 0
    total_cells = 0
    batch_stats = []
    # vong 73: che do CE can HANG Pi cua chinh cac te bao focused, KHONG chi argmax.
    import os as _os
    global CE_LO
    CE_LO = [] if (_os.environ.get("USHER_CE_CACH", "") or "").strip() else None

    for batch_idx, result in enumerate(batch_results):
        T = result['T']
        source_indices = result['source_indices']
        target_indices = result['target_indices']

        focused_mask = result.get('focused_mask', None)
        if focused_mask is not None:
            n_focused = focused_mask.sum().item()
            n_total = len(focused_mask)
            stats = {'n_focused': n_focused, 'n_total': n_total, 'pct_focused': 100 * n_focused / n_total if n_total > 0 else 0.0, 'precomputed': True}
        else:
            focused_mask, stats = select_focused_cells(T, entropy_percentile, confidence_percentile)
            stats['precomputed'] = False
            n_focused = focused_mask.sum().item()

        if n_focused == 0:
            batch_stats.append(stats)
            continue

        focused_local_indices = torch.where(focused_mask)[0]
        focused_global_indices = source_indices[focused_local_indices.cpu().numpy()]

        device = features_source_all.device
        focused_global_idx_tensor = torch.from_numpy(focused_global_indices).long().to(device)
        source_features_batch = features_source_all[focused_global_idx_tensor]

        best_targets_local = T.argmax(dim=1)[focused_mask]
        best_targets_global = target_indices[best_targets_local.cpu().numpy()]

        best_targets_global_tensor = torch.from_numpy(best_targets_global).long().to(device)
        target_features_batch = features_target_all[best_targets_global_tensor]

        all_source_features.append(source_features_batch)
        all_target_features.append(target_features_batch)
        all_source_global.append(np.asarray(focused_global_indices).reshape(-1))
        all_target_global.append(np.asarray(best_targets_global).reshape(-1))
        if CE_LO is not None:   # (hang dau trong tap gop, so hang, dich toan cuc cua lo, hang Pi)
            CE_LO.append((int(total_focused), int(n_focused),
                          np.asarray(target_indices).reshape(-1).copy(),
                          # vong 79: plan MEM (truoc Hungarian). Vong 73 lay nham T 0/1 sau Hungarian.
                          (result.get('T_mem') if result.get('T_mem') is not None else T)
                          [focused_mask].detach().float()))

        total_focused += n_focused
        total_cells += T.shape[0]
        batch_stats.append(stats)

    if len(all_source_features) == 0:
        raise ValueError("No focused cells found in any batch! Cannot train model.")

    source_features_aggregated = torch.cat(all_source_features, dim=0)
    target_features_aggregated = torch.cat(all_target_features, dim=0)
    # Ghi lai chi so NGUON toan cuc cua tung HANG da gop, de M-step biet hang nao thuoc vi moi
    # truong nao. Khong doi chu ky ham (run_usher chi unpack 3 gia tri) nen dung bien MODULE.
    global CHI_SO_NGUON_GOP
    CHI_SO_NGUON_GOP = (np.concatenate(all_source_global).reshape(-1)
                        if all_source_global else None)
    target_features_aggregated = _tron_dich_theo_khong_gian(
        np.concatenate(all_source_global) if all_source_global else None,
        target_features_aggregated,
        np.concatenate(all_target_global) if all_target_global else None)

    aggregation_stats = {
        'total_focused': total_focused,
        'total_cells': total_cells,
        'pct_focused': 100 * total_focused / total_cells if total_cells > 0 else 0.0,
        'n_batches_used': len(all_source_features),
        'n_batches_total': len(batch_results),
        'batch_stats': batch_stats
    }
    return source_features_aggregated, target_features_aggregated, aggregation_stats


# ============================ vong 73: M-step CROSS-ENTROPY theo plan OT ============================
# Duong goc hoi quy moi te bao nguon ve DUNG MOT dich `argmax_v Pi(u,v)`. Vong 62 do duoc Pi rat
# phang (exp(H) ~ 1900-2600 lang gieng hieu dung tren ~4300 dich/lo) -> argmax gan nhu mot mau ngau
# nhien. CE dung CA HANG: L_u = -sum_v Pi(u,v) log softmax_v(-||z_u - y_v||^2 / tau).
# Voi chi phi binh phuong, ||z||^2 trieu tieu -> L_u = -2 z.ybar_Pi + tau*lse((2 z.y_v - ||y_v||^2)/tau)
# + hang so: LOI theo z, cuc tieu khi E_q[y] = ybar_Pi (khop mo-men cua phep gan mem voi tam Pi).
# Khac MSE ve tam (z = ybar_Pi, bi CO ve giua khi Pi phang): CE DAY z ra de phan phoi mem co tam
# dung bang ybar_Pi -> "hoi quy tam khong co".
# tau KHONG quet: chon theo LUAT dat truoc -- entropy trung binh cua softmax(-D/tau) tren Theta luc
# vao M-step BANG entropy trung binh cua hang Pi that. Nhan (tau/d) dua CE ve thang MSE da chuan hoa
# de lambda_var / lambda_id giu nguyen nghia.
# Doi chung: `cer` hoan vi hang Pi giua te bao nguon CUNG lo (giu phan phoi, pha tuong ung);
# `ceu` Pi dong deu (chi con keo ve phan phoi tham chieu). Ca hai dung tau tu Pi THAT.

def _ce_D(Z, Y):
    """||z - y||^2 du toan, khong qua sqrt (cdist co gradient NaN tai 0)."""
    return ((Z * Z).sum(1, keepdim=True) - 2.0 * Z @ Y.T + (Y * Y).sum(1)[None, :]).clamp(min=0.0)


def _ce_H(Q):
    return -(Q * torch.log(Q.clamp(min=1e-30))).sum(1)


def _ce_tau(D, H_muc, n_lap=50):
    """tau sao cho entropy TB cua softmax(-D/tau) = H_muc. Entropy tang don dieu theo tau."""
    med = float(D.median().clamp(min=1e-12))
    lo_, hi_ = np.log(med * 1e-4), np.log(med * 1e4)
    def H_of(lt):
        return float(_ce_H(torch.softmax(-D / float(np.exp(lt)), dim=1)).mean())
    if H_of(hi_) <= H_muc:
        return float(np.exp(hi_)), "tran"
    if H_of(lo_) >= H_muc:
        return float(np.exp(lo_)), "san"
    for _ in range(n_lap):
        mid = 0.5 * (lo_ + hi_)
        if H_of(mid) < H_muc:
            lo_ = mid
        else:
            hi_ = mid
    return float(np.exp(0.5 * (lo_ + hi_))), "khop"


def _ce_chuan_bi(cach, model, Xs, Ft_all, mu, sd, metric):
    global CE_THONG_KE
    import os as _os
    if cach not in ("ce", "cer", "ceu"):
        raise ValueError(f"USHER_CE_CACH={cach!r}: chi nhan ce / cer / ceu")
    if metric != "euclidean" or mu is None or Ft_all is None:
        raise ValueError("CE M-step chi cai cho metric euclidean co features_target_all "
                         "(thang do = MSE da chuan hoa)")
    if float(_os.environ.get("USHER_ALPHA_M", 0) or 0) > 0:
        raise ValueError("CE M-step: USHER_ALPHA_M > 0 lam tron DICH ARGMAX, CE khong dung dich "
                         "do -> hai can thiep chong nhau. Tat ALPHA_M.")
    if not CE_LO:
        raise ValueError("CE M-step: CE_LO rong -> aggregate KHONG ghi hang Pi. USHER_CE_CACH phai "
                         "dat TRUOC aggregate_training_data_from_batches.")
    n_tong = sum(n for _, n, _, _ in CE_LO)
    if n_tong != Xs.shape[0]:
        raise ValueError(f"CE M-step: {n_tong} hang Pi != {Xs.shape[0]} hang M-step -> lech thu tu")
    rs = np.random.RandomState(0)
    dev = Xs.device
    with torch.no_grad():
        Z0 = model(Xs).detach()
    lo, tk = [], []
    for a, n, tgt_g, P in CE_LO:
        idx = torch.as_tensor(tgt_g, device=Ft_all.device, dtype=torch.long)
        Yb = standardize_features(Ft_all[idx].float(), mu, sd).to(dev)
        P = P.to(dev).float()
        P = P / P.sum(1, keepdim=True).clamp(min=1e-30)
        H_muc = float(_ce_H(P).mean())
        with torch.no_grad():
            tau, che = _ce_tau(_ce_D(Z0[a:a + n], Yb), H_muc)
        if cach == "cer":
            P = P[torch.as_tensor(rs.permutation(n), device=dev, dtype=torch.long)]
        elif cach == "ceu":
            P = torch.full_like(P, 1.0 / P.shape[1])
        lo.append((a, n, Yb, P, tau))
        tk.append({"n": int(n), "m": int(Yb.shape[0]), "tau": round(tau, 4), "tau_che": che,
                   "H_Pi": round(H_muc, 4), "expH_Pi": round(float(np.exp(H_muc)), 1)})
    CE_THONG_KE = {"cach": cach, "lo": tk}
    logging.info("  [M-step] CE cach=%s | %d lo | tau=%s | exp(H_Pi)=%s", cach, len(lo),
                 [t["tau"] for t in tk], [t["expH_Pi"] for t in tk])
    return lo


def _ce_loss(lo, Z):
    d = Z.shape[1]
    tong, N = 0.0, 0
    for a, n, Yb, P, tau in lo:
        Db = _ce_D(Z[a:a + n], Yb)
        ce = (P * Db).sum(1) / tau + torch.logsumexp(-Db / tau, dim=1)
        tong = tong + (tau / d) * ce.sum()
        N += n
    return tong / max(N, 1)


def _ce_ket_thuc(lo, model, Xs):
    """Entropy phep gan mem cua Theta SAU M-step, de doc co che (so voi H_Pi)."""
    if CE_THONG_KE is None:
        return
    with torch.no_grad():
        Z = model(Xs)
        for t, (a, n, Yb, P, tau) in zip(CE_THONG_KE["lo"], lo):
            _h = float(_ce_H(torch.softmax(-_ce_D(Z[a:a + n], Yb) / tau, dim=1)).mean())
            t["expH_Theta_cuoi"] = round(float(np.exp(_h)), 1)   # vong 79: float() TRUOC np.exp (tensor CUDA)

def train_global_model(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    source_features: torch.Tensor,
    target_features: torch.Tensor,
    steps_per_iter: int,
    lambda_cross: float,
    lambda_var: float,
    metric: str,
    device: torch.device,
    features_target_all: Optional[torch.Tensor] = None
) -> List[float]:
    """
    Train global transformation model (Đã gỡ bỏ hoàn toàn Entropy).
    """
    model.train()
    torch.set_grad_enabled(True)

    step_losses = []

    # ===== FEATURE STANDARDIZATION =====
    feature_mean = None
    feature_std = None
    if metric == 'euclidean':
        if features_target_all is not None:
            feature_mean, feature_std = compute_feature_scaler(features_target_all)
        else:
            feature_mean, feature_std = compute_feature_scaler(target_features)

        source_features = standardize_features(source_features, feature_mean, feature_std)
        target_features = standardize_features(target_features, feature_mean, feature_std)

    # ===== MoE theo vi moi truong: dat gate cho DUNG cac hang da gop =====
    # `source_features` o day la tap te bao "focused" da gop, khong phai toan bo T. Nen phai anh
    # xa qua CHI_SO_NGUON_GOP; lay sai thu tu la mot loi IM LANG (moi te bao nhan expert cua te
    # bao khac) nen co kiem do dai ngay duoi.
    import os as _os, model_utils as _MU      # `import os` CUC BO: them o cap module se dung neo
    lam_moe = lam_gn = lam_nc = 0.0            # cua patch-8 trong build22.PATCHES
    # ---- vong 63: KENH NICHE vao dau vao cua Theta ----------------------------------------
    # Dat TUONG MINH ma tran niche cho DUNG cac hang cua M-step. Day la cho `moe`/`gn` da sai:
    # chung chi dua vao khop DO DAI, ma luc suy dien model duoc ap cho TOAN BO te bao nguon
    # (45120) chu khong phai n_T (22394) -> gate truot -> co che khong vao map luu ra.
    if getattr(model, "nc_k", 0):
        try:
            lam_nc = float(_os.environ.get("USHER_NC_LAM", "0.0") or 0.0)
        except ValueError:
            lam_nc = 0.0
        V = getattr(_MU, "NC_MAT_T", None)
        if V is not None and CHI_SO_NGUON_GOP is not None \
                and len(CHI_SO_NGUON_GOP) == source_features.shape[0]:
            model.dat_niche(np.asarray(V, np.float32)[CHI_SO_NGUON_GOP])
        else:
            model.dat_niche(None)
            logging.warning("nc: khong anh xa duoc niche cho M-step (V=%s, chi_so=%s, hang=%d)"
                            " -> huan luyen KHONG co kenh niche",
                            V is not None,
                            None if CHI_SO_NGUON_GOP is None else len(CHI_SO_NGUON_GOP),
                            source_features.shape[0])
    if getattr(model, "gn_K", 0):
        # `gn` dung CHUNG duong ong cong voi MoE -- do la ly do nhanh nay re: cho de sai nhat
        # (anh xa nhan niche sang thu tu hang cua M-step qua CHI_SO_NGUON_GOP) da duoc dung va
        # kiem o vong MoE. Chi khac: he so la mot VO HUONG moi niche thay vi phan du hang thap.
        try:
            lam_gn = float(_os.environ.get("USHER_GN_LAM", "0.0") or 0.0)
        except ValueError:
            lam_gn = 0.0
    if getattr(model, "moe_K", 0) or getattr(model, "gn_K", 0):
        if getattr(model, "moe_K", 0):
            try:
                lam_moe = float(_os.environ.get("USHER_MOE_LAM", "0.0") or 0.0)
            except ValueError:
                lam_moe = 0.0
        if _MU.MOE_NHOM_T is not None and CHI_SO_NGUON_GOP is not None \
                and len(CHI_SO_NGUON_GOP) == source_features.shape[0]:
            model.dat_cong(np.asarray(_MU.MOE_NHOM_T).reshape(-1)[CHI_SO_NGUON_GOP])
        else:
            model.dat_cong(None)
            logging.warning("MoE/gn: khong anh xa duoc gate cho M-step (nhom=%s, chi_so=%s, hang=%d)"
                            " -> huan luyen expert KHONG co gate",
                            _MU.MOE_NHOM_T is not None,
                            None if CHI_SO_NGUON_GOP is None else len(CHI_SO_NGUON_GOP),
                            source_features.shape[0])

    # ---- vong 62: TRONG SO HANG tu do phan tan cua Pi(u,.) ---------------------------------
    # gamma = 0 -> w == 1 -> TRUNG TUNG BIT voi duong goc. w duoc chuan hoa ve trung binh 1 nen
    # THANG DO cua loss khong doi -> toc do hoc hieu dung khong doi (neu khong thi so sanh bi lan
    # voi mot buoc hoc khac). Kep w vao [1/PT_KEP, PT_KEP] de mot s_u be ti khong chiem het loss.
    w_hang = None
    try:
        import e_step_utils as _EU
        _pt_cach = (_os.environ.get("USHER_PT_CACH", "") or "").strip()
        _pt_gamma = float(_os.environ.get("USHER_PT_GAMMA", "0") or 0)
        _pt_kep = float(_os.environ.get("USHER_PT_KEP", "5") or 5)
    except Exception:
        _pt_cach, _pt_gamma, _pt_kep = "", 0.0, 5.0
    if _pt_cach and _pt_gamma != 0:
        sv = _EU.pt_lay()
        if sv is None or CHI_SO_NGUON_GOP is None \
                or len(CHI_SO_NGUON_GOP) != source_features.shape[0]:
            logging.warning("trong so pt: khong anh xa duoc (s=%s, chi_so=%s, hang=%d) -> KHONG "
                            "danh trong so", sv is not None,
                            None if CHI_SO_NGUON_GOP is None else len(CHI_SO_NGUON_GOP),
                            source_features.shape[0])
        else:
            sr = np.asarray(sv)[CHI_SO_NGUON_GOP]
            ok = np.isfinite(sr) & (sr > 0)
            if ok.sum() < 0.5 * len(sr):
                logging.warning("trong so pt: chi %d/%d hang co s huu han -> KHONG danh trong so",
                                int(ok.sum()), len(sr))
            else:
                med = float(np.median(sr[ok]))
                w = np.where(ok, (med / np.maximum(sr, 1e-12)) ** _pt_gamma, 1.0)
                w = np.clip(w, 1.0 / _pt_kep, _pt_kep)
                if _pt_cach == "dao":                 # null: giu NGUYEN phan phoi, gan sai cho
                    w = w[np.random.RandomState(0).permutation(len(w))]
                w = w / max(float(w.mean()), 1e-12)
                w_hang = torch.as_tensor(w, dtype=torch.float32,
                                         device=source_features.device).reshape(-1, 1)
                logging.info("  [M-step] trong so pt cach=%s gamma=%.3g: w min/med/max = "
                             "%.3f/%.3f/%.3f tren %d hang",
                             _pt_cach, _pt_gamma, float(w.min()), float(np.median(w)),
                             float(w.max()), len(w))

    # ---- vong 73: CE theo plan OT (USHER_CE_CACH rong -> duong goc, TRUNG TUNG BIT) ----
    ce_lo = None
    _ce_cach = (_os.environ.get("USHER_CE_CACH", "") or "").strip()
    if _ce_cach:
        if w_hang is not None:
            raise ValueError("CE M-step khong ghep voi trong so pt (USHER_PT_*): hai can thiep chong nhau")
        ce_lo = _ce_chuan_bi(_ce_cach, model, source_features, features_target_all,
                             feature_mean, feature_std, metric)
    logging.info("  [M-step] Chạy Adam Optimizer...")
    for step in range(steps_per_iter):
        if hasattr(model, 'update_temperature'):
            model.update_temperature(current_step=step, max_steps=steps_per_iter)
        optimizer.zero_grad()

        # Forward pass
        source_transformed = model(source_features)
        
        # ===== Loss 1: Cross-domain alignment =====
        if metric == 'cosine':
            source_norm = F.normalize(source_transformed, p=2, dim=1)
            target_norm = F.normalize(target_features, p=2, dim=1)
            _ct = 1.0 - (source_norm * target_norm).sum(dim=1)
            loss_cross = _ct.mean() if w_hang is None else (w_hang.reshape(-1) * _ct).mean()
        else:
            if ce_lo is not None:
                loss_cross = _ce_loss(ce_lo, source_transformed)
            elif w_hang is None:
                loss_cross = F.mse_loss(source_transformed, target_features)
            else:
                loss_cross = (w_hang * (source_transformed - target_features) ** 2).mean()
        
        # ===== Loss 2: Variance preservation =====
        loss_var = (source_transformed.std(dim=0) - target_features.std(dim=0)).abs().mean()

        # ===== Combined loss =====
        loss = lambda_cross * loss_cross + lambda_var * loss_var
        if lam_moe > 0:
            loss = loss + lam_moe * model.phat_moe()   # co lai expert; lam -> inf <=> affine toan cuc
        if lam_gn > 0:
            loss = loss + lam_gn * model.phat_gn()     # co he so ve 1; lam -> inf <=> affine toan cuc
        if lam_nc > 0:
            loss = loss + lam_nc * model.phat_nc()     # co W_nc ve 0; lam -> inf <=> khong co kenh

        if not torch.isfinite(loss):
            logging.error(f"Non-finite loss at step {step}: loss={loss.item()}")
            break

        loss.backward()
        optimizer.step()

        step_losses.append(loss.item())

        if (step + 1) % 10 == 0 or step == 0:
            logging.info(f"  Step {step+1}/{steps_per_iter}: loss={loss.item():.6f} (cross={loss_cross.item():.4f}, var={loss_var.item():.4f})")

    if ce_lo is not None:
        _ce_ket_thuc(ce_lo, model, source_features)
    if step_losses:
        logging.info(f"M-step completed: {len(step_losses)} steps, avg loss = {np.mean(step_losses):.6f}")

    return step_losses, feature_mean, feature_std

def apply_transfer_method(
    batch_results: List[Dict],
    features_target_all: torch.Tensor,
    n_source_total: int,
    device: torch.device
) -> torch.Tensor:
    n_target = features_target_all.shape[0]
    T_full = torch.zeros(n_source_total, n_target, device=device, dtype=torch.float32)

    for result in batch_results:
        T = result['T']
        source_indices = result['source_indices']
        target_indices = result['target_indices']

        source_idx_tensor = torch.from_numpy(source_indices).long().to(device)
        target_idx_tensor = torch.from_numpy(target_indices).long().to(device)

        T_full[source_idx_tensor[:, None], target_idx_tensor] = T

    features_source_transformed = T_full @ features_target_all

    nnz = (T_full > 1e-6).sum().item()
    nnz_pct = 100 * nnz / T_full.numel()
    logging.info(f"Transfer method: T_full nnz = {nnz}/{T_full.numel()} ({nnz_pct:.2f}%)")
    logging.info(f"Transfer method: Transformed {n_source_total} source cells")

    return features_source_transformed