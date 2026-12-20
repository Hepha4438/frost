"""aux_spatial.py — Aux không gian kiểu bài báo USHER (RESEARCH_CONTEXT U9: khoảng cách toạ độ sau đăng ký affine)
cho FGW (vòng 18, mục 4). Giống `struct_cache.py` về hình thức: module-level state + `reset()` để USHER-ST không
biết gì về nó khi beta = 0 (hành vi y hệt code gốc).

Trộn thêm số hạng khoảng cách không gian vào M_aux đã chuẩn hoá ([0,1]), ngay sau dòng chuẩn hoá gốc trong
`compute_transport_fgw` (và `compute_transport_ot`/Sinkhorn nếu cùng đoạn code — không dùng thực tế vì
`e_step_method` luôn là "fgw" trong mọi cấu hình của dự án; ở đó gọi `combine(M_aux, None, None)` — vô hại, trả
nguyên M_aux).

reset(beta, sigma, xy_src, xy_tgt): xy_src/xy_tgt là toạ độ (µm, ĐÃ ĐĂNG KÝ vào hệ Xenium) theo ĐÚNG thứ tự tế bào
mà align_features_fgw dùng — xy_src theo thứ tự Fs[T], xy_tgt theo thứ tự Fx[tgt] (giống F_SRC/F_TGT của
struct_cache MODE="custom"). beta = 0 -> combine() trả nguyên M_aux.
combine(M_aux, src_idx, tgt_idx): d = khoảng cách Euclid (µm) giữa toạ độ đã đăng ký của batch hiện tại;
M_sp = 1 − exp(−d²/(2σ²)) ∈ [0, 1) (không phạt vô hạn khi rất xa, khác cdist thô của M_aux); trả
(M_aux + beta · M_sp) / (1 + beta).
"""
import numpy as np

BETA = 0.0
SIGMA = 100.0
XY_SRC = None   # (n_T, 2) µm, đã đăng ký vào hệ Xenium, cùng thứ tự Fs[T]
XY_TGT = None   # (n_tgt, 2) µm, cùng thứ tự Fx[tgt]


def reset(beta=0.0, sigma=100.0, xy_src=None, xy_tgt=None):
    global BETA, SIGMA, XY_SRC, XY_TGT
    BETA, SIGMA, XY_SRC, XY_TGT = beta, sigma, xy_src, xy_tgt


def combine(M_aux, src_idx, tgt_idx):
    if BETA <= 0 or src_idx is None or tgt_idx is None or XY_SRC is None or XY_TGT is None:
        return M_aux
    import torch
    xs = torch.from_numpy(np.asarray(XY_SRC[np.asarray(src_idx)], np.float32)).to(M_aux.device)
    xt = torch.from_numpy(np.asarray(XY_TGT[np.asarray(tgt_idx)], np.float32)).to(M_aux.device)
    d = torch.cdist(xs, xt, p=2)
    M_sp = 1.0 - torch.exp(-(d ** 2) / (2 * SIGMA ** 2))
    return (M_aux + BETA * M_sp) / (1.0 + BETA)
