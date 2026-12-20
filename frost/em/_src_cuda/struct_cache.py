"""Bộ nhớ đệm ma trận cấu trúc cho E-step FGW của USHER (dùng với stratified_pairing_fix=True: các batch CỐ ĐỊNH qua các vòng).

Trong code (cả bản gốc lẫn bản CUDA của bạn), compute_transport_fgw gọi compute_knn_graph_distance HAI lần cho MỖI batch ở
MỖI vòng EM:
  * C2 (target): target không bao giờ bị biến đổi và batch cố định  -> C2 của một batch GIỐNG HỆT nhau ở mọi vòng
                 -> chỉ cần tính MỘT lần cho mỗi batch. Vì chỉ tính một lần, dùng geodesic CHÍNH XÁC (BFS) thay cho landmark.
  * C1 (source): tính trên source ĐÃ biến đổi f(x) -> đổi theo từng vòng -> vẫn phải tính lại (giữ nguyên landmark của bạn).
    Chế độ 'both' (ablation): tính C1 trên embedding GỐC của source (đúng ký hiệu Cs của bài báo) -> cũng chỉ tính một lần.

MODE = "off"    : hành vi y hệt code gốc (không đụng gì).
MODE = "target" : C2 đệm (chính xác, 1 lần/batch); C1 như code gốc.
MODE = "both"   : C2 và C1 đều đệm; C1 tính trên embedding gốc (F_SRC).
MODE = "custom" (17, mục 3): C1 VÀ C2 đều đệm nhưng tính trên đặc trưng TUỲ Ý (ví dụ vi môi trường/niche) thay vì
    embedding tế bào — F_SRC, F_TGT (đã cắt đúng theo T/tgt, đúng thứ tự batch mà align_features_fgw dùng). Đặc trưng
    đưa vào USHER (cross-cost, output) không đổi; chỉ cấu trúc trong-miền C_s/C_t đổi.
MODE = "target_landmark" (20, Phần K, RESEARCH_CONTEXT mục 8 rà soát): C2 vẫn đệm 1 lần/batch nhưng dùng CHÍNH hàm
    landmark của code gốc (`graph_utils.compute_knn_graph_distance`, 512 landmark, β=2, soft-min) thay vì geodesic
    chính xác — để C_t và C_s dùng CÙNG "thước" (mặc định C_s luôn qua landmark này, C_t "target" lại dùng BFS chính
    xác, hai hàm khác nhau về hình dạng phân phối khoảng cách). C1 như code gốc (fallback_fn = landmark, không đệm).
Đồ thị giống hệt bản landmark của bạn: kNN cosine k=30 trên không gian low-rank, đối xứng hoá bằng max, trọng số 1.
"""
import hashlib, threading
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn.neighbors import NearestNeighbors

MODE = "off"
F_SRC = None          # embedding/đặc trưng gốc của source (cùng thứ tự Fs[T]), dùng khi MODE = "both" hoặc "custom"
F_TGT = None          # đặc trưng gốc của target (cùng thứ tự Fx[tgt]), chỉ dùng khi MODE = "custom" (17)
# ===================== HINH HOC GROMOV HOP NHAT NOI MIEN (C_fuse, vong 53) =====================
# `exact_geodesic` dung DEM SO BUOC tren kNN cosine -> C_s, C_t KHONG he biet (x, y). Moi no luc
# dua ST vao FGW truoc day deu LIEN MIEN va doi phep dang ky: `aux_spatial` tron cdist(xy_src,
# xy_tgt) vao M (docstring: "DA DANG KY vao he Xenium"), `C_sp` khop hinh hoc nguon voi hinh hoc
# dich. Hai lat mo khac benh nhan/khac cong nghe khong dang ky duoc -> ca hai chet.
#
# O trong chua ai cham: NOI MIEN x GROMOV. Phat canh kNN noi hai te bao XA NHAU VE VAT LY, ap
# RIENG RE cho moi ben bang toa do CUA CHINH BEN DO:
#     w_ik = 1 + beta * min(||x_i - x_k|| / med, clip)
# med = trung vi khoang cach khong gian tren CHINH cac canh kNN do -> tu chuan hoa theo tung cong
# nghe (Visium HD va Stereo-seq khac thang do hang chuc lan, khong can hieu chinh tay).
#
# Geodesic khong con hoi "cach nhau may buoc tren manifold bieu hien gene" ma hoi "co duong di nao
# VUA tron ve phien ma VUA lien mach ve vat ly khong" -- mot phat bieu ve KIEN TRUC MO, bat bien
# voi phep dang ky. Khong bao gio so toa do cheo mien.
#
# beta = 0 -> w toan 1 VA `unweighted=True` -> tai lap y nguyen hanh vi cu, tung bit.
#
# KHONG bi dinh ly hap thu voi toi: C vao so hang BAC HAI cua FGW, no dinh hinh chinh Pi. CORAL
# chay sau tren dac trung; khong co phep quay nao hoan tac duoc mot Pi khac.
#
# `reset()` CO Y khong xoa ba bien duoi: `run05c.run_usher_paper` goi `reset(mode, f_src, f_tgt)` o
# DAU moi lan dung map, nen neu reset xoa thi cai ma run53 vua dat se bi mat truoc khi
# `usher_variant_T` chay. Nguoi dat phai tu don trong `finally` (dung le loi `usher_grp`/`usher_tc`).
FUSE_BETA = 0.0
FUSE_CLIP = 10.0      # kep ty le dsp/med, chan mot canh ngoai lai keo dai moi duong geodesic
XY_SRC = None         # (n_T, 2) toa do NGUON, cung thu tu F_SRC (tuc `xy_s[T]`)
XY_TGT = None         # (n_tgt, 2) toa do DICH, cung thu tu F_TGT (tuc `xy_x[tgt]`)
CACHE = {}
STATS = {"target_computed": 0, "target_hits": 0, "source_computed": 0, "source_hits": 0}
_lock = threading.Lock()


def reset(mode="off", f_src=None, f_tgt=None):
    global MODE, F_SRC, F_TGT
    MODE, F_SRC, F_TGT = mode, f_src, f_tgt
    CACHE.clear()
    for k in STATS: STATS[k] = 0


def exact_geodesic(F, k=30, xy=None, beta=0.0, clip=None):
    """Geodesic trên đúng đồ thị mà bản landmark dùng; chuẩn hoá theo max như code gốc.

    `xy`/`beta`: hợp nhất không gian NỘI MIỀN (vòng 53). Cạnh kNN nối hai tế bào xa nhau về vật lý
    bị phạt, nên geodesic ưu tiên đi theo chuỗi liền mạch. `beta = 0` (hoặc thiếu `xy`, hoặc toạ độ
    suy biến) -> `co_va = False` -> `unweighted=True` -> ĐÚNG đường cũ, từng bit.

    Chuẩn hoá cuối theo `D.max()` giữ nguyên bản gốc, nên thang của số hạng Gromov so với `M` không
    đổi theo beta: beta chỉ đổi HÌNH DẠNG của C. Nếu `C_mean_*` không dịch khi beta tăng thì phạt
    không có tác dụng gì -- dừng đọc số, chứ không quét thêm beta.
    """
    import torch
    X = F.detach().float().cpu().numpy() if hasattr(F, "detach") else np.asarray(F, np.float32)
    n = len(X); k = min(k, n - 1)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    idx = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(Xn).kneighbors(Xn, return_distance=False)
    hang, cot = np.repeat(np.arange(n), k), idx[:, 1:].ravel()
    w, co_va = np.ones(n * k, np.float32), False
    if beta > 0 and xy is not None:
        XY = np.asarray(xy, np.float64)
        if XY.ndim == 2 and XY.shape[0] == n and XY.shape[1] >= 2 and np.isfinite(XY[:, :2]).all():
            dsp = np.linalg.norm(XY[hang, :2] - XY[cot, :2], axis=1)
            duong = dsp[dsp > 0]
            med = float(np.median(duong)) if duong.size else 0.0
            if med > 0:
                cl = FUSE_CLIP if clip is None else float(clip)
                w = (1.0 + beta * np.minimum(dsp / med, cl)).astype(np.float32)
                co_va = True
    A = csr_matrix((w, (hang, cot)), shape=(n, n))
    A = A.maximum(A.T)
    D = shortest_path(A, directed=False, unweighted=not co_va)
    fin = np.isfinite(D)
    D[~fin] = D[fin].max() if fin.any() else 1.0
    np.fill_diagonal(D, 0.0)
    return torch.from_numpy((D / (D.max() + 1e-8)).astype(np.float32))


def _lowrank_like_code(X, q=64):
    """Như fast_pca_threadsafe trong e_step_utils (dùng khi tính C1 trên embedding gốc)."""
    import torch
    X = X - X.mean(dim=0, keepdim=True)
    if X.shape[1] <= q: return X
    cov = torch.mm(X.T, X) / max(1, X.shape[0] - 1)
    with _lock:
        _, V = torch.linalg.eigh(cov)
    return torch.mm(X, V[:, -q:])


def _xy_batch(XY, idx):
    """Cat toa do theo chi so batch. Tra None neu thieu/lech -> exact_geodesic quay ve duong cu."""
    if XY is None or idx is None:
        return None
    a, i = np.asarray(XY), np.asarray(idx).ravel()
    return a[i] if (i.size and i.min() >= 0 and i.max() < len(a)) else None


def _key(side, idx):
    # beta/clip PHAI nam trong khoa: `reset()` xoa CACHE moi lan dung map nen thuc te khong the
    # lan, nhung neu mot vong sau goi hai beta trong CUNG mot phien reset thi thieu no se tra ve C
    # cua beta truoc -- loi im lang, so van ra va van hop ly.
    return (side, round(FUSE_BETA, 6), round(FUSE_CLIP, 6),
            hashlib.md5(np.ascontiguousarray(np.asarray(idx, dtype=np.int64)).tobytes()).hexdigest())


def target_C(tgt_idx, features_target_lr, knn_k, device):
    key = _key("tgt", tgt_idx)
    if key in CACHE:
        STATS["target_hits"] += 1; return CACHE[key]
    if MODE == "custom":
        import torch, torch.nn.functional as Fn
        X = torch.from_numpy(np.asarray(F_TGT[np.asarray(tgt_idx)], np.float32)).to(device)
        C = exact_geodesic(_lowrank_like_code(Fn.normalize(X, p=2, dim=1)), knn_k,
                           xy=_xy_batch(XY_TGT, tgt_idx), beta=FUSE_BETA).to(device)
    elif MODE == "target_landmark":
        from graph_utils import compute_knn_graph_distance
        C = compute_knn_graph_distance(features_target_lr, k=knn_k, metric="cosine", device=device)
    else:
        C = exact_geodesic(features_target_lr, knn_k, xy=_xy_batch(XY_TGT, tgt_idx),
                           beta=FUSE_BETA).to(device)   # "target"/"both": như code gốc (embedding tế bào)
    CACHE[key] = C; STATS["target_computed"] += 1
    STATS["C_mean_tgt"] = round(float(C.float().mean()), 6); STATS["C_va"] = int(FUSE_BETA > 0)
    return C


def source_C(src_idx, features_source_lr, knn_k, device, fallback_fn, metric):
    if MODE not in ("both", "custom"):
        return fallback_fn(features_source_lr, k=knn_k, metric=metric, device=device)   # y hệt code gốc
    key = _key("src", src_idx)
    if key in CACHE:
        STATS["source_hits"] += 1; return CACHE[key]
    import torch, torch.nn.functional as Fn
    X = torch.from_numpy(np.asarray(F_SRC[np.asarray(src_idx)], np.float32)).to(device)
    C = exact_geodesic(_lowrank_like_code(Fn.normalize(X, p=2, dim=1)), knn_k,
                       xy=_xy_batch(XY_SRC, src_idx), beta=FUSE_BETA).to(device)
    CACHE[key] = C; STATS["source_computed"] += 1
    STATS["C_mean_src"] = round(float(C.float().mean()), 6)
    return C
