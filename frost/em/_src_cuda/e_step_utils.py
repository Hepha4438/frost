"""
E-step utilities for optimal transport computation (USHER Original Standard).
"""

import logging
from typing import Optional, Tuple, Dict
import numpy as np
import torch
import torch.nn.functional as F
import ot
import pandas as pd
import ot.backend as otb
import os

# ============================================================ RANG BUOC LIEN MACH THEO NHOM
# C1 = (1-lam)*C_bieu_hien + lam*[1 - cung NHOM nguon]
# C2 = (1-lam)*C_bieu_hien + lam*(khoang cach KHONG GIAN trong DICH, da chuan hoa)
#
# KHAC HAN C_sp da chet, va cho khac la TINH BAT DOI XUNG:
#   C_sp: C1 = hinh hoc NGUON, C2 = hinh hoc DICH -> khop hinh hoc <-> hinh hoc. Vong 48 do 14 cap
#     tren nhieu cong nghe/mo/loai: chong lap hoa van khoang cach khong gian nguon-dich la 0.90-0.99
#     o MOI cap, tuc vi tri te bao gan nhu khong phan biet duoc voi phan bo DEU, nen so hang do
#     PHANG. Phan Y xac nhan truc tiep: hinh hoc that KHONG hon hinh hoc NGAU NHIEN cung hop bao.
#   Ban nay: ben nguon mang DANH TINH NHOM (co tinh phan biet, tu phan cum khong gian khong giam
#     sat), chi ben dich mang hinh hoc. No khong hoi "hai hinh hoc co khop nhau khong" ma hoi
#     "nhom nay co roi vao mot cho lien mach khong". Dung cap QUAN THE - dung insight da do cua
#     Phan W: thong tin khong gian YEU o muc ca the, CHAC o muc quan the.
#
# CACH TRUYEN, va vi sao PHAI la cach nay: notebook ap 15 patch van ban len cac file USHER, trong
# do patch 10 neo vao DUNG dong chu ky `low_rank_dim: int = 64  # Kich thuoc Low-Rank` va patch 12
# neo vao DUNG loi goi `...verbose=verbose\n        )\n    else:`. Ban dau toi them tham so vao
# hai cho do -> ca hai patch het khop, va `build22.check()` bao `xuat hien 0 lan`. Hai patch do
# thiet yeu (chung truyen src_idx/tgt_idx cho struct_cache - toi uu landmark - va cho aux_spatial).
# Nen ban nay KHONG dung vao vung co moc va: hai mang dat o bien MODULE, va cat lat bang chinh
# `src_idx`/`tgt_idx` MA PATCH 10 DA THEM. Cho chen nam ngay truoc dong
# `# Tinh toan ma tran trung gian (Feature Cost)`, khong phai moc cua patch nao.
#
# GRP_SOURCE: nhan nhom cho te bao nguon, thu tu nhu features_source_all cua run_usher
#             (tuc `grp[T]` theo R20.usher_variant_T, vi no dung a = AnnData(X=Fs[T])).
# XY_TARGET:  toa do cho te bao dich, thu tu nhu features_target_all (tuc `xy_x[tgt]`).
# USHER_LAM_GRP: trong so tron; 0.0 = TAT HAN (mac dinh) -> hanh vi KHONG DOI khi chua dat gi.
GRP_SOURCE = None
XY_TARGET = None
TINCAY = None     # do tin cay KHONG GIAN moi te bao NGUON (cung thu tu T), hoac None
DADANG = None     # da dang VI MOI TRUONG moi te bao NGUON, DA CHUAN HOA z (cung thu tu T), hoac None
NHOM_SRC = None   # loai VI MOI TRUONG cua te bao NGUON (thu tu T), trong KHONG GIAN NHAN CHUNG
NHOM_TGT = None   # loai VI MOI TRUONG cua te bao DICH (thu tu tgt), CUNG khong gian nhan
UOT_DA_DUNG = {}  # ghi lai DUNG ham + kwargs solver da dung, de notebook in ra va kiem duoc

# ---- vong 62: DO PHAN TAN cua Pi(u,.) lam TRONG SO cho M-step -------------------------------
# `run20:89`: ybar[u] = sum_v Pi(u,v) y_v / row_sum, roi M-step hoi quy Theta x_u -> ybar_u voi
# MOI te bao nguon co trong so BANG NHAU. Nhung ybar_u khong dang tin nhu nhau: Pi(u,.) rai khoi
# luong len mot tap te bao dich, va tap do CO TOA DO.
#   s_u nho -> khoi luong dong vao MOT vung mo lien mach -> ybar_u dai dien mot trang thai cuc bo
#              CO THAT.  s_u ~ duong kinh lat -> ybar_u la trung binh cua nhung vung mo khong lien
#              quan gi nhau -> mot dich hoi quy VO NGHIA.
# Cong CPU vong 61 (out23pt) da do: s_u du doan duoc te bao nao bi chuyen nhan SAI voi AUC
# 0.584/0.592/0.612 (cosmx/ff/ffpe) so voi dai hoan vi 0.500+-0.005, va GIU DUOC 0.568/0.565/0.589
# sau khi khu proxy KHONG KHONG GIAN. stereoseq (rho ~ 0) cho 0.509 -- khong co gi, dung nhu
# du doan tu rho. Thu tu AUC khop thu tu rho o 4/4 cap.
#
# KHAC `am`/`amt` (da dong): hai cai do THAY GIA TRI ybar bang trung binh lan can -> thien lech
# bac mot o moi te bao. Day giu nguyen ybar, chi doi NO NANG BAO NHIEU -> sai o trong so la bac hai.
# KHAC `tc`: cai do danh trong so M TRUOC khi giai. Day dung chinh Pi DA GIAI.
# KHAC `C_sp`/`aux_spatial`: chi so toa do DICH VOI DICH, khong bao gio nguon voi dich -> bat bien
# voi xoay/tinh tien/lat, nen mien nhiem voi viec dang ky affine xuyen lat that bai 0/4.
# KHONG THEM THAM SO NAO: mot gamma, gamma=0 la diem khong.
#
# PT_CACH:
#   ""     -> tat, trung tung bit
#   "kg"   -> do phan tan KHONG GIAN cua Pi(u,.) tren toa do dich      (nhanh chinh)
#   "ft"   -> so lang gieng HIEU DUNG exp(H(Pi(u,.)))                  (DOI CHUNG khong-khong-gian)
#   "dao"  -> nhu "kg" nhung hoan vi trong so GIUA CAC TE BAO o M-step (null, giu phan phoi)
# "ft" la doi ung khong gian cua "kg": cung mot Pi, nhung do "ghep nhap nhang" thay vi "rai rong
# trong mo". `kg` thang `dao` ma khong thang `ft` thi co che la ha trong so ghep nhap nhang -- mot
# ket qua dung nhung KHONG phai ST, va phai bao cao dung nhu the.
PT_CACH = ""
PT_TONG = None    # (n_T,) tong s_u da ghi  -- te bao co the vao nhieu lo
PT_DEM = None     # (n_T,) so lan ghi



E_THONG_KE = None   # vong 77: list -> ghi (vong, trung vi exp(H) hang Pi, n_dich) moi lan goi

def pt_bat(n_T, cach):
    """Bat ghi do phan tan cho mot lan chay. Goi TRUOC usher, va don trong `finally`."""
    global PT_CACH, PT_TONG, PT_DEM
    PT_CACH = (cach or "").strip()
    if PT_CACH:
        PT_TONG = np.zeros(int(n_T), np.float64)
        PT_DEM = np.zeros(int(n_T), np.int64)
    else:
        PT_TONG = PT_DEM = None


def pt_tat():
    global PT_CACH, PT_TONG, PT_DEM
    PT_CACH, PT_TONG, PT_DEM = "", None, None


def pt_lay():
    """(n_T,) do phan tan trung binh moi te bao nguon, NaN o te bao chua bao gio vao lo nao."""
    if PT_TONG is None or PT_DEM is None:
        return None
    s = np.full(len(PT_TONG), np.nan, np.float64)
    m = PT_DEM > 0
    s[m] = PT_TONG[m] / PT_DEM[m]
    return s


def _ghi_phan_tan(T, src_idx, tgt_idx):
    """Ghi do phan tan cua tung HANG cua T. Goi NGAY SAU solver, truoc khi chuan hoa hang.

    Dung dang phuong sai  Var = E[||xy||^2] - ||E[xy]||^2  nen chi phi la O(n_s * n_t), KHONG phai
    tong doi O(n_s * n_t^2).
    """
    if not PT_CACH or PT_TONG is None:
        return
    try:
        p = T / T.sum(dim=1, keepdim=True).clamp_min(1e-12)
        if PT_CACH in ("kg", "dao"):
            if XY_TARGET is None:
                return
            xy = np.asarray(XY_TARGET, np.float32)
            if tgt_idx is not None:
                ti = np.asarray(tgt_idx).reshape(-1)
                if len(ti) != T.shape[1]:
                    return
                xy = xy[ti]
            elif len(xy) != T.shape[1]:
                return
            X = torch.as_tensor(xy, dtype=torch.float32, device=T.device)
            mu = p @ X                                    # (n_s, 2)
            e2 = p @ (X * X).sum(dim=1)                    # (n_s,)
            s = (e2 - (mu * mu).sum(dim=1)).clamp_min(0).sqrt()
        else:                                              # "ft": so lang gieng HIEU DUNG
            H = -(p * p.clamp_min(1e-12).log()).sum(dim=1)
            s = H.exp()
        s = s.detach().float().cpu().numpy()
        if not np.isfinite(s).any():
            return
        si = (np.arange(T.shape[0]) if src_idx is None
              else np.asarray(src_idx).reshape(-1))
        if len(si) != len(s):
            return
        ok = np.isfinite(s)
        np.add.at(PT_TONG, si[ok], s[ok])
        np.add.at(PT_DEM, si[ok], 1)
    except Exception as e:                                 # khong duoc lam chet lan chay vi mot thong ke
        logging.warning("ghi do phan tan that bai: %r", e)


def _M_tincay(M, device, src_idx=None):
    """Dung ST lam tin hieu DO TIN CAY, khong phai tin hieu tuong dong.

    Moi thu da thu dung ST de noi *ai giong ai*. Day dung no de noi *te bao nao dang duoc tin*.
    Te bao giua vi moi truong dong nhat dang co ke hoach SAC NET; te bao o bien dang co ke hoach
    TAN. `TINCAY` la dai luong KHONG CAN NHAN, tinh tu toa do + embedding cua chinh lat nguon.

    Nhan HANG i cua ma tran chi phi voi tau_i: tau lon -> hieu chi phi khuech dai so voi epsilon
    -> kernel exp(-M/eps) sac hon cho rieng hang do. Tuong duong epsilon rieng tung hang, ma POT
    chi nhan epsilon vo huong.

    Day la object cap HANG nen KHONG bi phep tay trang hap thu (do la ly do ca ho can thiep tren
    COT da chet: nen mot chieu di 10 lan chi doi 0.0022 sau khi khop quay).

    Chuan hoa lai theo max SAU khi nhan: giu thang M/epsilon toan cuc nhu ban goc, nen thay doi
    DUY NHAT la do sac net TUONG DOI giua cac hang.

    gamma=0 -> tau^0 = 1 -> M NGUYEN VEN -> tai lap dung FROST (co tu kiem so hoc).
    """
    try:
        g = float(os.environ.get("USHER_GAMMA_TC", 0.0))
    except ValueError:
        g = 0.0
    if g <= 0 or TINCAY is None or src_idx is None:
        return M
    try:
        tc = np.asarray(TINCAY, np.float32).reshape(-1)[np.asarray(src_idx)]
        t = torch.as_tensor(tc, device=device, dtype=M.dtype).clamp(min=1e-3) ** g
        if t.numel() != M.shape[0]:
            logging.warning("tin cay: tau %d != hang M %d -> bo qua", t.numel(), M.shape[0])
            return M
        M2 = M * t[:, None]
        return M2 / M2.max().clamp(min=1e-8)
    except Exception as e:
        logging.warning("tin cay: loi %r -> bo qua", e)
        return M


def _giai_fgw(M, C1, C2, p, q, epsilon, alpha, verbose=False):
    """Giai FGW. USHER_UOT="" -> CAN BANG, y nguyen ban goc (diem-khong, trung tung bit).

    VI SAO DANG NAY NAM NGOAI KHUNG cot/hang/bac hai/khoi: no khong them so hang nao vao bai
    toan ma DOI LOP BAI TOAN. OT can bang buoc TOAN BO khoi luong phai chuyen va buoc bien duyen
    dich phai deu. Nhung danh muc du lieu do duoc mot lech thanh phan THAT: Epithelial 44-49% o
    bon assay nhung 22% o Visium HD FF (Fibroblast 35%). Can bang gia dinh dieu do khong ton tai.

    VI SAO `pm` CHET MA DANG NAY KHONG CHIU CO CHE DO: ngay sau solver, code goc chuan hoa
    `T = T / row_sums`, tuc bien duyen DICH da bi loai bo o ha nguon. Nen doi `p` (viec cua `pm`)
    bi dap phan lon. "sr" (semi-relaxed) nguoc lai: GIU `p` co dinh va NOI TU DO bien duyen dich
    -- dung cho ma rang buoc dang sai, va khong di qua phep chuan hoa hang.

    THAT BAI thi NEM LOI, khong am tham quay ve can bang: mot fallback im lang se cho ra map
    trung khit baseline va hien ra nhu "hoa" -- dung loai ket luan gia ma ca du an nay da mat
    nhieu luot vi no.
    """
    che = os.environ.get("USHER_UOT", "").strip().lower()
    if not che:
        return ot.gromov.entropic_fused_gromov_wasserstein(
            M=M, C1=C1, C2=C2, p=p, q=q, loss_fun='square_loss',
            epsilon=epsilon, alpha=alpha, max_iter=10000,
            tol=1e-6, verbose=verbose, log=False, backend='torch')
    import inspect
    try:
        tau = float(os.environ.get("USHER_UOT_TAU", "1.0"))
    except ValueError:
        tau = 1.0
    ung = (["entropic_semirelaxed_fused_gromov_wasserstein",
            "semirelaxed_fused_gromov_wasserstein"] if che == "sr" else
           ["fused_unbalanced_gromov_wasserstein",
            "entropic_fused_unbalanced_gromov_wasserstein"])
    thu = []
    for ten in ung:
        fn = getattr(ot.gromov, ten, None)
        if fn is None:
            thu.append(f"{ten}: khong co"); continue
        sig = set(inspect.signature(fn).parameters)
        # TEN THAM SO KHAC NHAU GIUA CAC HAM. PROBE cua vong 58 in ra:
        #   entropic_semirelaxed_fused_gromov_wasserstein(C1, C2, M, p, epsilon, alpha, ...)
        #   fused_unbalanced_gromov_wasserstein(Cx, Cy, M, wx, wy, reg_marginals, alpha, ...)
        # Ban truoc chi biet C1/C2 nen bo qua ham thu hai va nem loi -- do la LOI CODE, khong
        # phai POT thieu ham. Nen anh xa ca hai bo ten, va bat buoc phai dat duoc HAI ma tran
        # cau truc, bang bat ky ten nao.
        co = {"M": M, "loss_fun": "square_loss", "epsilon": epsilon, "alpha": alpha,
              "max_iter": 1000, "tol": 1e-6, "verbose": verbose, "log": False,
              "C1": C1, "C2": C2, "p": p, "q": q,                      # ho semirelaxed
              "Cx": C1, "Cy": C2, "wx": p, "wy": q,                    # ho unbalanced
              "reg_marginals": tau, "reg_m": tau, "divergence": "kl",
              "unbalanced_solver": "mm"}
        kw = {k: v for k, v in co.items() if k in sig}
        if not ({"C1", "C2"} <= set(kw) or {"Cx", "Cy"} <= set(kw)):
            thu.append(f"{ten}: khong dat duoc hai ma tran cau truc; chu ky = {sorted(sig)}")
            continue
        try:
            out = fn(**kw)
        except Exception as e:
            thu.append(f"{ten}: goi loi {e!r}"); continue
        T = out[0] if isinstance(out, (tuple, list)) else out
        UOT_DA_DUNG.clear()
        UOT_DA_DUNG.update(che=che, ham=ten, kwargs=sorted(kw), tau=tau)
        return T
    raise RuntimeError(f"USHER_UOT={che!r} nhung khong goi duoc solver nao: {thu}. "
                       f"Chay cell PROBE de xem POT co ham gi va chu ky ra sao.")


def _M_khoi(M, device, src_idx=None, tgt_idx=None):
    """GHEP CAP THEO KIEN TRUC: phat cac cap NGUON-DICH thuoc hai loai VI MOI TRUONG KHAC nhau.

        M'_ij = M_ij + lam * [loai_niche(i) != loai_niche(j)],  roi chuan hoa lai theo max

    VI SAO KHAC MOI THU DA THU: day la toan tu KHOI (hang x cot), khong phai hang cung khong phai
    cot. Phep tay trang cua CORAL hap thu duoc toan tu COT (thu mot chieu di 10 lan chi doi 0.0022
    sau khi khop quay); toan tu HANG thi khong (`bil`). Toan tu KHOI con manh hon: no doi chinh
    TAP CAC CAP duoc phep ghep, nen no dinh hinh Pi, va khong co phep quay nao hoan tac duoc.

    VI SAO co ly ve mat bai toan: OT cap te bao bi THIEU DINH nang -- |S| x |T| cap voi rat nhieu
    phuong an gan bang chi phi, nen nghiem bi nhieu dan mot phan. Mot prior cap niche la rang buoc
    HANG THAP giai cai thieu dinh do bang KIEN TRUC MO, chu khong phai bang mot gia dinh them ve
    hinh hoc. Day la dieu `cf` KHONG lam: `cf` doi hinh hoc TRONG tung mien, con cai nay doi
    TE BAO NAO DUOC GHEP TE BAO NAO.

    `NHOM_SRC`/`NHOM_TGT` phai o CUNG mot khong gian nhan (vd cung mot KMeans km8 ap cho hai ben).
    Lech khong gian nhan -> phat ngau nhien -> xem muc `knr` (doi chung dao) de biet dau hieu.

    lam = 0 -> M NGUYEN VEN -> tai lap dung FROST. Moi duong thoat deu tra M nguyen ven.
    """
    try:
        lam = float(os.environ.get("USHER_LAM_KHOI", 0.0))
    except ValueError:
        lam = 0.0
    if lam <= 0 or NHOM_SRC is None or NHOM_TGT is None or src_idx is None or tgt_idx is None:
        return M
    try:
        a = np.asarray(NHOM_SRC).reshape(-1)[np.asarray(src_idx)]
        b = np.asarray(NHOM_TGT).reshape(-1)[np.asarray(tgt_idx)]
        if len(a) != M.shape[0] or len(b) != M.shape[1]:
            logging.warning("khoi: nhom %d x %d != M %s -> bo qua", len(a), len(b), tuple(M.shape))
            return M
        at = torch.as_tensor(np.asarray(a, np.int64), device=device)
        bt = torch.as_tensor(np.asarray(b, np.int64), device=device)
        khac = (at[:, None] != bt[None, :]).to(M.dtype)
        M2 = M + lam * khac
        return M2 / M2.max().clamp(min=1e-8)
    except Exception as e:
        logging.warning("khoi: loi %r -> bo qua", e)
        return M


def _p_bienduyen(p, device, src_idx=None):
    """Dua ST vao BIEN DUYEN cua bai toan OT, khong phai vao ham muc tieu.

    `p` la bien duyen nguon: tong hang cua Pi. Dat p_i ~ exp(kappa * H_i) voi H_i = da dang vi moi
    truong (da chuan hoa z) thi te bao o GIAO DIEN MO duoc nhieu (kappa > 0) hoac it (kappa < 0)
    khoi luong hon. Giao dien tumor-stroma la noi vi moi truong co y nghia nhat va cung la noi
    phuong phap don bao sai nhieu nhat.

    KHAC `_M_tincay` ve LOAI, khong phai ve muc do: `tc` nhan ty le cac HANG cua M -> sua HAM MUC
    TIEU. Cai nay sua TAP KHA THI. Hai toan tu khac loai, nen ly do `tc` khong cong don voi `bil`
    khong ap dung o day.

    NOI THANG MOT RUI RO: phep chieu barycentric chia cho tong hang (Fmap_i = sum_j Pi_ij Fx_j /
    sum_j Pi_ij), nen viec nhan ty le p_i bi chuan hoa lai mot phan. Tac dong con lai den tu chi
    RANG BUOC COT q: cho i nhieu khoi luong hon buoc no canh tranh va DOI muc tieu nao no lay, va
    lay bot cua te bao khac. Day la bac hai, nen neu kappa = +-1.5 ma map khong dich thi co che
    nay yeu that, khong phai tai tham so -- dung quet them.

    kappa = 0 -> p NGUYEN VEN -> tai lap dung FROST (co tu kiem so hoc).
    """
    try:
        kap = float(os.environ.get("USHER_KAPPA_PM", 0.0))
    except ValueError:
        kap = 0.0
    if kap == 0.0 or DADANG is None or src_idx is None:
        return p
    try:
        h = np.asarray(DADANG, np.float32).reshape(-1)[np.asarray(src_idx)]
        t = torch.as_tensor(h, device=device, dtype=p.dtype)
        if t.numel() != p.shape[0]:
            logging.warning("bien duyen: H %d != p %d -> bo qua", t.numel(), p.shape[0])
            return p
        w = torch.exp(kap * t.clamp(-3.0, 3.0))      # kep z truoc khi exp: chan te bao ngoai lai
        tong = w.sum()
        if not torch.isfinite(tong) or tong <= 0:
            return p
        return w / tong
    except Exception as e:
        logging.warning("bien duyen: loi %r -> bo qua", e)
        return p


def _C_nhom(C1, C2, device, src_idx=None, tgt_idx=None):
    """Tron (C1, C2) voi cap (dong-nhom nguon, khoang cach khong gian dich). Tra (C1, C2).

    GW square loss cuc tieu hoa sum |C1_ij - C2_kl|^2 Pi_ik Pi_jl, nen voi C1 = 0 khi cung nhom va
    C2 = khoang cach da chuan hoa, no keo cac cap nguon CUNG NHOM ve cac cap dich GAN NHAU. Khong
    can solver moi: C1/C2 di thang vao entropic_fused_gromov_wasserstein dang dung.

    Doc env TAI DAY chu khong o luc import: run31/run52 dat env SAU khi import module (dung co che
    boc align_features_fgw). Moi duong thoat deu tra C1/C2 NGUYEN VEN, nen mac dinh khong doi gi.
    """
    try:
        lam = float(os.environ.get("USHER_LAM_GRP", 0.0))
    except ValueError:
        lam = 0.0
    if lam <= 0 or GRP_SOURCE is None or XY_TARGET is None or src_idx is None or tgt_idx is None:
        return C1, C2
    try:
        g = np.asarray(GRP_SOURCE).reshape(-1)[np.asarray(src_idx)]
        xy = np.asarray(XY_TARGET, np.float32)[np.asarray(tgt_idx)]
        _, code = np.unique(g, return_inverse=True)
        gt = torch.as_tensor(code, device=device)
        C1g = (gt[:, None] != gt[None, :]).to(C1.dtype)        # 0 cung nhom, 1 khac nhom
        xt = torch.as_tensor(xy, device=device, dtype=C2.dtype)
        C2g = torch.cdist(xt, xt, p=2)
        C2g = C2g / C2g.max().clamp(min=1e-8)
        if C1g.shape != C1.shape or C2g.shape != C2.shape:
            logging.warning("rang buoc nhom: lech kich thuoc (%s/%s vs %s/%s) -> bo qua",
                            tuple(C1g.shape), tuple(C2g.shape), tuple(C1.shape), tuple(C2.shape))
            return C1, C2
        return (1.0 - lam) * C1 + lam * C1g, (1.0 - lam) * C2 + lam * C2g
    except Exception as e:
        logging.warning("rang buoc nhom: loi %r -> bo qua", e)
        return C1, C2
ot.backend._BACKEND_IMPLEMENTATIONS = [
    b for b in ot.backend._BACKEND_IMPLEMENTATIONS 
    if b.__name__ != 'JaxBackend'
]
from graph_utils import compute_knn_graph_distance


def compute_transport_ot(
    features_source: torch.Tensor,
    features_target: torch.Tensor,
    aux_features_source: Optional[np.ndarray],
    aux_features_target: Optional[np.ndarray],
    gamma: float,
    epsilon: float,
    metric: str,
    balanced: bool,
    device: torch.device,
    iteration: int = 0,
    knn_mask: Optional[torch.Tensor] = None,
    knn_penalty: float = 5.0,
    warmstart_duals: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    verbose: bool = False
) -> torch.Tensor:
    
    n_source = features_source.shape[0]
    n_target = features_target.shape[0]
    gamma_effective = 1.0 if iteration == 0 else gamma

    if aux_features_source is not None and aux_features_target is not None:
        aux_source_torch = torch.from_numpy(aux_features_source).to(device).float()
        aux_target_torch = torch.from_numpy(aux_features_target).to(device).float()
        M_aux = torch.cdist(aux_source_torch, aux_target_torch, p=2)

        if torch.isnan(M_aux).any():
            logging.warning("M_aux contains NaN values.")
            
        M_aux = M_aux / (M_aux.max().clamp(min=1e-8))
        if torch.isnan(features_source).any():
            logging.warning("features_source contains NaN values.")
            
        if metric == 'cosine':
            M_features = 1.0 - (features_source @ features_target.T)
        else: 
            M_features = torch.cdist(features_source, features_target, p=2)
            
        M_features = M_features / (M_features.max().clamp(min=1e-8))
        M = (gamma_effective) * M_aux + (1-gamma_effective) * M_features
    else:
        if metric == 'cosine':
            M = 1.0 - (features_source @ features_target.T)
        else:
            M = torch.cdist(features_source, features_target, p=2)
        M = M / (M.mean().clamp(min=1e-8))

    if knn_mask is not None:
        penalty_value = M[knn_mask].median() * knn_penalty 
        M = M.clone() 
        M[~knn_mask] += penalty_value

    p = torch.ones(n_source, device=device, dtype=torch.float32) / n_source
    q = torch.ones(n_target, device=device, dtype=torch.float32) / n_target

    backend = otb.TorchBackend()
    if balanced:
        if epsilon < 0.05:
            T = ot.bregman.sinkhorn_log(p, q, M, reg=epsilon, numItermax=1000, backend=backend)
        else:
            T = ot.bregman.sinkhorn(p, q, M, reg=epsilon, numItermax=1000, backend=backend)
        if not isinstance(T, torch.Tensor):
            T = torch.as_tensor(T, device=device).float()
    else:
        T = ot.unbalanced.sinkhorn_unbalanced(
            p.cpu().numpy(), q.cpu().numpy(), M.cpu().numpy(),
            reg=epsilon, reg_m=0.8, numItermax=1000
        )
        T = torch.from_numpy(T).to(device).float()

    row_sums = T.sum(dim=1, keepdim=True)
    row_sums[row_sums == 0] = 1.0
    T = T / row_sums
    if torch.isnan(T).any():
        T = torch.nan_to_num(T, nan=0.0)

    return T


def compute_transport_gw(
    features_source: torch.Tensor,
    features_target: torch.Tensor,
    epsilon: float,
    knn_k: int,
    metric: str,
    use_knn_graph: bool,
    device: torch.device,
    verbose: bool = False
) -> torch.Tensor:
    
    n_source = features_source.shape[0]
    n_target = features_target.shape[0]

    if use_knn_graph:
        C1 = compute_knn_graph_distance(features_source, k=knn_k, metric=metric, device=device)
        C2 = compute_knn_graph_distance(features_target, k=knn_k, metric=metric, device=device)
    else:
        C1 = torch.cdist(features_source, features_source, p=2)
        C1 = C1 / (C1.max() + 1e-8)
        C2 = torch.cdist(features_target, features_target, p=2)
        C2 = C2 / (C2.max() + 1e-8)

    p = torch.ones(n_source, device=device, dtype=torch.float32) / n_source
    q = torch.ones(n_target, device=device, dtype=torch.float32) / n_target

    T = ot.gromov.entropic_gromov_wasserstein(
        C1=C1, C2=C2, p=p, q=q, loss_fun='square_loss',
        epsilon=epsilon, max_iter=10000, tol=1e-6,
        verbose=verbose, log=False, backend='torch'
    )

    if not isinstance(T, torch.Tensor):
        T = torch.as_tensor(T, device=device).float()

    row_sums = T.sum(dim=1, keepdim=True)
    row_sums[row_sums == 0] = 1.0
    T = T / row_sums

    return T


# def compute_transport_fgw(
#     features_source: torch.Tensor,
#     features_target: torch.Tensor,
#     aux_features_source: Optional[np.ndarray],
#     aux_features_target: Optional[np.ndarray],
#     gamma: float,
#     epsilon: float,
#     alpha: float,
#     metric: str,
#     knn_k: int,
#     use_knn_graph: bool,
#     device: torch.device,
#     iteration: int = 0,
#     verbose: bool = False
# ) -> torch.Tensor:
    
#     n_source = features_source.shape[0]
#     n_target = features_target.shape[0]
#     gamma_effective = 1.0 if iteration == 0 else gamma

#     if use_knn_graph:
#         C1 = compute_knn_graph_distance(features_source, k=knn_k, metric=metric, device=device)
#         C2 = compute_knn_graph_distance(features_target, k=knn_k, metric=metric, device=device)
#     else:
#         C1 = torch.cdist(features_source, features_source, p=2)
#         C1 = C1 / (C1.mean() + 1e-8)
#         C2 = torch.cdist(features_target, features_target, p=2)
#         C2 = C2 / (C2.mean() + 1e-8)

#     if aux_features_source is not None and aux_features_target is not None:
#         aux_source_torch = torch.from_numpy(aux_features_source).float().to(device)
#         aux_target_torch = torch.from_numpy(aux_features_target).float().to(device)
#         M_aux = torch.cdist(aux_source_torch, aux_target_torch, p=2)
#         M_aux = M_aux / (M_aux.max().clamp(min=1e-8))
        
#         if metric == 'cosine':
#             M_features = 1.0 - (features_source @ features_target.T)
#         else:
#             M_features = torch.cdist(features_source, features_target, p=2)
#         M_features = M_features / (M_features.max().clamp(min=1e-8))

#         M = (gamma_effective) * M_aux + (1-gamma_effective) * M_features
#     else:
#         if metric == 'cosine':
#             M = 1.0 - (features_source @ features_target.T)
#         else:
#             M = torch.cdist(features_source, features_target, p=2)
#         M = M / (M.max().clamp(min=1e-8))

#     p = torch.ones(n_source, device=device, dtype=torch.float32) / n_source
#     q = torch.ones(n_target, device=device, dtype=torch.float32) / n_target

#     T = ot.gromov.entropic_fused_gromov_wasserstein(
#         M=M, C1=C1, C2=C2, p=p, q=q, loss_fun='square_loss',
#         epsilon=epsilon, alpha=alpha, max_iter=10000,
#         tol=1e-6, verbose=verbose, log=False, backend='torch'
#     )

#     if not isinstance(T, torch.Tensor):
#         T = torch.as_tensor(T, device=device).float()

#     row_sums = T.sum(dim=1, keepdim=True)
#     row_sums[row_sums == 0] = 1.0
#     T = T / row_sums

#     return T

def compute_transport_fgw(
    features_source: torch.Tensor,
    features_target: torch.Tensor,
    aux_features_source: Optional[np.ndarray],
    aux_features_target: Optional[np.ndarray],
    gamma: float,
    epsilon: float,
    alpha: float,
    metric: str,
    knn_k: int,
    use_knn_graph: bool,
    device: torch.device,
    iteration: int = 0,
    verbose: bool = False,
    low_rank_dim: int = 64  # Kích thước Low-Rank
) -> torch.Tensor:
    
    # 🌟 KHỞI TẠO LOCK ĐỂ CHỐNG RACE CONDITION CỦA PYTORCH
    if not hasattr(compute_transport_fgw, 'lock'):
        import threading
        compute_transport_fgw.lock = threading.Lock()
        
    n_source = features_source.shape[0]
    n_target = features_target.shape[0]
    gamma_effective = 1.0 if iteration == 0 else gamma

    def fast_pca_threadsafe(X: torch.Tensor, q: int) -> torch.Tensor:
        X_centered = X - X.mean(dim=0, keepdim=True)
        cov = torch.mm(X_centered.T, X_centered) / max(1, X.shape[0] - 1)
        
        # Khóa luồng: Chỉ cho phép 1 luồng gọi linalg cùng lúc để PyTorch khởi tạo cuSOLVER an toàn
        with compute_transport_fgw.lock:
            _, eigenvectors = torch.linalg.eigh(cov)
            
        V = eigenvectors[:, -q:]
        return torch.mm(X_centered, V)

    # Ép Low-Rank để làm sạch dữ liệu trước khi dựng đồ thị KNN
    if features_source.shape[1] > low_rank_dim:
        features_source_lr = fast_pca_threadsafe(features_source, low_rank_dim)
        features_target_lr = fast_pca_threadsafe(features_target, low_rank_dim)
    else:
        features_source_lr = features_source
        features_target_lr = features_target

    # Tính toán ma trận cấu trúc C1, C2 trên không gian Low-Rank
    if use_knn_graph:
        C1 = compute_knn_graph_distance(features_source_lr, k=knn_k, metric=metric, device=device)
        C2 = compute_knn_graph_distance(features_target_lr, k=knn_k, metric=metric, device=device)
    else:
        C1 = torch.cdist(features_source_lr, features_source_lr, p=2)
        C1 = C1 / (C1.mean() + 1e-8)
        C2 = torch.cdist(features_target_lr, features_target_lr, p=2)
        C2 = C2 / (C2.mean() + 1e-8)

    C1, C2 = _C_nhom(C1, C2, device, locals().get("src_idx"), locals().get("tgt_idx"))

    # Tính toán ma trận trung gian (Feature Cost)
    if aux_features_source is not None and aux_features_target is not None:
        aux_source_torch = torch.from_numpy(aux_features_source).float().to(device)
        aux_target_torch = torch.from_numpy(aux_features_target).float().to(device)
        M_aux = torch.cdist(aux_source_torch, aux_target_torch, p=2)
        M_aux = M_aux / (M_aux.max().clamp(min=1e-8))
        
        if metric == 'cosine':
            M_features = 1.0 - (features_source @ features_target.T)
        else:
            M_features = torch.cdist(features_source, features_target, p=2)
        M_features = M_features / (M_features.max().clamp(min=1e-8))

        M = (gamma_effective) * M_aux + (1-gamma_effective) * M_features
    else:
        if metric == 'cosine':
            M = 1.0 - (features_source @ features_target.T)
        else:
            M = torch.cdist(features_source, features_target, p=2)
        M = M / (M.max().clamp(min=1e-8))

    M = _M_tincay(M, device, locals().get("src_idx"))
    M = _M_khoi(M, device, locals().get("src_idx"), locals().get("tgt_idx"))

    p = torch.ones(n_source, device=device, dtype=torch.float32) / n_source
    q = torch.ones(n_target, device=device, dtype=torch.float32) / n_target
    p = _p_bienduyen(p, device, locals().get("src_idx"))

    # Tối ưu FGW với C1, C2 đã được nén Low-Rank
    T = _giai_fgw(M, C1, C2, p, q, epsilon, alpha, verbose)
    _ghi_phan_tan(T, locals().get("src_idx"), locals().get("tgt_idx"))

    if not isinstance(T, torch.Tensor):
        T = torch.as_tensor(T, device=device).float()

    row_sums = T.sum(dim=1, keepdim=True)
    row_sums[row_sums == 0] = 1.0
    T = T / row_sums

    return T

def apply_linear_assignment(
    T: torch.Tensor,
    gamma_effective: float,
    e_step_method: str,
    M: Optional[torch.Tensor] = None,
    K: int = 3,                 # 🌟 Sức chứa: 1 target scRNA-seq nhận tối đa K Xenium
    tau_prob: float = 1e-4      # 🌟 Điểm neo ảo: Ngưỡng loại bỏ Outlier
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    from scipy.optimize import linear_sum_assignment
    
    P = T.cpu().numpy()
    n_source, n_target = P.shape
    
    # 1. Nhân bản bến đỗ đích (Capacity-Constrained K-to-1)
    P_extended = np.repeat(P, K, axis=1)
    
    # 2. Đệm Điểm Neo Ảo (Dummy Nodes) nếu Xenium vẫn đông hơn sức chứa
    if P_extended.shape[1] < n_source:
        pad_size = n_source - P_extended.shape[1]
        dummy_cols = np.zeros((n_source, pad_size))
        P_extended = np.hstack((P_extended, dummy_cols))
        
    cost_matrix = -P_extended
    
    # 3. Chạy thuật toán Hungarian trên không gian mở rộng ảo
    row_indices, col_indices_extended = linear_sum_assignment(cost_matrix)
    
    # 4. Outlier Rejection (Kích hoạt Tế bào Ảo)
    # Từ chối ghép cặp nếu bị ép vào cột Dummy hoặc xác suất OT quá thấp
    valid_mask = (P_extended[row_indices, col_indices_extended] >= tau_prob) & \
                 (col_indices_extended < n_target * K)
    
    row_indices_valid = row_indices[valid_mask]
    col_indices_extended_valid = col_indices_extended[valid_mask]
    
    # 5. Ánh xạ ngược về ID gốc của tế bào scRNA-seq
    col_indices_valid = col_indices_extended_valid // K
    
    T_sparse = torch.zeros_like(T)
    T_sparse[row_indices_valid, col_indices_valid] = 1.0
    
    return T_sparse, row_indices_valid, col_indices_valid


def compute_transport_batch(
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    features_source_all: torch.Tensor,
    features_target_all: torch.Tensor,
    auxiliary_features_source: Optional[np.ndarray] = None,
    auxiliary_features_target: Optional[np.ndarray] = None,
    gamma: float = 0.5,
    epsilon: float = 0.1,
    metric: str = 'cosine',
    balanced: bool = True,
    use_linear_assignment: bool = False,
    device: torch.device = None,
    iteration: int = 0,
    e_step_method: str = 'ot',
    entropy_percentile: float = 60.0,
    confidence_percentile: float = 40.0,
    knn_k: int = 15,
    use_knn_graph: bool = True,
    alpha: float = 0.5,
    verbose: bool = False,
    knn_constraint_indices: Optional[np.ndarray] = None,
    knn_penalty_weight: float = 5.0,
    warmstart_duals: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    sampling_strategy: str = 'celltype'
) -> Dict:
    
    if device is None:
        device = features_source_all.device

    source_idx_tensor = torch.from_numpy(source_indices).long().to(device)
    target_idx_tensor = torch.from_numpy(target_indices).long().to(device)

    features_source = features_source_all[source_idx_tensor]
    features_target = features_target_all[target_idx_tensor]

    aux_features_source = None
    aux_features_target = None
    if auxiliary_features_source is not None:
        if isinstance(auxiliary_features_source, pd.DataFrame):
            src_arr = auxiliary_features_source.to_numpy()
        else:
            src_arr = np.array(auxiliary_features_source)
        aux_features_source = src_arr[source_indices]
        
    if auxiliary_features_target is not None:
        if isinstance(auxiliary_features_target, pd.DataFrame):
            tgt_arr = auxiliary_features_target.to_numpy()
        else:
            tgt_arr = np.array(auxiliary_features_target)
        aux_features_target = tgt_arr[target_indices]

    knn_mask = None
    if knn_constraint_indices is not None and sampling_strategy == 'spatial':
        n_source_batch = features_source.shape[0]
        n_target_batch = features_target.shape[0]
        knn_mask = torch.zeros(n_source_batch, n_target_batch, device=device, dtype=torch.bool)
        for i in range(n_source_batch):
            knn_targets = knn_constraint_indices[i]
            for target_idx in knn_targets:
                if target_idx in target_indices:
                    local_idx = np.where(target_indices == target_idx)[0]
                    if len(local_idx) > 0:
                        knn_mask[i, local_idx[0]] = True

    if e_step_method == 'ot':
        T = compute_transport_ot(
            features_source, features_target, aux_features_source, aux_features_target,
            gamma, epsilon, metric, balanced, device, iteration,
            knn_mask=knn_mask, knn_penalty=knn_penalty_weight,
            warmstart_duals=warmstart_duals, verbose=verbose
        )
    elif e_step_method == 'gw':
        T = compute_transport_gw(
            features_source, features_target, epsilon=epsilon, knn_k=knn_k,
            metric=metric, use_knn_graph=use_knn_graph, device=device, verbose=verbose
        )
    elif e_step_method == 'fgw':
        T = compute_transport_fgw(
            features_source, features_target, aux_features_source, aux_features_target,
            gamma=gamma, epsilon=epsilon, alpha=alpha, metric=metric, knn_k=knn_k,
            use_knn_graph=use_knn_graph, device=device, iteration=iteration, verbose=verbose
        )
    else:
        raise ValueError(f"Unknown e_step_method: {e_step_method}.")

    n_source = T.shape[0]
    entropy = torch.zeros(n_source, device=device, dtype=torch.float32)
    max_probs = torch.zeros(n_source, device=device, dtype=torch.float32)
    
    chunk_size_ent = 5000
    for st in range(0, n_source, chunk_size_ent):
        en = min(st + chunk_size_ent, n_source)
        T_chunk = T[st:en]
        T_safe_chunk = T_chunk.clamp(min=1e-10)
        
        entropy[st:en] = -(T_chunk * torch.log(T_safe_chunk)).sum(dim=1)
        max_probs[st:en] = T_chunk.max(dim=1)[0]

    if E_THONG_KE is not None:   # vong 77: exp(H) cua HANG Pi da chuan hoa (so dich hieu dung), truoc Hungarian
        with torch.no_grad():
            _P = (T / T.sum(1, keepdim=True).clamp(min=1e-30)).clamp(min=1e-30)
            E_THONG_KE.append((int(iteration), float(torch.exp(-(_P * _P.log()).sum(1)).median()),
                               int(T.shape[1])))
    entropy_threshold = torch.quantile(entropy, entropy_percentile / 100.0)
    confidence_threshold = torch.quantile(max_probs, confidence_percentile / 100.0)

    low_entropy_mask = entropy <= entropy_threshold  
    high_confidence_mask = max_probs >= confidence_threshold  
    focused_mask = low_entropy_mask & high_confidence_mask

    row_indices = None
    col_indices = None
    # vong 79: M-step CE can plan MEM truoc Hungarian. Chi giu khi CE bat (ton bo nho).
    import os as _os_ce
    T_mem = T if ((_os_ce.environ.get("USHER_CE_CACH", "") or "").strip()
                  or _os_ce.environ.get("USHER_KEEP_PI", "") == "1") else None   # vong 81: cong A
    if use_linear_assignment:
        gamma_effective = 1.0 if iteration == 0 else gamma
        T, row_indices, col_indices = apply_linear_assignment(
            T, gamma_effective, e_step_method, M=None,
            K=3, tau_prob=5e-5
        )

    return {
        'T': T,
        'source_indices': source_indices,
        'target_indices': target_indices,
        'row_indices': row_indices,
        'col_indices': col_indices,
        'focused_mask': focused_mask,
        'T_mem': T_mem
    }