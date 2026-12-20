"""
Model utilities for saving, loading, and applying alignment models.

This module provides utilities to save trained alignment models to disk and apply them to new data.

Usage Example
-------------
# 1. Train and save model
from spot_alignment_sinkhorn_features_only import align_features_sinkhorn
from model_utils import save_alignment_model, load_alignment_model, apply_alignment_model

model, mapping, concat_adata, T_full = align_features_sinkhorn(
    adata_source, adata_target,
    e_step_method='fgw',
    ...
)
save_alignment_model(model, 'alignment_model.pt')

# 2. Load and apply to new data
model = load_alignment_model('alignment_model.pt', device='cuda')

# IMPORTANT: New data MUST be in same PCA/feature space as training data!
adata_new_transformed = apply_alignment_model(
    model,
    adata_new_pca,  # Must have same n_features as training
    normalize_output=False,  # Set True for L2-normalized output
    device='cuda'
)

Notes
-----
- Model expects RAW features (same preprocessing as training)
- If training used PCA, new data must be projected to SAME PCA space
- L2-normalization is optional and done AFTER transformation
"""

import logging
from typing import Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import anndata as ad


# ===================== MoE HANG THAP THEO VI MOI TRUONG (LoRA-style), vong 59 =====================
# LY DO, SUY RA TU 11 NEGATIVE: hai co che duy nhat THANG (`cmix` +10.3% ARI, `bil` lech PAS
# -41.1% o 12/12) deu KHONG cham vao bai toan OT -- mot cai doi CHIEU DAC TRUNG di vao, mot cai
# doi DAU RA di ra. Chin co che cham vao bai toan OT (`tc`, `pm`, `kn`, `cf`, `grp`, `C_sp`,
# `uotsr`...) deu hoa hoac te. Voi 11 thi nghiem thi do khong con la trung hop.
#
# DONG CODE GIAI THICH: M-step dung MOT `nn.Linear` duy nhat cho MOI te bao. Nen moi cau truc
# RIENG TUNG TE BAO ma E-step kham pha ra deu bi chieu xuong mot phep affine roi mat. Day la van
# de NANG LUC cua lop gia thuyet, khong phai van de GIAM SAT -- va khi lop gia thuyet sai dang thi
# cai thien tin hieu giam sat KHONG giup gi. Chin negative kia deu la "cai thien giam sat".
#
# SINH HOC: meo ky thuat that su khong deu theo khong gian. Da do: chen chuc co thang dac trung
# r ~ 20 um (xenium -0.275, cosmx -0.139, stereoseq -0.267); hon 50% bin Visium HD nam o tran luoi
# con lai nam canh lo/khe; phan huy RNA trong FFPE phan bo thanh vung. Nen phep hieu chinh DUNG la
# affine THEO VUNG, va affine toan cuc la mo hinh SAI DANG.
#
# THOAT HAP THU BANG CAU TRUC: CORAL hap thu mot toan tu cot TOAN CUC (da do: thu mot chieu x10
# chi doi 0.0022 sau khop quay). Nhung phep tay trang cua CORAL la MOT phep dung chung cho moi te
# bao, nen mot TAP toan tu cot -- moi vi moi truong mot cai -- la row-dependent column operator,
# cung lop voi `bil`, khong hap thu duoc.
#
# HANG THAP LA BAT BUOC, khong phai trang tri: d=512 -> W day du 262k tham so; K=8 expert day du
# = 2.1M tham so huan luyen tren 4300 te bao sketch -> vo dinh hoan toan. Voi r=8: 2*d*r = 8192
# moi expert, K=8 -> 65k. Kha thi.
#
# DIEM-KHONG: USHER_MOE_K rong hoac 0 -> KHONG tao expert nao -> trung tung bit. Va ngay ca khi
# bat, A_k/B_k khoi tao 0 nen luc bat dau mo hinh dung bang affine toan cuc.
MOE_NHOM_T = None      # nhan vi moi truong moi te bao NGUON, thu tu features_source_all (= Fs[T])
MOE_THONG_KE = {"trung": 0, "truot": 0}   # dem lan cong khop / khong khop hang, de kiem duoc


GN_CUOI = None         # tham chieu toi `gn_g` cua model vua huan luyen, de run52 doc lai

# ---- vong 63: KENH NICHE vao DAU VAO cua Theta -----------------------------------------------
# `run20:71` dung `a = AnnData(X=Fs_rep[T])` -- embedding THUAN. `cmix` di vao qua
# `F_struct_src/F_struct_tgt`, tuc CHI vao ma tran cau truc C. Nen niche dinh hinh AI UNG VOI AI
# nhung chua bao gio dinh hinh TOA DO CUOI. Do dung la gioi han H12, va duong thoat ma tai lieu
# de xuat (MoE) da that bai vi nang luc + cong roi rac.
#
# Bat doi xung trong so lieu: CUNG mot dai luong, dang VECTOR LIEN TUC vao C (`cmix`) cho +10.3%
# ARI -- thang lon nhat cua du an; dang NHAN ROI RAC lam bien dieu kien thi chet ba lan (`kn` hoa,
# `moe` batch_v2 -8%, `gn` nhan hoan vi hon nhan that). Van de la CACH MA HOA.
#
#     y_u = W_0 F_u + b  +  W_nc (s . niche_u)
#
# Dang khoi cua mot phep tuyen tinh co dau vao rong hon [F_u (+) s.niche_u], nhung viet thanh so
# hang CONG de KHONG phai dung vao `run_usher`, va de Pi KHONG BI CHAM: noi `Fs` trong AnnData se
# doi ca chi phi OT -> lan voi `cmix`.
#
# KHONG CO CONG. Mot ma tran duy nhat dung chung moi te bao, nhan vector thanh phan loai te bao
# trong KHONG GIAN NHAN CHUNG (`comp` fit tren dich, predict ca hai ben). MoE that bai vi moi
# expert duoc tu do hoc rieng va dung tu do do de ma hoa meo cua assay; o day khong co "rieng".
#
# KHOI TAO W_nc = 0 -> dau ra trung tung bit. Nhung dau vao KHAC 0 nen
#     dL/dW_nc = (dL/dy) niche_u^T != 0
# -> KHONG roi vao bay A=B=0 cua MoE. s=0 cung cho diem khong, theo duong khac -> hai cach kiem cheo.
#
# BAI HOC TU `moe`/`gn` VE ANH XA HANG, va day la cho chung da sai:
#   `_lay_cong` chi khop khi len(MOE_NHOM_T) == so hang. Luc HUAN LUYEN so hang la tap "focused"
#   da gop (anh xa qua CHI_SO_NGUON_GOP, do dai bang no). Luc SUY DIEN `run20:93` ap model cho
#   `Fs_rep` tuc TOAN BO te bao nguon (45120), con MOE_NHOM_T chi dai n_T (22394) -> KHONG khop
#   -> `_du_moe` tra None -> phan du/he so KHONG duoc ap vao map luu ra.
#   Nen `nc` giu HAI duong rieng: `NC_MAT_ALL` dai n_source_all cho suy dien (khop do dai), va
#   `dat_niche(V)` dat tuong minh cho M-step. `NC_THONG_KE` dem de doc duoc tu log.
NC_MAT_ALL = None      # (n_source_all, k) comp_s cho TOAN BO te bao nguon -- dung o SUY DIEN
NC_MAT_T = None        # (n_T, k) comp_s[T] -- M-step anh xa qua CHI_SO_NGUON_GOP
NC_S = 0.0             # he so s
NC_THONG_KE = {"trung": 0, "truot": 0}
NC_CUOI = None         # tham chieu toi `nc_W` cua model vua huan luyen


def _nc_cauhinh():
    import os
    try:
        k = int(os.environ.get("USHER_NC_K", "0") or 0)
    except ValueError:
        k = 0
    return k if k > 0 else 0


def _gn_cauhinh():
    """`gn` -- HE SO THU NHAN THEO VI MOI TRUONG: mot VO HUONG cho moi niche, tong cong K so.

    Dong co: trong mo hinh sinh y = A_a(K_a z) * s_u, hai so hang dau da duoc xu ly (CORAL hap thu
    A_a; `bil`/`bw` cho K_a). Con `s_u` -- hieu suat thu nhan rieng tung te bao. Vong 55 bac bo
    MOT gia thuyet ve no (s_u doan duoc tu MAT DO khong gian), khong bac bo s_u. Dinh danh niche
    khong phai mat do: loi u, mo dem, vung tham nhiem mien dich khac nhau that su ve ham luong RNA,
    hieu suat co dinh va tham mang. Day la toan tu HANG (vo huong tung te bao) nen CORAL -- mot
    phep affine toan cuc -- khong hap thu duoc.

    VI SAO VO HUONG, KHONG PHAI HANG THAP: MoE (vong 59 cu) that bai vi phan du co d*r*K tham so,
    du cho de ma hoa DANH TINH ASSAY, va no da lam dung the -- batch_v2 tut 8% trong khi bio_v2
    phang; phat L2 chua duoc nhung co ve dung baseline. Bai hoc: them nang luc ma khong co rang
    buoc bat bien thi nang luc di ma hoa nhieu assay. `gn` chan nang luc tu goc: K vo huong (K=8
    -> TAM con so cho toan bo anh xa). Khong du cho chua danh tinh assay ke ca khi toi uu hoa
    muon the. It hon MoE ba bac do lon.

    DIEM-KHONG: USHER_GN_K rong hoac <=1 -> khong tao gi -> trung tung bit. Va g khoi tao = 1 nen
    luc bat dau dau ra cung trung tung bit, trong khi dL/dg = 2(Theta x g - ybar) . Theta x != 0
    -> KHONG roi vao diem yen ngua nhu lan truoc.
    """
    import os
    try:
        K = int(os.environ.get("USHER_GN_K", "0") or 0)
    except ValueError:
        K = 0
    return K if K > 1 else 0


def _moe_cauhinh():
    import os
    try:
        K = int(os.environ.get("USHER_MOE_K", "0") or 0)
        r = int(os.environ.get("USHER_MOE_R", "8") or 8)
    except ValueError:
        K, r = 0, 8
    return (K, r) if (K > 1 and r > 0) else (0, 0)


class FeatureTransform(nn.Module):
    """Feature transform with optional residual connection.

    - If hidden_dim is None: Simple linear transformation W(x) = Ax + b
    - If hidden_dim is set: Non-linear MLP with residual connection (when input_dim == output_dim)

    Residual connection learns the DIFFERENCE: x + ΔW(x) = target
    This is better for batch correction where source and target are similar.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.use_residual = False

        # MoE hang thap theo vi moi truong. K <= 1 -> khong tao gi -> hanh vi y nguyen.
        self.moe_K, self.moe_r = _moe_cauhinh()
        self.gn_K = _gn_cauhinh()
        self.nc_k = _nc_cauhinh()
        self._nc = None
        if self.nc_k:
            self.nc_W = nn.Parameter(torch.zeros(output_dim, self.nc_k))
        self.cong_K = max(self.moe_K, self.gn_K)   # gate dung chung; clamp theo K THAT SU dang bat
        self._cong = None
        if self.gn_K:
            self.gn_g = nn.Parameter(torch.ones(self.gn_K))
        if self.moe_K:
            # A_k: (K, r, input_dim), B_k: (K, output_dim, r).
            #
            # KHOI TAO: A ngau nhien, B = 0. KHONG duoc dat CA HAI bang 0 -- do la bay kinh dien
            # cua LoRA va toi da roi vao no. Du thua la B(Ax), nen
            #     dL/dA = B^T (dL/dy) x^T = 0  khi B = 0
            #     dL/dB = (dL/dy) (Ax)^T   = 0  khi A = 0
            # Ca hai gradient bang 0 chan chan -> diem yen ngua CHET, mo hinh khong bao gio roi
            # duoc A=B=0 -> dau ra trung tung bit voi affine toan cuc, KHONG loi, KHONG canh bao.
            # Da do: vong 59 lan dau cho 5 tag trung nhau tuyet doi vi dung chuyen nay.
            #
            # Voi A ~ N(0, 1/sqrt(d)) va B = 0: tich B(Ax) = 0 nen DIEM-KHONG VAN DUNG TUNG BIT,
            # nhung dL/dB = (dL/dy)(Ax)^T != 0 -> B dich -> roi A co gradient. Day la khoi tao
            # chuan cua LoRA.
            self.moe_A = nn.Parameter(torch.randn(self.moe_K, self.moe_r, input_dim)
                                      / float(input_dim) ** 0.5)
            self.moe_B = nn.Parameter(torch.zeros(self.moe_K, output_dim, self.moe_r))

        if hidden_dim is None:
            # Simple linear transformation
            self.net = nn.Linear(input_dim, output_dim, bias=True)
        else:
            # Non-linear MLP: input -> hidden -> output
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            )

    def dat_niche(self, V):
        """Dat MA TRAN niche cho DUNG cac hang se di qua `forward` ngay sau day (dung o M-step)."""
        self._nc = None if V is None else torch.as_tensor(np.asarray(V, np.float32))

    def _du_nc(self, x):
        """W_nc (s . niche_u). Tra None neu khong khop duoc hang -- va DEM lan truot."""
        V = self._nc
        if V is None or V.shape[0] != x.shape[0]:
            V = (torch.as_tensor(np.asarray(NC_MAT_ALL, np.float32))
                 if NC_MAT_ALL is not None and len(NC_MAT_ALL) == x.shape[0] else None)
        if V is None or V.shape[1] != self.nc_k:
            NC_THONG_KE["truot"] += 1
            return None
        NC_THONG_KE["trung"] += 1
        return float(NC_S) * (V.to(x.device, torch.float32) @ self.nc_W.t())

    def phat_nc(self):
        if not self.nc_k:
            return torch.zeros((), device=next(self.parameters()).device)
        return self.nc_W.pow(2).sum() / float(self.nc_k)

    def dat_cong(self, nhom_hang):
        """Dat nhan vi moi truong cho DUNG cac hang se di qua `forward` ngay sau day."""
        self._cong = None if nhom_hang is None else torch.as_tensor(
            np.asarray(nhom_hang, np.int64)).reshape(-1)

    def _lay_cong(self, n, device):
        """Uu tien gate da dat ro rang; neu khong, dung MOE_NHOM_T khi do dai khop so hang.

        Nho duong thu hai ma KHONG phai va `run_usher.py`: luc suy dien, model duoc ap cho TOAN BO
        te bao nguon (len = n_T) va MOE_NHOM_T cung co do dai n_T.
        """
        g = self._cong
        if g is None or g.numel() != n:
            g = (torch.as_tensor(np.asarray(MOE_NHOM_T, np.int64)).reshape(-1)
                 if MOE_NHOM_T is not None and len(MOE_NHOM_T) == n else None)
        if g is None:
            MOE_THONG_KE["truot"] += 1
            return None
        MOE_THONG_KE["trung"] += 1
        return g.to(device).clamp_(0, self.cong_K - 1)

    def _du_moe(self, x):
        """sum_k 1[nhom(u)=k] * B_k A_k x  -- cong cung (one-hot). Tra 0 neu khong co gate."""
        g = self._lay_cong(x.shape[0], x.device)
        if g is None:
            return None
        h = torch.einsum("krd,nd->nkr", self.moe_A, x)        # (n, K, r)
        h = h.gather(1, g.view(-1, 1, 1).expand(-1, 1, self.moe_r)).squeeze(1)   # (n, r)
        Bk = self.moe_B.index_select(0, g)                    # (n, out, r)
        return torch.einsum("nor,nr->no", Bk, h)

    def phat_gn(self):
        """Phat co lai ve 1. lam -> vo cung  <=>  ve dung affine toan cuc."""
        if not self.gn_K:
            return torch.zeros((), device=next(self.parameters()).device)
        return (self.gn_g - 1.0).pow(2).sum() / self.gn_K

    def phat_moe(self):
        """Hinh phat co lai (shrinkage) tren tham so expert. lam -> inf  <=>  ve affine toan cuc."""
        if not self.moe_K:
            return torch.zeros((), device=next(self.parameters()).device)
        return (self.moe_A.pow(2).sum() + self.moe_B.pow(2).sum()) / self.moe_K

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            # Residual connection: learn the difference/correction
            # x + ΔW(x) where ΔW is the learned correction
            y = x + self.net(x)
        else:
            # Standard: learn full transformation
            y = self.net(x)
        if self.moe_K:
            d = self._du_moe(x)
            if d is not None:
                y = y + d
        if self.nc_k:
            global NC_CUOI
            NC_CUOI = self.nc_W                  # gan THAM CHIEU, khong copy
            d = self._du_nc(x)
            if d is not None:
                y = y + d
        if self.gn_K:
            global GN_CUOI
            GN_CUOI = self.gn_g                  # gan THAM CHIEU, khong copy -> khong dong bo GPU
            g = self._lay_cong(x.shape[0], x.device)
            if g is not None:
                y = y * self.gn_g.index_select(0, g).unsqueeze(1)
        return y

    def init_identity(self):
        """
        Initialize linear layer weights to identity matrix (diagonal ones) and bias to zero.

        For linear layer:
        - If input_dim == output_dim: Initialize W as identity matrix (diagonal ones)
        - If input_dim != output_dim: Initialize W as identity for min(input_dim, output_dim), rest as zeros
        - Bias is always initialized to zero

        For MLP:
        - Initialize the LAST linear layer to identity (if possible)
        - This makes the initial transformation close to identity

        This is useful when source and target are already similar and we want to learn
        small corrections rather than a completely new transformation.
        """
        with torch.no_grad():
            if isinstance(self.net, nn.Linear):
                # Simple linear layer
                weight = self.net.weight  # (output_dim, input_dim)
                bias = self.net.bias

                # Initialize to identity (diagonal ones)
                nn.init.zeros_(weight)
                min_dim = min(self.input_dim, self.output_dim)
                for i in range(min_dim):
                    weight[i, i] = 1.0

                # Zero bias
                nn.init.zeros_(bias)

                logging.info(f"Initialized linear layer to identity (W: {weight.shape}, diagonal ones for min_dim={min_dim})")

            elif isinstance(self.net, nn.Sequential):
                # MLP: Initialize the LAST linear layer to identity
                last_linear = None
                for m in reversed(list(self.net.modules())):
                    if isinstance(m, nn.Linear):
                        last_linear = m
                        break

                if last_linear is not None:
                    weight = last_linear.weight  # (output_dim, hidden_dim)
                    bias = last_linear.bias

                    # Initialize to identity (if square) or zeros
                    nn.init.zeros_(weight)
                    min_dim = min(weight.shape[0], weight.shape[1])
                    for i in range(min_dim):
                        weight[i, i] = 1.0

                    # Zero bias
                    nn.init.zeros_(bias)

                    logging.info(f"Initialized MLP last layer to identity (W: {weight.shape}, diagonal ones for min_dim={min_dim})")
                else:
                    logging.warning("No linear layer found in MLP for identity initialization")

    def init_random(self):
        """Initialize with Xavier/Kaiming random initialization.

        Better for when source and target have different distributions,
        such as in spatial alignment tasks.
        """
        with torch.no_grad():
            if isinstance(self.net, nn.Linear):
                # Xavier uniform initialization
                nn.init.xavier_uniform_(self.net.weight)
                nn.init.zeros_(self.net.bias)
                logging.info(f"Initialized linear layer with Xavier uniform: {self.net.weight.shape}")

            elif isinstance(self.net, nn.Sequential):
                # Initialize all linear layers in MLP
                for m in self.net.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_uniform_(m.weight)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)
                logging.info(f"Initialized MLP layers with Xavier uniform")


def _to_dense_float32(x) -> np.ndarray:
    """Convert sparse or dense array to dense float32."""
    if hasattr(x, "toarray"):
        return x.toarray().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def save_alignment_model(
    model: FeatureTransform,
    save_path: str,
    feature_mean: Optional[torch.Tensor] = None,
    feature_std: Optional[torch.Tensor] = None,
    gene_names: Optional[list] = None
):
    """
    Save trained alignment model to disk.

    Parameters
    ----------
    model : FeatureTransform
        Trained model from align_features_sinkhorn
    save_path : str
        Path to save the model (e.g., 'model.pt')
    feature_mean : torch.Tensor, optional
        Mean per feature column used for standardization (from align_features_sinkhorn)
        None if cosine metric was used
    feature_std : torch.Tensor, optional
        Std per feature column used for standardization (from align_features_sinkhorn)
        None if cosine metric was used
    """
    save_dict = {
        'model_state_dict': model.state_dict(),
        'input_dim': model.input_dim,
        'output_dim': model.output_dim,
        'use_residual': model.use_residual,
        'feature_mean': feature_mean.cpu() if feature_mean is not None else None,
        'feature_std': feature_std.cpu() if feature_std is not None else None,
        'gene_names': gene_names,
    }

    torch.save(save_dict, save_path)

    if feature_mean is not None and feature_std is not None:
        logging.info(f"Model saved to {save_path} (with feature scaler)")
    else:
        logging.info(f"Model saved to {save_path} (no scaler - cosine metric)")


def load_alignment_model(load_path: str, device: Optional[str] = None, hidden_dim: Optional[int] = None):
    """
    Load trained alignment model from disk.

    Parameters
    ----------
    load_path : str
        Path to saved model (e.g., 'model.pt')
    device : str, optional
        Device to load model to ('cuda' or 'mps')

    Returns
    -------
    model : FeatureTransform
        Loaded model ready for inference
    feature_mean : torch.Tensor or None
        Mean per feature column for standardization (None if not used)
    feature_std : torch.Tensor or None
        Std per feature column for standardization (None if not used)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps"

    checkpoint = torch.load(load_path, map_location=device)

    # Reconstruct model architecture
    model = FeatureTransform(
        input_dim=checkpoint['input_dim'],
        output_dim=checkpoint['output_dim'],
        hidden_dim=hidden_dim  # Will be inferred from state_dict
    )

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Load scaler (if present)
    feature_mean = checkpoint.get('feature_mean', None)
    feature_std = checkpoint.get('feature_std', None)
    gene_names = checkpoint.get('gene_names', None)

    if feature_mean is not None and feature_std is not None:
        feature_mean = feature_mean.to(device)
        feature_std = feature_std.to(device)
        logging.info(f"Model loaded from {load_path} to {device} (with feature scaler)")
    else:
        logging.info(f"Model loaded from {load_path} to {device} (no scaler - cosine metric)")

    return model, feature_mean, feature_std, gene_names


def apply_alignment_model(
    model: FeatureTransform,
    adata_new: ad.AnnData,
    feature_mean: Optional[torch.Tensor] = None,
    feature_std: Optional[torch.Tensor] = None,
    normalize_output: bool = False,
    device: Optional[str] = None,
    gene_names: Optional[list] = None
) -> ad.AnnData:
    """
    Apply trained alignment model to new data.

    Parameters
    ----------
    model : FeatureTransform
        Trained model from align_features_sinkhorn or load_alignment_model
    adata_new : ad.AnnData
        New data to transform (MUST be in same space as training data)
        - Same PCA/feature space (same number of features)
        - Same preprocessing as training data
    feature_mean : torch.Tensor, optional
        Mean per feature column for standardization (from load_alignment_model)
        None if model was trained with cosine metric
    feature_std : torch.Tensor, optional
        Std per feature column for standardization (from load_alignment_model)
        None if model was trained with cosine metric
    normalize_output : bool
        Whether to L2-normalize the output (default: False)
        Set to True if you need normalized features for downstream distance computation
    device : str, optional
        Device to use ('cuda' or 'mps')

    Returns
    -------
    adata_transformed : ad.AnnData
        AnnData with transformed features in .X

    Notes
    -----
    - Input data (adata_new.X) should be RAW features (same as training)
    - If training data was PCA, new data should be projected to same PCs
    - If feature_mean/feature_std are provided (euclidean metric):
      1. Input is standardized
      2. Model is applied in standardized space
      3. Output is unstandardized back to original scale
    - If feature_mean/feature_std are None (cosine metric):
      Model is applied directly without standardization

    Example
    -------
    >>> # Load model with scaler
    >>> model, feature_mean, feature_std = load_alignment_model('alignment_model.pt', device='cuda')
    >>>
    >>> # Apply to new data (must be in same PCA space!)
    >>> adata_new_transformed = apply_alignment_model(
    ...     model,
    ...     adata_new_pca,
    ...     feature_mean=feature_mean,
    ...     feature_std=feature_std,
    ...     normalize_output=False,
    ...     device='cuda'
    ... )
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps"

    model.to(device)
    model.eval()

    # Move scaler to device if provided
    if feature_mean is not None:
        feature_mean = feature_mean.to(device)
    if feature_std is not None:
        feature_std = feature_std.to(device)

    # Load and convert data
    X_new = _to_dense_float32(adata_new.X)
    features_new = torch.from_numpy(X_new).to(device)

    # Check dimensions
    if features_new.shape[1] != model.input_dim:
        raise ValueError(
            f"Input dimension mismatch: model expects {model.input_dim} features, "
            f"but data has {features_new.shape[1]} features. "
            f"Ensure new data is in the same PCA/feature space as training data."
        )

    # Transform with optional standardization
    with torch.no_grad():
        if feature_mean is not None and feature_std is not None:
            # Euclidean metric: standardize → transform → unstandardize
            from m_step_utils import standardize_features, unstandardize_features

            features_std = standardize_features(features_new, feature_mean, feature_std)
            features_transformed_std = model(features_std)
            features_transformed = unstandardize_features(features_transformed_std, feature_mean, feature_std)

            logging.info("Applied model with feature standardization (euclidean metric)")
        else:
            # Cosine metric: direct transformation
            features_transformed = model(features_new)
            logging.info("Applied model without standardization (cosine metric)")

        # Optional L2 normalization
        if normalize_output:
            features_transformed = F.normalize(features_transformed, p=2, dim=1)

    # Create output AnnData
    adata_transformed = ad.AnnData(
        X=features_transformed.cpu().numpy(),
        obs=adata_new.obs.copy(),
        var=pd.DataFrame(index=[f'feature_{i}' for i in range(features_transformed.shape[1])])
    )

    logging.info(f"Transformed {features_new.shape[0]} cells: {features_new.shape[1]} → {features_transformed.shape[1]} features")
    if normalize_output:
        logging.info("  Output L2-normalized")

    return adata_transformed
