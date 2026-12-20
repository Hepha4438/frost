# Đối chiếu cấu hình chạy: kernel gốc vs release (bản 2, sửa lỗi bản 1)

2026-12-19. Trạng thái: **chờ duyệt từng kernel**. Chưa đẩy kernel nào sau chỉ thị (07a2 v2 đã đẩy trước chỉ thị, đang chạy).
Cách trích: `audit/extract_run_config.py` đọc `kernel-metadata.json`, mọi cell code của .ipynb, **nối dòng tiếp `\`** rồi lấy đủ lệnh `!...` (bản 1 chỉ lấy dòng cuối nên sót;
đã sai ở 06 và 07b). Nguồn mỗi giá trị ghi dạng `notebook:cellN`. Đường dẫn gốc: `downstream/imputation/notebooks/rescore_NNN/…`,
`downstream/imputation/notebooks/coad_oop/161-imp-coad-oop.ipynb`, `downstream/malignant/kaggle/162x_*/…`, `kaggle_push/<thư mục>/…`.

## 0. Hồ sơ ngắn các kernel đã trùng bit (00–04c)

Kết quả đối chiếu đã có: trùng bit (|Δ| = 0 trên .npy fp16) trừ khi ghi khác. "Thread env gốc" lấy từ cell lệnh chạy của kernel gốc.

| Release | Kernel gốc (nguồn số) | GPU gốc | Thread env gốc (OMP/MKL/OPENBLAS) | Release hiện tại | Kết quả |
|---|---|---|---|---|---|
| 00 setup | không có | - | - | - | không đối chiếu số |
| 01a | `spatch-coad`, `spatch-coad-lite`, `03a-scgpt-emb` (hepha4438) | chưa trích | chưa trích | prep, không BLAS nặng | trùng bit (lite, niche, emb) |
| 01b1 / 01b2 | `26a-usher` / `26b-usher` (OV), `27a-usher` / `27b-usher` (HCC) | chưa trích | chưa trích | tải + prep, không đặt | trùng bit (lite, niche, emb) |
| 01c | `77e-usher` (NSCLC), `136-tma-*-prep`, `141-*-prep` | `p_hrtah1`, `136ovarian`, `141t1crc`: không GPU | không đặt (`thr` rỗng) | không đặt | trùng bit |
| 01d | `136-*-prep`, `141-*-prep` (TMA gate) | không GPU | không đặt | không đặt | trùng bit |
| 02 baselines | không có kernel riêng: baseline tính trong `run45.base_map` của 143/144 | CPU | 4/4/4 (`143a-usher:cell6`) | CPU, chưa đặt | **chưa so bit** (so ở 05a) |
| 03a | `38d-usher`, `38e-usher`, `138-hrt{ah1,av14,d8,ah6}-orig` | T4 | 4/4/4 (`38d-usher:cell8`, `138-hrtah1-orig:cell8`) | subprocess có 4/4/4 (v2) | 8/8 trùng bit |
| 03b1/2/3 | `38a-usher` / `38b-usher` / `38c-usher` | T4 | 4/4/4 (`38a-usher:cell8`) | subprocess có 4/4/4 | 4/4 + 4/4 + 4/4 trùng bit |
| 03c | `138-t1crc-orig`, `138-tmaovarian-orig`, `138-tmaprostate-orig` | T4 | 4/4/4 (`138-t1crc-orig:cell8`) | subprocess có 4/4/4 | trùng bit (trước tiếp quản) |
| 04a | `78d-usher` / `77d` (DLPFC), `77e` (NSCLC) | T4 | 4/4/4 (cùng họ 78*, `78a-usher:cell48`) | in-process, không đặt | trùng bit |
| 04a_cpu | `137-hrt*-map` (bản CPU `minh0003/137-hrtah1-map`, `enable_gpu=false`) | CPU | 4/4/4 (`137-hrtah1-map:cell48`) | subprocess 4/4/4 | trùng bit (hrtah1 lệch do CPU Kaggle; diag `frost-diag-hrtah1c-orig` xác nhận) |
| 04b1/2/3 | `78a-usher` / `78b-usher` / `78c-usher` | T4 | 4/4/4 (`78a-usher:cell48`) | in-process, không đặt | 12/12 trùng bit |
| 04c | `137-t1crc-map`, `137-tmaovarian-map`, … | T4 | 4/4/4 (`137-t1crc-map:cell48`) | in-process, không đặt | trùng bit |

Ghi chú: các notebook release in-process (04a, 04b*, 04c) trùng bit dù không đặt thread env; vẫn sẽ chuyển sang subprocess ở lượt đóng băng để đúng yêu cầu.

## 1. 07a — số imputation trong bài lấy từ đâu

`reference_data/pair_seed_level_summary.csv` giống từng byte `downstream/imputation/results/rescore_frost_usher/pair_seed_level_summary.csv`
(kiểm bằng `cmp`). Số cell + bin100 + bin200 của bài lấy từ **15 kernel rescore 177–193**, không phải 165/167.
Chạy lại hôm nay code gốc 165 (hrtav14) và 167 (lung13) cho kết quả trùng bit bảng tham chiếu cell-level (FROST 0.045130 và 0.129784).
186/189 là bản lỗi, bị 192/193 thay (`results/rescore_frost_usher/sched.py`).

| Cặp (pair_id release) | Rescore | Tài khoản | GPU | kernel_sources | dataset_sources | R_MAX_UM |
|---|---|---|---|---|---|---|
| coad:cosmx6k/pca | 177 | hepha4438 | T4 | spatch-coad, 03a-scgpt-emb, 04b-depth-marker | spatch-coad-lite | 100 |
| coad:stereoseq/scgpt | 192 | minh0003 | T4 | như trên | spatch-coad-lite, scgpt-spatial-v1 | 100 |
| coad:visiumhd_ff/scgpt | 183 | minh0003 | T4 | như trên | spatch-coad-lite, scgpt-spatial-v1 | 100 |
| coad:visiumhd_ffpe/pca | 180 | hepha3107 | T4 | như trên | spatch-coad-lite | 100 |
| dlpfc151509/scgpt | 178 | hepha4438 | T4 | 77d-usher | scgpt-spatial-v1 | 200 |
| dlpfc151672/scgpt | 181 | hepha3107 | T4 | 77d-usher | scgpt-spatial-v1 | 200 |
| hcc:cosmx6k/pca | 187 | minhminhminh0005 | T4 | 27a/27b/27c-usher | không | 100 |
| hrtah1:q/pca | 182 | ngovuminh00060006 | T4 | 150-hrtah1-prep | không | 200 |
| hrtav14:q/pca | 188 | minhminhminh0005 | T4 | 150-hrtav14-prep | không | 200 |
| hrtd8:q/pca | 190 | minhminhminh0005 | T4 | 150-hrtd8-prep | không | 200 |
| lung13/pca | 191 | ngovuminh00060006 | T4 | 77e-usher | không | 100 |
| ov:stereoseq/scgpt | 193 | minhminhminh0005 | T4 | 26a/26b/26c-usher | scgpt-spatial-v1 | 100 |
| ov:visiumhd_ffpe/scgpt | 184 | minh0003 | T4 | 26a/26b/26c-usher | scgpt-spatial-v1 | 100 |
| tmaovarian:cosmx/pca | 179 | hepha4438 | T4 | 136-tma-ovarian-prep | không | 100 |
| tmaprostate:cosmx/pca | 185 | hepha3107 | T4 | 136-tma-prostate-prep | không | 100 |

### 1.1 Tham số (nguồn giá trị gốc: `rescore_191/191-rescore-fu-lung13-pca.ipynb` cell1 = khối os.environ, cell5 = lệnh chạy; 177–193 giống nhau)

| Tham số | Gốc | Release 07a v1 | Release 07a v2 (07a2 đang chạy) | Đề xuất |
|---|---|---|---|---|
| OMP/MKL/OPENBLAS_NUM_THREADS, NN_JOBS | 4/4/4, NN_JOBS=4 trên dòng lệnh `python -u imp_runner.py` (cell5) | không đặt | đặt trong cell sau khi numpy nạp + `threadpool_limits(4)` | chạy phần tính trong **subprocess mới** với env 4/4/4 + NN_JOBS=4 ngay từ đầu |
| SKETCH | 4300 (cell1), mặc định `run05c.SKETCH`=4300 | stage1 và upstream 4300 (`config.py:41,71`) | như v1 | giữ |
| USHER_ITERS, N_ITERS | 25, 10 (cell1) | 25, 10 (`config.py`) | như v1 | giữ |
| MAX_T/MAX_H/N_Q_EVAL | 8600/10000/10000 | mặc định hàm | như v1 | giữ, truyền tường minh |
| N_REF, MIN_DET, FINAL_FLOOR | 20000, 0.05, 200 | 20000, 0.05, floor=200 | như v1 | giữ |
| BIN_SIZES_UM, MIN_CELLS_BIN, XY_UM_SCALE | 100,200, 5, 1.0 | 100,200, 5, không nhân | như v1 | giữ |
| R_MAX_UM | 200 (DLPFC, Heart), 100 còn lại (cell1, mỗi kernel) | cùng quy tắc theo tissue | như v1 | giữ |
| RESCORE_ONLY | 1 | methods=("usher","frost") | như v1 | giữ |
| IMP_SEEDS | 0,1,2 | seed 0 | seed 0 | giữ (số seed 0 của release là chuẩn) |
| IMP_KS | 10 | 10 | 10 | giữ |
| RESUME | 1 | không có | không có | không ảnh hưởng số |
| enable_gpu / machine | true / T4 | true / T4 | true / T4 | giữ |
| pip | `pip install -q pot "anndata>=0.10,<0.12" scib-metrics` (cell1) | cài khi thiếu import | như v1 | in `pip freeze` đầu log |
| Dữ liệu | lite + full (`scen1_*_lite`, `scen1_*`, `spatch_*`) | lite + full từ kernel 01*; dataset ccby | v2 in `full_q/full_r` | chờ dòng in |
| USHER / FROST stage 1, stage 2 | `usher_orig` subprocess; `R31.usher_struct`; `compute_frost_105_postproc` (gate cuda, fast) | `run_upstream_usher`; `run_frost_stage1`; `apply_frost_105(gate_device="auto", fast_gate=True)` | như v1 | đã đối chiếu tĩnh từng bước, khớp |

Nguyên nhân 07a2 lệch (lung13 FROST cell PCC +0.0104; Heart ≤0.003; USHER ≤0.0013): **chưa chốt**. Giả thuyết: thread env (nhất là USHER), niche từ lite nếu `full_q/full_r` None.

## 2. 07b — OOP COAD (bản 1 sai, đã sửa)

Gốc: `downstream/imputation/notebooks/coad_oop/161-imp-coad-oop.ipynb` (hepha4438/161-imp-coad-oop), `enable_gpu=true`, T4.
Lệnh (cell5): `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NN_JOBS=4 PYTHONUNBUFFERED=1 python -u imp_coad_oop.py`. Env (cell1): TISSUE=coad, TARGET_ASSAY=xenium5k,
COMBOS_ALL=cosmx6k/pca,visiumhd_ffpe/pca, RESUME=1. Sources: spatch-coad, 03a-scgpt-emb, 04b-depth-marker, 38a-usher, 78a-usher; dataset spatch-coad-lite.
Tham số trong `downstream/imputation/src/imp_coad_oop.py`: KS=5,10,15,30 (dòng 34), SEEDS=[0,1,2] (35), BIN_UMS=(200,100) (36), MIN_CELLS_BIN=5 (37), MIN_DET_OOP=0.05 (38).

| Mục | Gốc | Release 07b hiện tại | Lệch / việc phải làm |
|---|---|---|---|
| Phần cứng | GPU T4 | CPU | đổi sang T4 |
| Thread env | 4/4/4 + NN_JOBS=4 trên dòng lệnh | không đặt | subprocess với env |
| KS, MIN_DET, bin, MIN_CELLS | 5,10,15,30; 0.05; 200,100; 5 | giống | khớp |
| usher | `38a-usher/out23n/cosmx6k_pca_usher_orig_s{0,1,2}.npy` | `coad__cosmx6k_pca__USHER_s0.npy` (03b1, trùng bit với 38a) | khớp ở seed 0 |
| frost_em, frost | tính lại từ `78a-usher/out23grp/cosmx6k_pca_eb0_s*.npy` bằng `compute_frost_105_postproc`: gate cuda, fast (`d5_fast=True`), r_max=100, xy đăng ký KHÔNG áp (lite xy thô) | đọc `FROST_1.0_s0.npy`, `FROST_1.0.5_s0.npy` từ 04b1 (gate fast=False, CPU) | **phải tính lại từ eb0 bằng `apply_frost_105(fast_gate=True, device="auto")`** như gốc |
| raw/center/coral/mnn_ref | `M.base_center`, `R23C.coral`, `R16.mnn_ref_correction` | tương đương (align_*) | khớp (kiểm bằng 08) |
| Hạt giống floor_rand | RandomState(0) | giống | khớp |

## 3. 06 — Malignant (bản 1 sai, đã sửa)

Gốc: `downstream/malignant/kaggle/162a..162e` (CPU, `enable_gpu=false`) tính lại; USHER s0 cho OV/HCC/NSCLC lấy từ 161a–161g (T4).
Lệnh (162a cell5, nối dòng): `bash -lc 'set -o pipefail; cd /kaggle/working && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NN_JOBS=4 PYTHONUNBUFFERED=1 SMOKE=0 TISSUE=… PATCH_SEEDS=0,1,2 R_MAX_UM=100 R17_CUNG=1 D5_FAST=1 D5_LAMS=0,0.01,0.1,1,3,10,30,100 OUT_DIR_MALIG=/kaggle/working/out_malig N_BOOT=2000 python -u run_downstream_malignant.py'`.
Giống nhau ở 162b (coad), 162c (ov), 162d (hcc), 162e (cvt1crc, `R_MAX_UM=100`).
161a–161g (`161a-malig-ov-usher-s0a:cell6`): `OMP/MKL/OPENBLAS=4 RESUME=1 … run38.py`, MODE26=maps, BRANCH38=b1, N_ITERS38=25, SEEDS38=0, EPS38=0.05, HIDDEN38=512.

| Mục | Gốc (`run_downstream_malignant.py`) | Release 06 | Việc phải làm |
|---|---|---|---|
| Thread env | 4/4/4, NN_JOBS=4 (162a:cell5) | không đặt | subprocess với env |
| FROST_EM, FROST_105 | tính lại từ `*_eb0_s{sd}.npy`: `R23C.coral`, rồi `compute_frost_105` (D5_FAST=1, `gate_cache` dùng chung cả lần chạy, `R_MAX_UM=100`, `d5_lams` 8 giá trị, xy/total_counts từ lite obs) (`compute_frost_105` dòng 172, `gate_cache = {}` dòng 1502, gọi dòng 1594) | đọc `FROST_1.0_s0.npy`, `FROST_1.0.5_s0.npy` từ 04* (fast_gate=False) | tính lại từ eb0 (04* eb0_s0 trùng bit 78*) bằng `apply_frost_105(fast_gate=True, device="cpu", r_max_um=100)`, `gate_cache` dùng chung |
| USHER s0 | `161a..161g` (T4) rồi `38*`, `138-*` | map từ 03* (trùng bit 38*) | giữ; kiểm trùng bit 161* ở bước 08 |
| Seeds | PATCH_SEEDS=0,1,2 (SEEDS) | seed 0 | giữ (số seed 0 của release là chuẩn) |
| N_BOOT | 2000 (env) | `n_boot=2000` | khớp |
| FINAL_FLOOR | 200 | n/a (đọc map) | khớp |
| R17_CUNG=1 | có | không tương ứng | kiểm tác dụng (cung = niche khoảng cách? xem `run17.py`) trước khi đẩy |
| GPU | CPU | CPU | khớp |

## 4. 05a và 05b

05a: số per-seed từ `143a..143e` và `144-*-base`: **CPU** (`enable_gpu=false`), lệnh (`143a-usher:cell6`, `144-hrtah1-base:cell6`):
`OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 RESUME=1 … python -u run45.py`.
Env (`143a-usher:cell1`): ONLY_PART=B, ALPHA_TAG=eb0, PART_B_ARMS=pre@0,nocoral@0, R_MAX_UM=100 (DLPFC và Heart: 200), K_SPATIAL=15, PATCH_SEEDS=0.
Release 05a: CPU, chưa đặt thread env → subprocess 4/4/4.

05b: gate 86 hàng của bài (`reference_data/gate_86rows.csv`, 57 thư mục) lấy từ `143a..e` (`tmp_w143_*`: 27 hàng), `133c/l/o/y` (`tmp133*`: 8 hàng), `137-*-d5` (`tmp_s_*`: 36 hàng) và `tmp_g_*` (15 hàng; nguồn xem mục 6); tất cả **CPU**,
lệnh `OMP/MKL/OPENBLAS=4 … RESUME=1 python -u run45.py` (`133c-cvcolorectal-d5:cell6`, `137-hrtah1-d5:cell6`), ONLY_PART=B, PART_B_ARMS=pre@0, ALPHA_TAG=ce,
D5_LAMS=0,0.01,0.1,1,3,10,30,100 (`133c:cell1`), R_MAX_UM=100 (Heart 200). `D5_FAST` mặc định rỗng trong `run45.py:163` nên gate tính đủ 8 lambda.
Release 05b: gate `fast=False`, `device="cpu"`, nhưng kernel `enable_gpu=true` và chưa đặt thread env; `kernel_sources` dựng sẵn còn 01b gộp đã xoá.
Việc phải làm: tắt GPU, đổi nguồn sang 01b1 + 01b2, subprocess với env 4/4/4. Bản 05b cũ đang chạy; khi dừng sẽ kiểm số cohort và dòng `[SKIP]` so với `gate_86rows.csv`.

## 5. Cột "env dòng lệnh chính xác" của từng kernel gốc (builder lấy đúng cột này)

| Kernel gốc | Dòng lệnh (file:cell) | OMP/MKL/OPENBLAS | NN_JOBS | PYTHONUNBUFFERED | RESUME | Release dùng |
|---|---|---|---|---|---|---|
| `143a..e-usher`, `144-*-base` (05a) | `143a-usher:cell6`, `144-hrtah1-base:cell6` | 4/4/4 | không | 1 | 1 | `ENV_RUN45` (02, 05a, 05b) |
| `133c/l/o/y`, `137-*-d5` (05b) | `133c-cvcolorectal-d5:cell6`, `137-hrtah1-d5:cell6` | 4/4/4 | không | 1 | 1 | `ENV_RUN45` |
| `162a..e` (06) | `162a:cell5` | 4/4/4 | 4 | 1 | không | `ENV_MALIG` |
| `161a..g` (USHER s0, 03*) | `161a-malig-ov-usher-s0a:cell6` | 4/4/4 | không | không | 1 | 03* đã dùng 4/4/4 |
| `161-imp-coad-oop` (07b), rescore `177..193` (07a) | `161-imp-coad-oop:cell5`, rescore cell lệnh | 4/4/4 | 4 | 1 | 1 | `ENV_IMP` |

Cell 1 của từng kernel gốc đặt biến cờ; ánh xạ sang code release (phần bản đồ eb0 do 04* tạo, 04* dùng `fast_gate=False`, 8 lambda):

| Cờ gốc (`run45.py` l.159-175) | Kernel đặt | Tương ứng release |
|---|---|---|
| `TRN6=1` (D5: NCA group-lasso, ngp/ngps/ngpl) | 133*, 137-*-d5 | `frost.stage2.fit_nca_microenv_gate` (8 lambda `D5_LAMS`, `nca_rel_tol=1.005`, `fast=False` ở 04*/05b; `fast=True` ở 06/07a/07b như `D5_FAST=1`) |
| `R17_CUNG=1` (kNN đôi trong metric đã học) | 133*, 137-*-d5, 162* | `gate["kt"]` + `gate["sa"]` dùng ở `apply_frost_105` (stage2.py l.304) |
| `CCV6=1` (khoá phương sai theo lớp + khoá nhãn) | 133*, 137-*-d5 | khối moment + label lock trong `apply_frost_105` (clip `np.clip(...,lo_clip,hi_clip)` l.332, trọng số `ngpl_max_w` l.315) |
| `ALPHA_TAGS=eb0` | 133*, 137-*-d5 | bản đồ `...__eb0_s0.npy` từ `run_frost_stage1` (04*) |
| `ALPHA_TAGS=b_raw,b_center,b_coral,b_mnnref` | 143a | `align_raw/center/coral/mnn_ref` trong `frost/baselines.py` (02) |
| `D5_LAMS` 8 giá trị | 133*, 137-*-d5, 162* | `config.FROST_HYPERPARAMS["stage2"]` |

## 6. Nguồn của 15 hàng `tmp_g_*` (chưa chứng minh được tuyệt đối)

`paper/notes/facts_frost105.md:287` và `notebook_catalog.csv:20` xếp `tmp_g_*` cùng nhóm `137-*-d5` & `133{c,l,o,y}` (`tmp_s_*`, `tmp_g_*`, `tmp133*`). Tên thư mục output do người dùng tải về đặt, nên không có chuỗi `tmp_g_` trong code notebook.
Khớp theo tên: cả 12 thư mục `tmp_g_{crc1,crc2,t1brc,t1nsclc,t1ov,t2renal,t2scc,t2bladder,t2ovarian,t2liver,t2lnb,t2melanoma}` có kernel `kaggle_push/s_<x>` = `137-<x>-d5` (t2scc→`s_t2squamouscellcarc`, t2lnb→`s_t2lnbcelllymphoma`). Đây là suy luận theo tên + catalog, **không phải bằng chứng trực tiếp**; cần coordinator xác nhận trước khi chạy 05b.

## 7. Môi trường kernel 01a/01b gốc (cho dossier)

| Kernel | GPU | Thread env | Ghi chú |
|---|---|---|---|
| `26a` (01a), `27a` (01b1 phần CPU) | không GPU | không đặt | pip mặc định |
| `26b`, `27b`, `03a-scgpt-emb` (embedding scGPT) | T4 | không đặt | venv_sgs: torch 2.3.0, numpy 1.26.4, scipy 1.13.1; `SGS_FP16=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

## 8. Trạng thái builder (đã sửa, chưa đẩy)

- `run_isolated(script, env)` trong boot cell (Popen `python -u`, env đặt từ đầu tiến trình, stream log, raise nếu lỗi); mỗi kernel in `pip freeze`, `torch.__config__.show()`, `lscpu`, `nvidia-smi` ở đầu log.
- Bọc subprocess: 02, 05a (`ENV_RUN45`); 05b: embedding NSCLC giữ trong tiến trình (chỉ khi thiếu), vòng gate chạy subprocess CPU `ENV_RUN45`; 06 (`ENV_MALIG`); 07a1..5 và 07b (`ENV_IMP`, 07a có `scgpt=True`).
- 06: FROST_EM/FROST_1.0.5 tính lại từ `eb0_s0` bằng `apply_frost_105(r_max_um=100, fast_gate=True, device="cpu", gate_cache dùng chung)` cho cả 13 cặp malignant và TMA CRC; không đọc bản đồ FROST từ 04*.
- 07b: tính lại từ `coad__cosmx6k_pca__eb0_s0.npy` bằng `apply_frost_105(r_max_um=100, fast_gate=True, device="auto")`, xy lite thô, `total_counts` lite, trung vị độ sâu của tham chiếu; kernel T4.
