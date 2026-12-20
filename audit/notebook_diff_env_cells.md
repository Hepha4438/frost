# Diff notebook: cell env + lệnh chạy (builder v3, chưa đẩy)

## Hàm `run_isolated` (boot cell, mọi notebook trên)
```python
ch.version.cuda, torch.cuda.is_available()); print(torch.__config__.show()); print(torch.__config__.parallel_info())"], "torch config")
_diag(["lscpu"], "lscpu")
_diag(["nvidia-smi"], "nvidia-smi")


def run_isolated(script, env_extra):
    # Run a notebook worker in a FRESH process whose environment is set before numpy/BLAS are loaded.
    # env_extra must be the exact environment of the original kernel's command line.
    env = dict(os.environ)
    env["PYTHONPATH"] = WORK_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["FROST_WORK_DIR"] = WORK_DIR
    env.update(env_extra)
    print("[run_isolated]", script, {k: env_extra[k] for k in sorted(env_extra)}, flush=True)
    _p = subprocess.Popen([sys.executable, "-u", os.path.abspath(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for _line in _p.stdout:
        print(_line, end="", flush=True)
    _rc = _p.wait()
    if _rc != 0:
        raise RuntimeError(f"{script} exited with code {_rc}")

```

## 02_baselines

Cell `%%writefile` (đầu): `%%writefile _iso_02.py`, prelude đặt `WORK_DIR`/`sys.path`; thân cell = code cũ không đổi, trừ phần ghi chú dưới.

Lệnh chạy: `run_isolated('_iso_02.py', {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'PYTHONUNBUFFERED': '1', 'RESUME': '1'})`

## 05a_metrics_tables

Cell `%%writefile` (đầu): `%%writefile _iso_05a.py`, prelude đặt `WORK_DIR`/`sys.path`; thân cell = code cũ không đổi, trừ phần ghi chú dưới.

Lệnh chạy: `run_isolated('_iso_05a.py', {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'PYTHONUNBUFFERED': '1', 'RESUME': '1'})`

## 05b_gate_benchmark

Cell `%%writefile` (đầu): `%%writefile _iso_05b.py`, prelude đặt `WORK_DIR`/`sys.path`; thân cell = code cũ không đổi, trừ phần ghi chú dưới.

Lệnh chạy: `run_isolated('_iso_05b.py', {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'PYTHONUNBUFFERED': '1', 'RESUME': '1'})`

## 06_downstream_malignant

Cell `%%writefile` (đầu): `%%writefile _iso_06.py`, prelude đặt `WORK_DIR`/`sys.path`; thân cell = code cũ không đổi, trừ phần ghi chú dưới.

Lệnh chạy: `run_isolated('_iso_06.py', {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'NN_JOBS': '4', 'PYTHONUNBUFFERED': '1'})`

## 07a1_imp_cv_dlpfc_tma

Cell `%%writefile` (đầu): `%%writefile _iso_07a1_imp_cv_dlpfc_tma.py`, prelude đặt `WORK_DIR`/`sys.path` + `SGS_DIR`; thân cell = code cũ không đổi, trừ phần ghi chú dưới.

Lệnh chạy: `run_isolated('_iso_07a1_imp_cv_dlpfc_tma.py', {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'NN_JOBS': '4', 'PYTHONUNBUFFERED': '1', 'RESUME': '1'})`

## 07a2_imp_cv_heart_nsclc

Cell `%%writefile` (đầu): `%%writefile _iso_07a2_imp_cv_heart_nsclc.py`, prelude đặt `WORK_DIR`/`sys.path` + `SGS_DIR`; thân cell = code cũ không đổi, trừ phần ghi chú dưới.

Lệnh chạy: `run_isolated('_iso_07a2_imp_cv_heart_nsclc.py', {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'NN_JOBS': '4', 'PYTHONUNBUFFERED': '1', 'RESUME': '1'})`

## 07a3_imp_cv_coad_pca

Cell `%%writefile` (đầu): `%%writefile _iso_07a3_imp_cv_coad_pca.py`, prelude đặt `WORK_DIR`/`sys.path` + `SGS_DIR`; thân cell = code cũ không đổi, trừ phần ghi chú dưới.

Lệnh chạy: `run_isolated('_iso_07a3_imp_cv_coad_pca.py', {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'NN_JOBS': '4', 'PYTHONUNBUFFERED': '1', 'RESUME': '1'})`

## 07a4_imp_cv_coad_scgpt

Cell `%%writefile` (đầu): `%%writefile _iso_07a4_imp_cv_coad_scgpt.py`, prelude đặt `WORK_DIR`/`sys.path` + `SGS_DIR`; thân cell = code cũ không đổi, trừ phần ghi chú dưới.

Lệnh chạy: `run_isolated('_iso_07a4_imp_cv_coad_scgpt.py', {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'NN_JOBS': '4', 'PYTHONUNBUFFERED': '1', 'RESUME': '1'})`

## 07a5_imp_cv_ov_hcc

Cell `%%writefile` (đầu): `%%writefile _iso_07a5_imp_cv_ov_hcc.py`, prelude đặt `WORK_DIR`/`sys.path` + `SGS_DIR`; thân cell = code cũ không đổi, trừ phần ghi chú dưới.

Lệnh chạy: `run_isolated('_iso_07a5_imp_cv_ov_hcc.py', {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'NN_JOBS': '4', 'PYTHONUNBUFFERED': '1', 'RESUME': '1'})`

## 07b_downstream_imputation_oop

Cell `%%writefile` (đầu): `%%writefile _iso_07b.py`, prelude đặt `WORK_DIR`/`sys.path`; thân cell = code cũ không đổi, trừ phần ghi chú dưới.

Lệnh chạy: `run_isolated('_iso_07b.py', {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'NN_JOBS': '4', 'PYTHONUNBUFFERED': '1', 'RESUME': '1'})`

## Thay đổi thân cell
- 06: bỏ đọc `FROST_1.0_s0.npy`/`FROST_1.0.5_s0.npy`; thay bằng `apply_frost_105(F0=eb0_s0, ..., r_max_um=100.0, gate_cache=GATE_CACHE(dùng chung), fast_gate=True, device="cpu")` cho 13 cặp malignant + TMA CRC. USHER/raw/center/CORAL/MNN-ref đọc từ file như cũ.
- 07b: bỏ đọc map FROST từ 04b1; thay bằng `apply_frost_105(F0=coad__cosmx6k_pca__eb0_s0, ..., r_max_um=100.0, gate_cache={}, fast_gate=True, device="auto")` với xy lite thô + total_counts lite + trung vị độ sâu ref; kernel giữ T4.
- 05b: cell 1 (trong tiến trình): chỉ nhúng `nsclc_ref` scGPT khi thiếu; cell gate (vòng 78 cohort, `fast=False`, `device="cpu"`) chạy trong subprocess `ENV_RUN45`.
- 07a: bỏ dòng đặt env/`threadpool_limits` trong cell (vô hiệu vì numpy đã nạp); toàn bộ chạy trong subprocess `ENV_IMP`.
