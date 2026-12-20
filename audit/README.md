# audit/

Kiểm tra mã release so với mã gốc (không đổi phép tính). Mỗi file test/diff ghi mục đích ở đầu file.

## scgpt_worker chết lần đầu trên Mac (test_07a_scgpt_small.py) — GIẢ THUYẾT, CHƯA CHỨNG MINH

Lần chạy đầu sau khi máy reset thoát với CalledProcessError, không ghi được mã thoát. `test_07a_scgpt_cold.py`
chạy lại các điều kiện "cache nguội" (xóa __pycache__, file `_job_*.pkl`/`_tmp_*.h5ad` cũ cắt dở, out_dir chưa tồn tại):
tất cả mã thoát 0. Điều kiện duy nhất tái hiện lỗi: hai lần chạy cùng out_dir chồng nhau (tiến trình đầu xóa
`_job_*.pkl`, tiến trình kia FileNotFoundError, hoặc khóa HDF5 trên `_tmp_*.h5ad`). Giả thuyết: lần chết đầu do hai
lần chạy test chồng nhau. Không có bằng chứng trực tiếp. Biện pháp: file job đặt tên theo PID; `compute_masked_scgpt_folds_isolated`
in mã thoát và đuôi log, thử lại 1 lần khi timeout hoặc mã thoát khác 0.

## Notes moved from the top-level README

The text below was in the top-level README before it was shortened (state at tag `v1.0-freeze` plus the kernel-run notes). Nothing was removed; evidence directories are in this folder.

## Notebook Run Order & Paper Mapping

| Order | Notebook | Compute | Description & Expected Outputs | Paper Mapping |
|---|---|---|---|---|
| 0 | `00_setup.ipynb` | CPU / T4 | Verifies pinned packages, clones `rohitsinghlab/usher@5e9d97a2`, runs 4 source-integrity checks, prints license audit | Methods / Supp. S1 (Versions) |
| 1a | `01a_prep_spatch_coad.ipynb` | GPU T4 | Downloads SPATCH COAD from public SPATCH portal shares, creates 50k lite H5ADs, embeds `scGPT-spatial` using weights from `frost-release-ccby-data` | Table S2, Sec. 4 |
| 1b1 | `01b1_prep_spatch_ov.ipynb` | GPU T4 | Downloads SPATCH OV from public SPATCH portal shares, creates 50k lite H5ADs, precomputes full-tissue niche caches, embeds `scGPT-spatial` | Table S2, Sec. 4 |
| 1b2 | `01b2_prep_spatch_hcc.ipynb` | GPU T4 | Same as 1b1 for SPATCH HCC (split from a single OV+HCC kernel, which stalled on a throttled download and approached the 12 h session limit) | Table S2, Sec. 4 |
| 1c | `01c_prep_nsclc_tma.ipynb` | CPU | Downloads NSCLC Lung13+ref (`Zenodo:15487520`) and the 5 primary Wang TMA pairs (`Zenodo:16848917`), assigns SingleR/HPCA labels | Table S2, Sec. 4 |
| 1d | `01d_prep_tma_gate.ipynb` | CPU | Downloads extra Wang TMA cohorts (`Zenodo:16848917`, lite-only) needed for the 78-cohort microenvironment gate benchmark | Table 2, Table S8 |
| 2 | `02_baselines.ipynb` | CPU | Computes deterministic baselines (`raw`, `center`, `CORAL`, `MNN-ref`) for all 25 pairs (`*.npy`, `baseline_timings.csv`) | Tables 1, S3–S6 |
| 3a | `03a_usher_kb1.ipynb` | GPU T4 | Unmodified upstream USHER (`hidden_dim=512`, 25 iters, `eps=0.05`, seed 0) on KB1 (8 pairs) | Tables 1, S4, Timing |
| 3b1 | `03b1_usher_spatch_coad.ipynb` | GPU T4 | Unmodified upstream USHER (seed 0) on SPATCH COAD (4 pairs) | Tables 1, S4, Timing |
| 3b2 | `03b2_usher_spatch_ov.ipynb` | GPU T4 | Unmodified upstream USHER (seed 0) on SPATCH OV (4 pairs) | Tables 1, S4, Timing |
| 3b3 | `03b3_usher_spatch_hcc.ipynb` | GPU T4 | Unmodified upstream USHER (seed 0) on SPATCH HCC (4 pairs) | Tables 1, S4, Timing |
| 3c | `03c_usher_tma.ipynb` | GPU T4 | Unmodified upstream USHER (seed 0) on Wang TMA (5 pairs) | Tables 1, S4, Timing |
| 4a | `04a_frost_kb1.ipynb` | GPU T4 (EM) + CPU (gate) | FROST Stage-1 EM + Stage-2 (`FROST_1.0`, `FROST_1.0.3`, `FROST_1.0.5`) at seed 0 on DLPFC (3 pairs, `float16` cached niche) + NSCLC Lung13 (1 pair, `float32` niche) | Tables 1, S4–S6, Timing |
| 4a-cpu | `04a_cpu_frost_heart.ipynb` | CPU (`enable_gpu: false`) | FROST Stage-1 EM + Stage-2 at seed 0 on the 4 Kanemaru Heart pairs (`hrtah1`, `hrtav14`, `hrtd8`, `hrtah6`), matching original CPU `137-hrt*-map` runs | Tables 1, S4–S6, Timing |
| 4b1 | `04b1_frost_spatch_coad.ipynb` | GPU T4 (EM) + CPU (gate) | FROST Stage-1 EM + Stage-2 at seed 0 on SPATCH COAD (4 pairs, `float16` cached niche); split per tissue to stay below the 12 h session limit | Tables 1, S4–S6, Timing |
| 4b2 | `04b2_frost_spatch_ov.ipynb` | GPU T4 (EM) + CPU (gate) | FROST Stage-1 EM + Stage-2 at seed 0 on SPATCH OV (4 pairs, `float16` cached niche); split per tissue to stay below the 12 h session limit | Tables 1, S4–S6, Timing |
| 4b3 | `04b3_frost_spatch_hcc.ipynb` | GPU T4 (EM) + CPU (gate) | FROST Stage-1 EM + Stage-2 at seed 0 on SPATCH HCC (4 pairs, `float16` cached niche); split per tissue to stay below the 12 h session limit | Tables 1, S4–S6, Timing |
| 4c | `04c_frost_tma.ipynb` | GPU T4 (EM) + CPU (gate) | FROST Stage-1 EM + Stage-2 at seed 0 on Wang TMA (5 pairs, `float32` niche) | Tables 1, S4–S6, Timing |
| 5a | `05a1_metrics_pairs_00_07.ipynb`, `05a2_metrics_pairs_08_15.ipynb`, `05a3_metrics_pairs_16_24.ipynb` (pairs 0-7 / 8-15 / 16-24, ~2 h each) + `05a4_metrics_agg.ipynb` (merges the 25 per-pair tables) | CPU | Computes scIB v2 (`batch_v2`, `bio_v2`, `total_v2`), `xfer_main`, `st_ari`, `pas_abs_dev`, `pas10_abs_dev`, `pas15_pred`, `pas15_true` -> `metrics_25pairs_seed0.csv` | Tables 1, 3, S4, S5, PAS10/PAS15 |
| 5b | `05b_gate_benchmark.ipynb` | GPU T4 | NCA group-lasso microenvironment gate specificity benchmark (real vs shuffled descriptor) across 78 active cohorts (SEA-AD excluded) -> `gate_benchmark_results.csv` | Table 2, Table S8 |
| 6 | `06_downstream_malignant.ipynb` | CPU | Zero-shot reference-trained LR & 15-NN malignant classification: NSCLC Lung13 Tier 1, SPATCH Tier 2a, COAD CosMx/VHD-FFPE Tier 2b (`tau_ref = -0.35`), Wang tTMA1 CRC | Tables 3, 4, Supp. Malignant Tables |
| 7a | `07a_downstream_imputation_cv.ipynb` | GPU T4 | 5-fold zero-leakage gene masking imputation across 15 pairs (cell, 100 um, 200 um) + `spatial_qc.csv` (Lung13 cell-resolution fix) | Supp. Imputation & Spatial QC Tables |
| 7b | `07b_downstream_imputation_oop.ipynb` | CPU | COAD CosMx 6K -> Visium HD FFPE out-of-panel spatial imputation (`k=5,10,20`, 100/200 um bins) -> `oop_summary_all_s0.csv` | Out-of-Panel Spatial Imputation Results |
| 8 | `08_verify.ipynb` | CPU | Compares all seed-0 outputs vs `reference_data/*.csv` (`|diff| <= 5e-4`), prints PASS/FAIL matrix & summary | Reproducibility Audit |

### Upstream Code & Dataset Policy

1. **Upstream USHER (`CC-BY-NC-SA-4.0`)**: The upstream repository itself is not redistributed here (`frost/em/_src_cuda` is a separate derivative, see License and Attribution). Notebooks `00` / `03*` clone `https://github.com/rohitsinghlab/usher.git` at commit `5e9d97a22faa479ee2b854dbb9c359e71433bab2` directly and enforce AST/source assertions confirming exact unmodified APSP, loss, and model code.
2. **Public Kaggle Dataset (`hepha4438/frost-release-ccby-data`)**: Contains ONLY CC-BY-4.0 / open-license datasets and model weights:
   - `dlpfc` (Maynard et al., 2021 / `spatialLIBD`)
   - `heart` (`cvhrtah1`, `cvhrtav14`, `cvhrtd8`, `cvhrtah6`, `cvhrtd3`, `cvhrtd7` — Kanemaru et al., 2023 CELLxGENE)
   - `rcc` (`cvrccpd45816`, `cvrccpd47171`, `cvrccpd47512` — CELLxGENE)
   - `cervilla` (`cvlung`, `cvovarian`, `cvlymphoma`, `cvcolorectal` — Zenodo `18000256` & `17999961`)
   - `crc10x` (`cvcrc1`, `cvcrc2`, `cvcrc5` — GEO `GSE280314` / `GSE280315`)
   - `scgpt_spatial_v1` weights (`bowang-lab/scGPT-spatial`, Figshare DOI `10.6084/m9.figshare.28356068`)
3. **Non-Redistributable / Direct-Source Datasets** (never packaged into Kaggle datasets; downloaded automatically in `01a`–`01c` from original sources):
   - **SPATCH (COAD / OV / HCC)**: Downloaded via public Aliyun Drive shares linked from `http://spatch.pku-genomics.org` (Ren et al., 2025). If automated download from `spatch.pku-genomics.org` is ever rate-limited or blocked, visit `http://spatch.pku-genomics.org` manually in a browser, download the COAD/OV/HCC transcriptome archives (`xenium5k_tx`, `cosmx6k_tx`, `visiumhd_ffpe_tx`, `stereoseq_tx`, `visiumhd_ff_tx`), and extract each into `spatch_<tissue>/<assay>_tx/transcriptome/adata.h5ad`.
   - **Wang TMA (nTMA / tTMA1 / tTMA2)**: Downloaded directly from Zenodo `16848917` (`h5ad.zip`, `Source_Data.zip`).
   - **NSCLC Lung13 (CosMx SMI)**: Downloaded directly from Zenodo `15487520` (`cosmx_lung.zip`, NanoString CosMx terms).
4. **Excluded Cohort**: `SEA-AD MERFISH` was dropped from the paper and is completely excluded from this release.

### Environment

- Kaggle CPU and T4 kernels, Python 3.13, default Kaggle image on the run dates (2026-12-18 to 2026-12-20). The image sha cannot be obtained from the Kaggle API (it reports the current default image, not the one a past run used), so it is not recorded.
- The exact packages are in `env/`: `pip freeze` of every kernel whose log has one (`env/freeze/<kernel>.txt`), merged into four group files, plus a table of key versions (`env/README.md`). The CPU kernels differ: 05a ran numpy 2.2.6, anndata 0.14.0, scanpy 1.13.1, scib-metrics 0.6.2; 02/05b/06 ran numpy 2.1.3, anndata 0.11.4; GPU kernels ran numpy 2.1.3, anndata 0.11.4, scanpy 1.12.6, torch 2.11.0+cu130. The bootstrap installs a pin only when the package is not importable, which is why anndata differs between images.
- Kernels that ran before the freeze diagnostic existed (00, 01*, 03*, 04*, 07a1) have no freeze in their log; the frozen public rerun will print it for every kernel.
- `requirements.txt` lists only the packages the notebooks install themselves, with their pinned versions, and the preinstalled versions as comments. It is not a full environment.
- `audit/envcheck/freeze_kaggle_cpu_05a_env.txt` is the freeze of a diagnostic kernel, not of a release kernel (CPU Intel Xeon 2.20 GHz, OpenBLAS 0.3.29 Haswell).
- Threads: every metric / downstream worker runs in a fresh subprocess with `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=4` (plus `NN_JOBS=4` for 06 and 07a/07b), matching the original kernels; a missing thread variable changes USHER results on DLPFC/Heart (found and fixed in 03a v2).
- `scib-metrics==0.6.2` is enforced fail-fast in the notebooks that need it (see below).

### Code hashes (`v1.0-freeze`)

`HASHES.sha256` lists SHA-256 of every file of the `frost` package, `build_notebooks.py`, `requirements.txt`, `tests/` and the 33 notebooks. Aggregate: SHA-256 of the lines of `HASHES.sha256` that start with `frost/` -> first 16 hex digits `8c84ff9de7528878` (package tree); SHA-256 of `HASHES.sha256` -> `00e90a9ff62635d0`.
These are the hashes of the frozen code (tag `v1.0-freeze`). Kernels classified "same computation" in the table above keep their earlier output: their pushed code differs from the frozen code only in lines that do not change the numbers (`audit/freeze_kernel_map.md`), so their embedded package hashes are not the ones above. The rerun kernels use exactly the frozen notebooks.

### Known differences from the original paper numbers (why seed 0 was re-run)

Seed 0 of the benchmark was re-run with this release code; seeds 1 and 2 are the original runs. Differences w.r.t. the original seed-0 numbers (mostly `batch_v2` / `bio_v2`, a few PCA-based pairs) trace to the library environment, not to the metric code:
(i) approximate kNN (`pynndescent` 0.6.0 on numba 0.61.2) used by iLISI / kBET / graph connectivity / Leiden; (ii) PCA (`Fx`) differs at ~1e-4 relative between BLAS/CPU hosts (md5 of `Fx` for hrtav14: Kaggle `defbef7cfdfc`, Mac conda `cb25af7a8c2f`); (iii) the ARPACK start vector in kBET (above).
Evidence (audit/diag05a, audit/envswap): running the original script packages embedded in the original kernels on today's Kaggle environment gives results identical to the release code (5 pairs x 8 arms at full size; 19 pairs x 8 arms on 1500+1500-cell subsamples, 150/152 identical, the other 2 differ only by kBET/ARPACK). Gene-imputation numbers for FROST were recomputed with this release code for 3 seeds (the earlier bundle lacked the struct-cache hook and the identity term lambda_id); USHER seed 0 is unchanged (<= 2.2e-16).

### Pinned scIB version (`scib-metrics==0.6.2`)

The metric tables (`05a`) use `scib-metrics==0.6.2`, not the newest 0.6.3. `0.6.3` was released on PyPI on 2026-12-08 11:22 UTC and changes
`graph_connectivity` (e.g. DLPFC 151509 raw: 0.9851 with <=0.6.2, 0.9989 with 0.6.3), which shifts `batch_v2` / `total_v2` for every arm.
The original seed-0 kernels (`143a-e`, `144-*-base`) finished no later than 2026-12-08 10:18 UTC and installed scIB unpinned; the raw-arm
`graph_conn` of 14/14 of them matches a recomputation with 0.6.2 (13 bit-for-bit, lung13 within 8e-4) and none matches 0.6.3.
`0.5.6`, `0.6.1` and `0.6.2` give identical results on the pairs we tested.

#### kBET is not a pure function of its inputs in `scib-metrics` 0.6.2 (ARPACK start vector)

`scib_metrics.kbet_per_label` calls `diffusion_nn`, which calls `scipy.sparse.linalg.eigsh(matrix, k=..., which=..., ncv=...)` **without `v0`**, so ARPACK
starts from a random vector whose state advances with every call in the same process. On well-conditioned inputs (all full-size 05a pairs) the result does not
depend on it; on ill-conditioned per-class diffusion maps (small subsamples) `kbet`, and with it `batch_v2` / `total_v2`, can change with the call history
(Mac, 1500+1500 cells, COAD VisiumHD FFPE, raw arm: kbet 0.0976 / 0.0756 / 0.0976 for three identical calls in one process; two separate processes with the same
call order give identical numbers for all 8 arms; fixing `v0` removes the effect). `05a` runs one process per pair with a fixed arm order, so re-running the same code
reproduces the numbers; we did not add `v0` to the release code because that would change the computation. Details: `audit/diag05a/README.md`.

### Run notes: 07a5 account

`07a5_imp_cv_ov_hcc` was run on Kaggle account `hepha4438` (kernel `hepha4438/frost-release-07a5-imp-cv-ov-hcc`) because account `hepha3107` had reached its weekly GPU quota (30 h). The earlier `hepha3107` version could not be attached as a kernel source (Kaggle rejected it), so the masked-gene scGPT embeddings of the OV pairs were recomputed.

