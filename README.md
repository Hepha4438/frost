# FROST Public Release Pipeline

Clean, submission-quality Kaggle/Python pipeline reproducing **FROST** (*Fused-GW Optimal Transport + Microenvironment-Gated Spatial Alignment*) across 25 primary spatial transcriptomics pairs, the 78-cohort microenvironment gate benchmark (SEA-AD excluded as dropped from the paper), downstream malignant cell/tissue classification, and zero-leakage spatial gene imputation.

---

## Folder Layout

```
frost/ (repository root)
├── README.md
├── requirements.txt          # only what the notebooks install (see env/)
├── env/                      # pip freeze of the release kernels + version table
├── build_notebooks.py          # Rebuilds standalone Kaggle notebooks in notebooks/
├── reference_data/             # Paper verification CSVs used exclusively by 08_verify
├── frost/                      # Core modular Python library
│   ├── config.py               # 25 pairs, Gate-78 specs, paper hyperparameters, source licenses
│   ├── io.py                   # H5AD/obs/var IO, checkerboard splits, embedding discovery
│   ├── representations.py      # Shared-gene PCA and 15-NN spatial niche PCA representations
│   ├── baselines.py            # raw, center, CORAL (ridge=0.01), MNN-ref, aux voting & sampling
│   ├── em/                     # FROST Stage-1 EM & upstream USHER wrapper
│   │   ├── _src_cuda/          # Byte-identical vendored src_cuda + struct_cache + aux_spatial
│   │   ├── aligner.py          # Stages _src_cuda with build22 patches & invokes run_usher
│   │   └── upstream_usher.py   # Clones upstream rohitsinghlab/usher@5e9d97a2 + integrity checks
│   ├── stage2.py               # FROST-EM (1.0), FROST-EM+S (1.0.3), FROST (1.0.5 + NCA gate)
│   ├── metrics.py              # scIB v2, kNN label transfer, ST-ARI, PAS, PAS10, PAS15
│   ├── data_prep.py            # Original-source downloaders & standardized H5AD preparation
│   ├── downstream_malignant.py # NSCLC Lung13, SPATCH COAD/OV/HCC, COAD FFPE, Wang tTMA1 CRC
│   ├── downstream_imputation.py# Zero-leakage 5-fold CV gene imputation, OOP COAD, spatial_qc
│   └── verify.py               # Compares seed-0 outputs vs paper tables (|diff| <= 5e-4)
└── notebooks/                  # Ordered runnable notebooks for Kaggle (GPU T4 / CPU)
```

---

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

---

## Kaggle runs of the release (seed 0)

Each notebook was run as one Kaggle kernel; `07a` is the template that was split into five kernels `07a1`-`07a5` (07a5 ran on `hepha4438` because `hepha3107` had used its weekly GPU quota).
Links point to the latest version of each kernel at the time of writing (public kernels; outputs are the seed-0 tables used in the paper).

| Notebook | Kaggle kernel of the release run (seed 0) | last run (UTC date) | computation vs `v1.0-freeze` |
|---|---|---|---|
| `00_setup` | [hepha4438/frost-release-00-setup](https://www.kaggle.com/code/hepha4438/frost-release-00-setup) | 2026-12-18 | differs: rerun at v1.0-freeze |
| `01a_prep_spatch_coad` | [hepha4438/frost-release-01a-prep-spatch-coad](https://www.kaggle.com/code/hepha4438/frost-release-01a-prep-spatch-coad) | 2026-12-18 | same computation as v1.0-freeze |
| `01b1_prep_spatch_ov` | [ngovuminh00060006/frost-release-01b-prep-spatch-ov](https://www.kaggle.com/code/ngovuminh00060006/frost-release-01b-prep-spatch-ov) | 2026-12-19 | same computation as v1.0-freeze |
| `01b2_prep_spatch_hcc` | [ngovuminh00060006/frost-release-01b-prep-spatch-hcc](https://www.kaggle.com/code/ngovuminh00060006/frost-release-01b-prep-spatch-hcc) | 2026-12-19 | same computation as v1.0-freeze |
| `01c_prep_nsclc_tma` | [minhminhminh0005/frost-release-01c-prep-nsclc-tma](https://www.kaggle.com/code/minhminhminh0005/frost-release-01c-prep-nsclc-tma) | 2026-12-18 | same computation as v1.0-freeze |
| `01c2_embed_nsclc_ref` | [ngovuminh00060006/frost-release-01c2-embed-nsclc-ref](https://www.kaggle.com/code/ngovuminh00060006/frost-release-01c2-embed-nsclc-ref) | 2026-12-19 | same computation as v1.0-freeze |
| `01d_prep_tma_gate` | [ngovuminh00060006/frost-release-01d-prep-tma-gate](https://www.kaggle.com/code/ngovuminh00060006/frost-release-01d-prep-tma-gate) | 2026-12-18 | same computation as v1.0-freeze |
| `02_baselines` | [hepha4438/frost-release-02-baselines](https://www.kaggle.com/code/hepha4438/frost-release-02-baselines) | 2026-12-19 | same computation as v1.0-freeze |
| `03a_usher_kb1` | [hepha3107/frost-release-03a-usher-kb1](https://www.kaggle.com/code/hepha3107/frost-release-03a-usher-kb1) | 2026-12-19 | same computation as v1.0-freeze |
| `03b1_usher_spatch_coad` | [minh0003tungtungtung/frost-release-03b1-usher-spatch-coad](https://www.kaggle.com/code/minh0003tungtungtung/frost-release-03b1-usher-spatch-coad) | 2026-12-19 | same computation as v1.0-freeze |
| `03b2_usher_spatch_ov` | [ngovuminh00060006/frost-release-03b2-usher-spatch-ov](https://www.kaggle.com/code/ngovuminh00060006/frost-release-03b2-usher-spatch-ov) | 2026-12-19 | same computation as v1.0-freeze |
| `03b3_usher_spatch_hcc` | [ngovuminh00060006/frost-release-03b3-usher-spatch-hcc](https://www.kaggle.com/code/ngovuminh00060006/frost-release-03b3-usher-spatch-hcc) | 2026-12-19 | same computation as v1.0-freeze |
| `03c_usher_tma` | [minhminhminh0005/frost-release-03c-usher-tma](https://www.kaggle.com/code/minhminhminh0005/frost-release-03c-usher-tma) | 2026-12-19 | differs: rerun at v1.0-freeze |
| `04a_frost_kb1` | [hepha3107/frost-release-04a-frost-kb1](https://www.kaggle.com/code/hepha3107/frost-release-04a-frost-kb1) | 2026-12-19 | same computation as v1.0-freeze |
| `04a_cpu_frost_heart` | [hepha4438/frost-release-04a-cpu-frost-heart](https://www.kaggle.com/code/hepha4438/frost-release-04a-cpu-frost-heart) | 2026-12-19 | same computation as v1.0-freeze |
| `04b1_frost_spatch_coad` | [hepha4438/frost-release-04b1-frost-spatch-coad](https://www.kaggle.com/code/hepha4438/frost-release-04b1-frost-spatch-coad) | 2026-12-19 | same computation as v1.0-freeze |
| `04b2_frost_spatch_ov` | [ngovuminh00060006/frost-release-04b2-frost-spatch-ov](https://www.kaggle.com/code/ngovuminh00060006/frost-release-04b2-frost-spatch-ov) | 2026-12-19 | same computation as v1.0-freeze |
| `04b3_frost_spatch_hcc` | [hepha3107/frost-release-04b3-frost-spatch-hcc](https://www.kaggle.com/code/hepha3107/frost-release-04b3-frost-spatch-hcc) | 2026-12-19 | same computation as v1.0-freeze |
| `04c_frost_tma` | [ngovuminh00060006/frost-release-04c-frost-tma](https://www.kaggle.com/code/ngovuminh00060006/frost-release-04c-frost-tma) | 2026-12-19 | same computation as v1.0-freeze |
| `05a_metrics_tables (v3)` | [minhminhminh0005/frost-release-05a-metrics-tables](https://www.kaggle.com/code/minhminhminh0005/frost-release-05a-metrics-tables) | 2026-12-20 | differs: rerun at v1.0-freeze as 05a1-05a4 |
| `05b_gate_benchmark (v4)` | [minh0003tungtungtung/frost-release-05b-gate-benchmark](https://www.kaggle.com/code/minh0003tungtungtung/frost-release-05b-gate-benchmark) | 2026-12-20 | same computation as v1.0-freeze |
| `06_downstream_malignant` | [minh0003tungtungtung/frost-release-06-downstream-malignant](https://www.kaggle.com/code/minh0003tungtungtung/frost-release-06-downstream-malignant) | 2026-12-19 | same computation as v1.0-freeze |
| `07a1_imp_cv_dlpfc_tma (v4)` | [minhminhminh0005/frost-release-07a1-imp-cv-dlpfc-tma](https://www.kaggle.com/code/minhminhminh0005/frost-release-07a1-imp-cv-dlpfc-tma) | 2026-12-20 | same computation as v1.0-freeze |
| `07a2_imp_cv_heart_nsclc` | [hepha3107/frost-release-07a2-imp-cv-heart-nsclc](https://www.kaggle.com/code/hepha3107/frost-release-07a2-imp-cv-heart-nsclc) | 2026-12-19 | same computation as v1.0-freeze |
| `07a3_imp_cv_coad_pca` | [hepha4438/frost-release-07a3-imp-cv-coad-pca](https://www.kaggle.com/code/hepha4438/frost-release-07a3-imp-cv-coad-pca) | 2026-12-19 | same computation as v1.0-freeze |
| `07a4_imp_cv_coad_scgpt (v3)` | [ngovuminh00060006/frost-release-07a4-imp-cv-coad-scgpt](https://www.kaggle.com/code/ngovuminh00060006/frost-release-07a4-imp-cv-coad-scgpt) | 2026-12-20 | same computation as v1.0-freeze |
| `07a5_imp_cv_ov_hcc` | [hepha4438/frost-release-07a5-imp-cv-ov-hcc](https://www.kaggle.com/code/hepha4438/frost-release-07a5-imp-cv-ov-hcc) | 2026-12-20 | same computation as v1.0-freeze |
| `07b_downstream_imputation_oop` | [hepha4438/frost-release-07b-downstream-imputation-oop](https://www.kaggle.com/code/hepha4438/frost-release-07b-downstream-imputation-oop) | 2026-12-19 | same computation as v1.0-freeze |
| `08_verify` | not run yet (runs after the reruns) | - | - |

Kernels that differ from the frozen code are rerun with the code of tag `v1.0-freeze` (docker image pinned, see Environment); their links are added to the table below when they finish:

| Notebook | Kaggle kernel | state |
|---|---|---|
| `00_setup` | (pending) | rerun at `v1.0-freeze` |
| `03c_usher_tma` | (pending, account `hepha4438`) | rerun at `v1.0-freeze`, maps compared bit-wise with the kernel above |
| `05a1_metrics_pairs_00_07` / `05a2_metrics_pairs_08_15` / `05a3_metrics_pairs_16_24` / `05a4_metrics_agg` | (pending) | rerun at `v1.0-freeze`, merged table compared byte-wise with 05a v3 |
| `08_verify` | (pending) | after the reruns |

### Pushed kernels versus the frozen code

`audit/freeze_kernel_map.md` compares, for every release kernel, the latest pushed notebook and the `frost` package embedded in it with the frozen notebooks and package (real diffs in `audit/freeze_kernel_map_diffs/`). The column above is its classification:

- *same computation*: every differing line is logging, a diagnostics block, download fail-fast, timeout/retry of the scGPT worker, the scGPT-spatial commit pin (the commit that was `HEAD` during the runs), an unused code path, or an explicit value equal to the default.
- *differs*: `00_setup` (pushed pin `scib-metrics==0.6.3`, frozen `0.6.2`), `03c_usher_tma` (pushed USHER worker without `OMP/MKL/OPENBLAS_NUM_THREADS=4`) and `05a` (split into `05a1-05a4`).
- One entry is reasoning, not a bit proof: `io.find_path` now rejects an `emb_*` directory that belongs to another tissue. It changes the chosen file only if the older package had picked another tissue's embedding. The outputs of the kernels with the older package (02, 06, 07a2, 07a3, 07b, 01c2) were checked against the original numbers: 05a v3 reproduces 2128/2128 values of `results_v2/per_seed_25pairs_v2.csv` within 5e-4 and 05b, 06 and 07b match their reference tables (`reference_data/release_*.csv`, `08_verify`).

`frost-release-ccby-data` ([dataset](https://www.kaggle.com/datasets/hepha4438/frost-release-ccby-data)) holds the CC-BY inputs and the scGPT-spatial weights (see Upstream Code & Dataset Policy).

## Upstream Code & Dataset Policy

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

---

## Environment

- Kaggle CPU and T4 kernels, Python 3.13, default Kaggle image on the run dates (2026-12-18 to 2026-12-20). The image sha cannot be obtained from the Kaggle API (it reports the current default image, not the one a past run used), so it is not recorded.
- The exact packages are in `env/`: `pip freeze` of every kernel whose log has one (`env/freeze/<kernel>.txt`), merged into four group files, plus a table of key versions (`env/README.md`). The CPU kernels differ: 05a ran numpy 2.2.6, anndata 0.14.0, scanpy 1.13.1, scib-metrics 0.6.2; 02/05b/06 ran numpy 2.1.3, anndata 0.11.4; GPU kernels ran numpy 2.1.3, anndata 0.11.4, scanpy 1.12.6, torch 2.11.0+cu130. The bootstrap installs a pin only when the package is not importable, which is why anndata differs between images.
- Kernels that ran before the freeze diagnostic existed (00, 01*, 03*, 04*, 07a1) have no freeze in their log; the frozen public rerun will print it for every kernel.
- `requirements.txt` lists only the packages the notebooks install themselves, with their pinned versions, and the preinstalled versions as comments. It is not a full environment.
- `audit/envcheck/freeze_kaggle_cpu_05a_env.txt` is the freeze of a diagnostic kernel, not of a release kernel (CPU Intel Xeon 2.20 GHz, OpenBLAS 0.3.29 Haswell).
- Threads: every metric / downstream worker runs in a fresh subprocess with `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=4` (plus `NN_JOBS=4` for 06 and 07a/07b), matching the original kernels; a missing thread variable changes USHER results on DLPFC/Heart (found and fixed in 03a v2).
- `scib-metrics==0.6.2` is enforced fail-fast in the notebooks that need it (see below).

## Code hashes (`v1.0-freeze`)

`HASHES.sha256` lists SHA-256 of every file of the `frost` package, `build_notebooks.py`, `requirements.txt`, `tests/` and the 33 notebooks. Aggregate: SHA-256 of the lines of `HASHES.sha256` that start with `frost/` -> first 16 hex digits `8c84ff9de7528878` (package tree); SHA-256 of `HASHES.sha256` -> `00e90a9ff62635d0`.
These are the hashes of the frozen code (tag `v1.0-freeze`). Kernels classified "same computation" in the table above keep their earlier output: their pushed code differs from the frozen code only in lines that do not change the numbers (`audit/freeze_kernel_map.md`), so their embedded package hashes are not the ones above. The rerun kernels use exactly the frozen notebooks.

## Known differences from the original paper numbers (why seed 0 was re-run)

Seed 0 of the benchmark was re-run with this release code; seeds 1 and 2 are the original runs. Differences w.r.t. the original seed-0 numbers (mostly `batch_v2` / `bio_v2`, a few PCA-based pairs) trace to the library environment, not to the metric code:
(i) approximate kNN (`pynndescent` 0.6.0 on numba 0.61.2) used by iLISI / kBET / graph connectivity / Leiden; (ii) PCA (`Fx`) differs at ~1e-4 relative between BLAS/CPU hosts (md5 of `Fx` for hrtav14: Kaggle `defbef7cfdfc`, Mac conda `cb25af7a8c2f`); (iii) the ARPACK start vector in kBET (above).
Evidence (audit/diag05a, audit/envswap): running the original script packages embedded in the original kernels on today's Kaggle environment gives results identical to the release code (5 pairs x 8 arms at full size; 19 pairs x 8 arms on 1500+1500-cell subsamples, 150/152 identical, the other 2 differ only by kBET/ARPACK). Gene-imputation numbers for FROST were recomputed with this release code for 3 seeds (the earlier bundle lacked the struct-cache hook and the identity term lambda_id); USHER seed 0 is unchanged (<= 2.2e-16).

## Status

**Code frozen at tag `v1.0-freeze`.** The code is not edited after the tag except for errors.

- Kernels classified "same computation" keep the output of their release run (public). `00_setup`, `03c_usher_tma`, `05a1-05a4` and `08_verify` are run with the frozen code and the docker image pinned; results and links are added to the table above (README only; the tag stays on the code).
- The docker image of the rerun kernels is the Kaggle default image of the run date (pinned with `docker_image_pinning_type: original`); it is the image of the rerun, not of the December release kernels.
- `requirements.txt` is not a frozen environment (it lists only what the notebooks install); the `pip freeze` of the release kernels is in `env/`.

## Reference numbers for the paper (`results_v2/`)

- `per_seed_25pairs_v2.csv`: per-seed table of the 25 pairs. Seed 0 comes from the release rerun (05a v3, see `audit/diag05a`); seeds 1 and 2 of USHER and FROST are the original runs. For the deterministic arms (raw, center, CORAL, MNN-ref) seeds 1 and 2 equal the new seed 0. Cells that were NaN in the original table (e.g. PAS15 on HCC) stay NaN.
- `pair_seed_level_summary_v2.csv`: imputation (07a) per pair, method and seed. Column `source` is `new` for the release rerun (USHER seed 0, FROST and FROST-EM seeds 0-2) and `ref` for the original reference run (USHER seeds 1, 2); `d_*` columns are the difference to the reference value.
- Generated by `audit/imputation_v2/merge_imputation_v2.py` (imputation) and the 05a v3 outputs (per-seed table).

## License and Attribution

This repository is released under **CC BY-NC-SA 4.0** (see `LICENSE`).

- `frost/em/_src_cuda/` is derived from upstream USHER (`rohitsinghlab/usher` at commit `5e9d97a22faa479ee2b854dbb9c359e71433bab2`, CC BY-NC-SA 4.0). It is a CUDA/GPU adaptation of the upstream modules (E-step, M-step, model, graph, cell-type and run scripts) with the structure-cache and auxiliary-spatial extensions used by FROST (`struct_cache.py`, `aux_spatial.py`); `frost/em/aligner.py` additionally applies a fixed set of runtime patches (optional `rapids_singlecell`/`scanpy` imports, identity-term loss option, auxiliary-cost handling in the FGW and Sinkhorn steps). Because of ShareAlike, this derivative carries the same license.
- If you use USHER, please cite: Pratapa, Tata, Singh (2025), bioRxiv, doi:10.1101/2025.11.20.689462.
- scGPT-spatial (`bowang-lab/scGPT-spatial`, MIT) is not redistributed here. Download the weights from Figshare DOI `10.6084/m9.figshare.28356068`.
- Datasets are not included; each keeps its original license (see `frost/config.py` and the policy above).

## Rebuilding Notebooks & Running Checks

```bash
# run from the repository root
python3 build_notebooks.py
python3 -m py_compile frost/*.py frost/em/*.py build_notebooks.py
```

---

## Pinned scIB version (`scib-metrics==0.6.2`)

The metric tables (`05a`) use `scib-metrics==0.6.2`, not the newest 0.6.3. `0.6.3` was released on PyPI on 2026-12-08 11:22 UTC and changes
`graph_connectivity` (e.g. DLPFC 151509 raw: 0.9851 with <=0.6.2, 0.9989 with 0.6.3), which shifts `batch_v2` / `total_v2` for every arm.
The original seed-0 kernels (`143a-e`, `144-*-base`) finished no later than 2026-12-08 10:18 UTC and installed scIB unpinned; the raw-arm
`graph_conn` of 14/14 of them matches a recomputation with 0.6.2 (13 bit-for-bit, lung13 within 8e-4) and none matches 0.6.3.
`0.5.6`, `0.6.1` and `0.6.2` give identical results on the pairs we tested.

### kBET is not a pure function of its inputs in `scib-metrics` 0.6.2 (ARPACK start vector)

`scib_metrics.kbet_per_label` calls `diffusion_nn`, which calls `scipy.sparse.linalg.eigsh(matrix, k=..., which=..., ncv=...)` **without `v0`**, so ARPACK
starts from a random vector whose state advances with every call in the same process. On well-conditioned inputs (all full-size 05a pairs) the result does not
depend on it; on ill-conditioned per-class diffusion maps (small subsamples) `kbet`, and with it `batch_v2` / `total_v2`, can change with the call history
(Mac, 1500+1500 cells, COAD VisiumHD FFPE, raw arm: kbet 0.0976 / 0.0756 / 0.0976 for three identical calls in one process; two separate processes with the same
call order give identical numbers for all 8 arms; fixing `v0` removes the effect). `05a` runs one process per pair with a fixed arm order, so re-running the same code
reproduces the numbers; we did not add `v0` to the release code because that would change the computation. Details: `audit/diag05a/README.md`.

## Run notes: 07a5 account

`07a5_imp_cv_ov_hcc` was run on Kaggle account `hepha4438` (kernel `hepha4438/frost-release-07a5-imp-cv-ov-hcc`) because account `hepha3107` had reached its weekly GPU quota (30 h). The earlier `hepha3107` version could not be attached as a kernel source (Kaggle rejected it), so the masked-gene scGPT embeddings of the OV pairs were recomputed.
