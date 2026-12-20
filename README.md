# FROST: Fused-GW optimal transport with microenvironment-gated spatial alignment

FROST aligns spatial-transcriptomics data across assays (a query panel to a reference): a Stage-1 EM built on fused Gromov-Wasserstein transport (USHER-style) followed by a Stage-2 microenvironment-gated transfer. This repository holds the code, the Kaggle notebooks and the reference tables behind the seed-0 numbers of the paper (25 benchmark pairs, microenvironment-gate benchmark, malignant-cell classification, gene imputation).

**Version of the paper:** tag `v1.0-freeze` (commit `5f2b932ab54f5c9d3d4829a48a80183882ab0cd3`). Code hashes: `HASHES.sha256`.

## Install and environment

The notebooks run on Kaggle (Python 3.13; CPU or T4 GPU, internet on) and install what they need in their first cell. `requirements.txt` lists only those extra packages (POT, scib-metrics 0.6.2, ...). The full package lists of the runs (`pip freeze`) and the key versions are in `env/`. Use that environment: other numpy/BLAS/numba versions can shift results slightly (see "Reproducing the numbers").

## How to run

`python3 build_notebooks.py` regenerates `notebooks/` (each notebook embeds the `frost/` package). Run the notebooks in this order; kernels that read earlier outputs attach them as Kaggle kernel sources (see the table below). Worker processes run with `OMP/MKL/OPENBLAS_NUM_THREADS=4`.

| Notebook | Compute | What it does |
|---|---|---|
| `00_setup` | CPU | checks pinned packages and the upstream USHER commit |
| `01a_prep_spatch_coad`, `01b1_prep_spatch_ov`, `01b2_prep_spatch_hcc` | GPU | download SPATCH COAD / OV / HCC, build 50k-cell lite files, scGPT-spatial embeddings |
| `01c_prep_nsclc_tma`, `01d_prep_tma_gate` | CPU | download NSCLC Lung13 and the Wang TMA cohorts, cell-type labels |
| `01c2_embed_nsclc_ref` | GPU | scGPT-spatial embedding of the NSCLC reference |
| `02_baselines` | CPU | raw, center, CORAL and MNN-ref maps for the 25 pairs |
| `03a`, `03b1-3`, `03c` (`03*_usher_*`) | GPU | unmodified upstream USHER, seed 0 |
| `04a_frost_kb1`, `04b1-3`, `04c` (`04*_frost_*`), `04a_cpu_frost_heart` | GPU (EM) + CPU (gate); heart on CPU | FROST Stage 1 + Stage 2 (FROST-EM, FROST-EM+S, FROST), seed 0 |
| `05a1`, `05a2`, `05a3` + `05a4_metrics_agg` | CPU | metrics of the 25 pairs x 8 arms (pairs 0-7 / 8-15 / 16-24, about 2 h each), then merge into `metrics_25pairs_seed0.csv` |
| `05b_gate_benchmark` | CPU | gate benchmark on 78 cohorts (needs the `01c2` embedding) |
| `06_downstream_malignant` | CPU | zero-shot malignant-cell classification |
| `07a1`-`07a5` (`07a_*` is the template) | GPU | zero-leakage 5-fold gene-imputation CV, split in five kernels by cohort |
| `07b_downstream_imputation_oop` | CPU | out-of-panel imputation, COAD CosMx -> Visium HD |
| `08_verify` | CPU | checks the outputs against the reference tables |

## Kaggle runs

Seed-0 runs used for the paper (public kernels; each output holds the tables of that step). ¹ These kernels were pushed before the final tag; `audit/freeze_kernel_map.md` lists every difference to the frozen code (only logging, diagnostics, download fail-fast, timeouts, the scGPT-spatial commit pin, unused code paths). The rows without ¹ were (re)run with the frozen code and a pinned Docker image of the run date.

| Notebook | Kaggle kernel | run date (UTC) | code |
|---|---|---|---|
| `01a_prep_spatch_coad` | [hepha4438/frost-release-01a-prep-spatch-coad](https://www.kaggle.com/code/hepha4438/frost-release-01a-prep-spatch-coad) | 2026-12-18 | same computation as `v1.0-freeze` ¹ |
| `01b1_prep_spatch_ov` | [ngovuminh00060006/frost-release-01b-prep-spatch-ov](https://www.kaggle.com/code/ngovuminh00060006/frost-release-01b-prep-spatch-ov) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `01b2_prep_spatch_hcc` | [ngovuminh00060006/frost-release-01b-prep-spatch-hcc](https://www.kaggle.com/code/ngovuminh00060006/frost-release-01b-prep-spatch-hcc) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `01c_prep_nsclc_tma` | [minhminhminh0005/frost-release-01c-prep-nsclc-tma](https://www.kaggle.com/code/minhminhminh0005/frost-release-01c-prep-nsclc-tma) | 2026-12-18 | same computation as `v1.0-freeze` ¹ |
| `01c2_embed_nsclc_ref` | [ngovuminh00060006/frost-release-01c2-embed-nsclc-ref](https://www.kaggle.com/code/ngovuminh00060006/frost-release-01c2-embed-nsclc-ref) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `01d_prep_tma_gate` | [ngovuminh00060006/frost-release-01d-prep-tma-gate](https://www.kaggle.com/code/ngovuminh00060006/frost-release-01d-prep-tma-gate) | 2026-12-18 | same computation as `v1.0-freeze` ¹ |
| `02_baselines` | [hepha4438/frost-release-02-baselines](https://www.kaggle.com/code/hepha4438/frost-release-02-baselines) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `03a_usher_kb1` | [hepha3107/frost-release-03a-usher-kb1](https://www.kaggle.com/code/hepha3107/frost-release-03a-usher-kb1) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `03b1_usher_spatch_coad` | [minh0003tungtungtung/frost-release-03b1-usher-spatch-coad](https://www.kaggle.com/code/minh0003tungtungtung/frost-release-03b1-usher-spatch-coad) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `03b2_usher_spatch_ov` | [ngovuminh00060006/frost-release-03b2-usher-spatch-ov](https://www.kaggle.com/code/ngovuminh00060006/frost-release-03b2-usher-spatch-ov) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `03b3_usher_spatch_hcc` | [ngovuminh00060006/frost-release-03b3-usher-spatch-hcc](https://www.kaggle.com/code/ngovuminh00060006/frost-release-03b3-usher-spatch-hcc) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `04a_frost_kb1` | [hepha3107/frost-release-04a-frost-kb1](https://www.kaggle.com/code/hepha3107/frost-release-04a-frost-kb1) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `04a_cpu_frost_heart` | [hepha4438/frost-release-04a-cpu-frost-heart](https://www.kaggle.com/code/hepha4438/frost-release-04a-cpu-frost-heart) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `04b1_frost_spatch_coad` | [hepha4438/frost-release-04b1-frost-spatch-coad](https://www.kaggle.com/code/hepha4438/frost-release-04b1-frost-spatch-coad) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `04b2_frost_spatch_ov` | [ngovuminh00060006/frost-release-04b2-frost-spatch-ov](https://www.kaggle.com/code/ngovuminh00060006/frost-release-04b2-frost-spatch-ov) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `04b3_frost_spatch_hcc` | [hepha3107/frost-release-04b3-frost-spatch-hcc](https://www.kaggle.com/code/hepha3107/frost-release-04b3-frost-spatch-hcc) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `04c_frost_tma` | [ngovuminh00060006/frost-release-04c-frost-tma](https://www.kaggle.com/code/ngovuminh00060006/frost-release-04c-frost-tma) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `05b_gate_benchmark` | [minh0003tungtungtung/frost-release-05b-gate-benchmark](https://www.kaggle.com/code/minh0003tungtungtung/frost-release-05b-gate-benchmark) | 2026-12-20 | same computation as `v1.0-freeze` ¹ |
| `06_downstream_malignant` | [minh0003tungtungtung/frost-release-06-downstream-malignant](https://www.kaggle.com/code/minh0003tungtungtung/frost-release-06-downstream-malignant) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `07a1_imp_cv_dlpfc_tma` | [minhminhminh0005/frost-release-07a1-imp-cv-dlpfc-tma](https://www.kaggle.com/code/minhminhminh0005/frost-release-07a1-imp-cv-dlpfc-tma) | 2026-12-20 | same computation as `v1.0-freeze` ¹ |
| `07a2_imp_cv_heart_nsclc` | [hepha3107/frost-release-07a2-imp-cv-heart-nsclc](https://www.kaggle.com/code/hepha3107/frost-release-07a2-imp-cv-heart-nsclc) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `07a3_imp_cv_coad_pca` | [hepha4438/frost-release-07a3-imp-cv-coad-pca](https://www.kaggle.com/code/hepha4438/frost-release-07a3-imp-cv-coad-pca) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `07a4_imp_cv_coad_scgpt` | [ngovuminh00060006/frost-release-07a4-imp-cv-coad-scgpt](https://www.kaggle.com/code/ngovuminh00060006/frost-release-07a4-imp-cv-coad-scgpt) | 2026-12-20 | same computation as `v1.0-freeze` ¹ |
| `07a5_imp_cv_ov_hcc` | [hepha4438/frost-release-07a5-imp-cv-ov-hcc](https://www.kaggle.com/code/hepha4438/frost-release-07a5-imp-cv-ov-hcc) | 2026-12-20 | same computation as `v1.0-freeze` ¹ |
| `07b_downstream_imputation_oop` | [hepha4438/frost-release-07b-downstream-imputation-oop](https://www.kaggle.com/code/hepha4438/frost-release-07b-downstream-imputation-oop) | 2026-12-19 | same computation as `v1.0-freeze` ¹ |
| `00_setup` | [hepha4438/frost-release-00-setup](https://www.kaggle.com/code/hepha4438/frost-release-00-setup) | 2026-12-20 | `v1.0-freeze` |
| `03c_usher_tma` | [hepha4438/frost-release-03c-usher-tma](https://www.kaggle.com/code/hepha4438/frost-release-03c-usher-tma) | running | `v1.0-freeze` |
| `05a1_metrics_pairs_00_07` | [hepha4438/frost-release-05a1-metrics-pairs-00-07](https://www.kaggle.com/code/hepha4438/frost-release-05a1-metrics-pairs-00-07) | running | `v1.0-freeze` |
| `05a2_metrics_pairs_08_15` | [minh0003tungtungtung/frost-release-05a2-metrics-pairs-08-15](https://www.kaggle.com/code/minh0003tungtungtung/frost-release-05a2-metrics-pairs-08-15) | running | `v1.0-freeze` |
| `05a3_metrics_pairs_16_24` | [ngovuminh00060006/frost-release-05a3-metrics-pairs-16-24](https://www.kaggle.com/code/ngovuminh00060006/frost-release-05a3-metrics-pairs-16-24) | running | `v1.0-freeze` |
| `05a4_metrics_agg` | (pending) | - | `v1.0-freeze` |
| `08_verify` | (pending) | - | `v1.0-freeze` |

Inputs: dataset [`hepha4438/frost-release-ccby-data`](https://www.kaggle.com/datasets/hepha4438/frost-release-ccby-data) (open-license data and scGPT-spatial weights).

## Checking results

`08_verify` compares the outputs of 05a, 05b, 06, 07a and 07b with (1) the reference tables of the paper in `reference_data/` and `results_v2/` (tolerance 5e-4) and (2) the tables of the release run in `reference_data/release_*.csv` (tolerance 1e-12). It prints a PASS/FAIL table. `results_v2/per_seed_25pairs_v2.csv` and `results_v2/pair_seed_level_summary_v2.csv` are the per-seed tables behind the paper (seed 0 from this release; seeds 1 and 2 of USHER and FROST from the original runs, noted in the `source` column).

## Reproducing the numbers

The seed-0 numbers in the paper are the runs of this release. A rerun in another environment can differ slightly in kBET / NMI / ARI (approximate kNN) and in PCA-based pairs (BLAS); use the environment in `env/`. Details and evidence are in `audit/README.md`.

## Data and weights

Open-license inputs are in the Kaggle dataset above (DLPFC, Kanemaru heart, CELLxGENE RCC, Cervilla lung/ovarian/lymphoma/colorectal on Zenodo `18000256`/`17999961`, CRC 10x GEO `GSE280314`/`GSE280315`; CC-BY-4.0 or equivalent). Downloaded by the notebooks from the original source and not redistributed: SPATCH COAD/OV/HCC (`spatch.pku-genomics.org`, Ren et al. 2025), Wang TMA (Zenodo `16848917`), NSCLC Lung13 CosMx (Zenodo `15487520`). scGPT-spatial weights: Figshare DOI `10.6084/m9.figshare.28356068` (code `bowang-lab/scGPT-spatial` pinned at `f9442d777ba47cd3dcac8253833a233ff5bf7262`, MIT, not redistributed). Upstream USHER is cloned at `5e9d97a22faa479ee2b854dbb9c359e71433bab2`.

## License and Attribution

This repository is released under **CC BY-NC-SA 4.0** (`LICENSE`). `frost/em/_src_cuda/` is derived from upstream USHER (`rohitsinghlab/usher` at commit `5e9d97a22faa479ee2b854dbb9c359e71433bab2`, CC BY-NC-SA 4.0): a CUDA/GPU adaptation of its modules with the structure-cache and auxiliary-spatial extensions used by FROST; `frost/em/aligner.py` applies a fixed set of runtime patches. ShareAlike applies to this derivative. Datasets keep their own licenses (`frost/config.py`).

## Cite

If you use this code, cite the FROST paper (reference to be added at publication) and USHER: Pratapa, Tata, Singh (2025), bioRxiv, doi:10.1101/2025.11.20.689462.
