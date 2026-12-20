# Environment of the Kaggle release runs

`pip freeze` printed in the log of each release kernel (the `pip freeze` diagnostic block of the notebook; `kaggle kernels output` log of the latest version listed in the top-level README). Python 3.13 (00_setup log: 3.13.18), Kaggle default image of the run date (2026-12-18 to 2026-12-20). The image sha is not available through the Kaggle API (it reports the current default image), so it is not recorded here.

Hardware seen in the logs: CPU kernels Intel Xeon 2.20 GHz (05a: OpenBLAS 0.3.29 Haswell, see `audit/envcheck`); GPU kernels Tesla T4, driver 580.178.04, CUDA 13.0, Xeon 2.00 GHz.

## Freeze files

`env/freeze/<kernel>.txt` is the freeze of each kernel whose log contains one; kernels with the same freeze are merged below.

| group file | kernels (same freeze) | packages |
|---|---|---|
| `freeze_kaggle_cpu_02_05b_06.txt` | 02_baselines, 05b_gate_benchmark, 06_downstream_malignant | 858 |
| `freeze_kaggle_cpu_05a.txt` | 05a_metrics_tables (v3) | 870 |
| `freeze_kaggle_gpu_01c2_07a2-5.txt` | 01c2_embed_nsclc_ref, 07a2, 07a3, 07a4, 07a5 | 942 |
| `freeze_kaggle_gpu_07b.txt` | 07b_downstream_imputation_oop | 936 (as 07a without scanpy and its helpers) |

The CPU kernels do **not** share one freeze (05a has numpy 2.2.6, anndata 0.14.0, scanpy 1.13.1 and the scib-metrics pin; 02/05b/06 have numpy 2.1.3, anndata 0.11.4), and the GPU kernels form two groups, so there is no single `freeze_kaggle_cpu.txt` / `freeze_kaggle_gpu.txt`.

| package | CPU-1 (02, 05b, 06) | CPU-2 (05a) | GPU-1 (01c2, 07a2-07a5) | GPU-2 (07b) |
|---|---|---|---|---|
| numpy | 2.1.3 | 2.2.6 | 2.1.3 | 2.1.3 |
| scipy | 1.16.3 | 1.16.3 | 1.16.3 | 1.16.3 |
| pandas | 2.3.3 | 2.3.3 | 2.3.3 | 2.3.3 |
| scikit-learn | 1.6.1 | 1.6.1 | 1.6.1 | 1.6.1 |
| anndata | 0.11.4 | 0.14.0 | 0.11.4 | 0.11.4 |
| scanpy | - | 1.13.1 | 1.12.6 | - |
| scib-metrics | - | 0.6.2 | - | - |
| POT | 0.9.7.post1 | 0.9.7.post1 | 0.9.7.post1 | 0.9.7.post1 |
| pynndescent | 0.6.0 | 0.6.0 | 0.6.0 | 0.6.0 |
| numba | 0.61.2 | 0.61.2 | 0.61.2 | 0.61.2 |
| llvmlite | 0.44.0 | 0.44.0 | 0.44.0 | 0.44.0 |
| umap-learn | 0.5.12 | 0.5.12 | 0.5.12 | 0.5.12 |
| igraph | 1.0.0 | 1.0.0 | 1.0.0 | 1.0.0 |
| h5py | 3.14.0 | 3.14.0 | 3.14.0 | 3.14.0 |
| jax | 0.11.1 | 0.11.1 | 0.11.1 | 0.11.1 |
| zarr | - | 3.4.2 | - | - |
| torch | cpu wheel (2.11.0+cpu) | cpu wheel (2.11.0+cpu) | 2.11.0+cu130 | 2.11.0+cu130 |

## Kernels without a freeze in their log

These kernels ran before the freeze diagnostic was added to the notebooks, so their logs contain no `pip freeze`: `00_setup`, `01a`, `01b1`, `01b2`, `01c`, `01d`, `03a`, `03b1`, `03b2`, `03b3`, `03c`, `04a_frost_kb1`, `04a_cpu_frost_heart`, `04b1`, `04b2`, `04b3`, `04c`, `07a1` (v4). The only version line in these logs is `00_setup`: Python 3.13.18, torch 2.11.0+cpu, numpy 2.1.3, scipy 1.16.3, scikit-learn 1.6.1, anndata 0.14.0, POT 0.9.7.post1, scib-metrics 0.6.3 (the run before the scib pin; 00_setup will be rerun with the pin), igraph 1.0.0. Their environment is therefore not recorded exactly; the frozen public rerun will print the freeze in every kernel.

## Why anndata differs

The bootstrap cell runs `pip install anndata==0.11.4` only if `import anndata` fails. On an image that already ships anndata 0.14.0 the install is skipped, so the version depends on the image of the run (05a and 00_setup: 0.14.0; 02/05b/06 and the GPU kernels: 0.11.4).
