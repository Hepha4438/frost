# envcheck (diagnostic, not release)
Small CPU kernel `frost-diag-envcheck`: A = env of release 05a v3 (image + bootstrap); B = same image + ORIGINAL pip command
`pip install pot "anndata>=0.10,<0.12" scib-metrics harmonypy scanorama umap-learn` resolved as of the original run time (`uv pip install --system --exclude-newer`).
Prints pip freeze diff A->B, BLAS/CPU info and md5 of Fx for pairs 5 (hrtav14) and 21 (nTMA Prostate). Reference Fx md5 hrtav14: Kaggle 05a v3 fc58067f1a52, Mac env c (old numbers) cb25af7a8c2f.

Original run times (Kaggle `lastRunTime`): 143b-e 2026-12-06 17:07; 143a 12-06 23:01; 144-tmaovarian 12-06 22:25; 144-tmaprostate 12-06 22:59; 144-t2kidney 12-07 03:22; 144-t2nonhodgkinslymph 12-07 10:05;
144-t1crc 12-07 18:52; 144-hrtah6 12-08 08:26; 144-hrtah1 12-08 08:52; 144-hrtd8 12-08 08:52; 144-hrtav14 12-08 10:18; (45e-usher, Lung13 older version: 12-01 20:36).
PyPI releases inside [2026-12-01, 2026-12-08]: pynndescent 0.8.0 (12-01 00:06, before every run), anndata 0.13.5/0.14.0 (12-04, excluded by <0.12), numpy 2.6.0rc1 (pre-release). After the window: scib-metrics 0.6.3 (12-08 11:22), scikit-learn 1.10.0 (12-09), umap-learn 0.6.1 (12-18), pynndescent 0.8.1/0.8.2 (12-19/20). docker_image of 143a/144-hrtav14 originals == 05a v3: sha256:7de5e149...c66.

Cutoff check (FROST point 1): exact PyPI upload times (UTC) in [2026-12-01 20:36, 2026-12-08 10:18]: only anndata 0.13.5 (12-04 17:08) / 0.14.0 (12-04 17:18) (excluded by `<0.12`) and numpy 2.6.0rc1 (12-08 10:05, pre-release, never chosen by default). pynndescent 0.8.0 = 2026-12-01 00:06:37Z, i.e. 20.5 h BEFORE 45e-usher's run, so Lung13 needs no separate cutoff. scikit-learn 1.10.0 (12-09 17:57) and scib-metrics 0.6.3 (12-08 11:22) are after the window. No other relevant package (numpy, scipy, numba, llvmlite, jax, jaxlib, igraph, umap-learn, POT, harmonypy, scanorama, h5py, ...) released in the window.
`uv pip install` is used WITHOUT `--upgrade` (only installs/changes what the requirement set needs, like pip). The kernel prints numpy, scipy, scikit-learn, numba, llvmlite, jax, jaxlib, pynndescent, scib-metrics for both A and B (`[env]` line of fx_env.py) plus the full pip freeze diff.
