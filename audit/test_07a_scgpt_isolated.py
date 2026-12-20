"""Mac CPU test (fake data, fake scgpt_spatial repo with a forking DataLoader): rep=scgpt path of 07a with the masked-scGPT step in an
isolated process -> USHER/FROST. Checks: worker runs, fold caches written, second call reuses cache (no subprocess), pipeline reaches
USHER + FROST for rep=scgpt and prints the per-step logs. Usage: python audit/test_07a_scgpt_isolated.py  (FAKE_SGS=/tmp/fake_sgs)"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NN_JOBS"):
    os.environ[_k] = "4"
import sys, time, shutil, subprocess, warnings
warnings.simplefilter("ignore")
REL = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REL)
SGS = os.environ.get("FAKE_SGS", "/tmp/fake_sgs"); OUT = "/tmp/fake_scgpt_out"; shutil.rmtree(OUT, ignore_errors=True)
import numpy as np, pandas as pd, scipy.sparse as sp
import frost.data_prep as DP
import frost.downstream_imputation as D
t0 = time.time()
rng = np.random.RandomState(7); G = 240; genes = [f"G{i:03d}" for i in range(G)]; prog = np.exp(rng.randn(4, G) * 0.8)
def make(n, shift):
    xy = rng.uniform(0, 4000, size=(n, 2)); li = ((xy[:, 0] > 2000).astype(int) + 2 * (xy[:, 1] > 2000).astype(int))
    X = rng.poisson(0.6 * prog[li] * (1.0 + shift * rng.randn(1, G) * 0.1) * rng.gamma(4, 0.25, size=(n, 1))).astype(np.float32)
    obs = pd.DataFrame({"label": np.array(["c%d" % i for i in li]), "x": xy[:, 0], "y": xy[:, 1]}, index=[f"cell{i}" for i in range(n)])
    return sp.csr_matrix(X), xy, obs
Xq, xy_q, obs_q = make(2400, 0.0); Xr, xy_r, obs_r = make(2600, 1.0)
var = pd.DataFrame({"symbol": genes}, index=genes)
is_T = ((np.floor(xy_q[:, 0] / 500).astype(int) + np.floor(xy_q[:, 1] / 500).astype(int)) % 2 == 0)
train_idx, holdout_idx = np.where(is_T)[0], np.where(~is_T)[0]
split_arr = np.full(len(obs_q), "other", dtype=object); split_arr[train_idx] = "T"; split_arr[holdout_idx] = "H"
oq = obs_q.copy()
prep = D.prepare_imputation_folds(Xq, var, oq, split_arr, Xr, var, obs_r, n_folds=2, min_det=0.05)
Fx_full = np.log1p(Xr.toarray()) @ np.random.RandomState(1).randn(G, 32).astype(np.float32)
kw = dict(model_dir=f"{SGS}/model", out_dir=os.path.join(OUT, "masked_scgpt_cache"), scgpt_repo_dir=SGS,
          folds_genes_upper=prep["folds_genes_upper"], Xq=prep["Xs_cap"], obs_q=prep["obs_s_cap"], var_q=var)
t = time.time(); mf = DP.compute_masked_scgpt_folds_isolated("fake", "q", "ref", **kw)
print(f"[test] isolated worker {time.time() - t:.1f}s folds={sorted(mf)} shapes={[mf[i].shape for i in sorted(mf)]}", flush=True)
assert all(mf[i].shape[0] == prep["Xs_cap"].shape[0] for i in mf) and np.isfinite(np.concatenate([mf[i] for i in mf])).all()
t = time.time(); mf2 = DP.compute_masked_scgpt_folds_isolated("fake", "q", "ref", **kw)
assert time.time() - t < 3 and all(np.array_equal(mf[i], mf2[i]) for i in mf), "cache not reused"
print(f"[test] cache reuse {time.time() - t:.2f}s OK", flush=True)
t = time.time()
res = D.run_zero_leak_cv_pair(pair_id="fake/scgpt", tissue="fake", rep="scgpt", Xq_raw=Xq, var_q=var, xy_q=xy_q, obs_q=obs_q, train_idx=train_idx,
    holdout_idx=holdout_idx, Xr_raw=Xr, var_r=var, xy_r=xy_r, obs_r=obs_r, Fx_full=Fx_full, n_folds=2, min_det=0.05, methods=("usher", "frost"),
    seeds=(0,), device="cpu", gate_device="cpu", masked_scgpt_folds=mf, upstream_usher_dir=os.path.join(OUT, "usher_upstream"))
s = res["summary"]; print(f"[test] pipeline {time.time() - t:.0f}s methods={sorted(set(s['method']))} rows={len(s)}", flush=True)
assert {"usher", "frost"} <= set(s["method"]); print(f"PASS total {time.time() - t0:.0f}s")
