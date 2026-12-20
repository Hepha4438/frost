"""Small Mac test (2 folds, 300 cells, 1 thread, run with `nice -n 20`): isolated scGPT worker with the in-process DataLoader emulation,
faulthandler dumps (SCGPT_FH_S=3) and the timeout -> retry-once -> error path. Fake scGPT repo /tmp/fake_sgs."""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["SCGPT_FH_S"] = "3"
import sys, shutil, subprocess, time
REL = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REL)
import numpy as np, pandas as pd, scipy.sparse as sp
import frost.data_prep as DP
OUT = "/tmp/fake_scgpt_small"; shutil.rmtree(OUT, ignore_errors=True)
rng = np.random.RandomState(3); G, n = 120, 300; genes = [f"G{i:03d}" for i in range(G)]
X = sp.csr_matrix(rng.poisson(0.7, size=(n, G)).astype(np.float32)); obs = pd.DataFrame({"x": rng.rand(n), "y": rng.rand(n)}, index=[f"c{i}" for i in range(n)])
var = pd.DataFrame({"symbol": genes}, index=genes); folds = [genes[:30], genes[30:60]]
kw = dict(model_dir="/tmp/fake_sgs/model", out_dir=OUT, scgpt_repo_dir="/tmp/fake_sgs", folds_genes_upper=folds, Xq=X, obs_q=obs, var_q=var)
t = time.time(); r = DP.compute_masked_scgpt_folds_isolated("t", "q", "ref", **kw); print(f"[small] ok {time.time()-t:.1f}s", {k: v.shape for k, v in r.items()})
assert sorted(r) == [0, 1] and all(np.isfinite(v).all() for v in r.values())
shutil.rmtree(OUT); t = time.time()
try:
    DP.compute_masked_scgpt_folds_isolated("t", "q", "ref", timeout_s=2, **kw); raise SystemExit("no timeout?")
except subprocess.TimeoutExpired:
    print(f"[small] timeout->retry->error path OK ({time.time()-t:.1f}s)")
import glob; st = glob.glob(OUT + "/../fake_scgpt_small/_scgpt_worker_stacks.txt"); print("stack file:", st)
print("PASS")
