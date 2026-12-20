"""Mac, small: reproduce 'cold cache' conditions for the isolated scGPT worker and record exit codes (one process per scenario, 1 thread, run with nice -n 20).
Scenarios: A cold __pycache__ (frost + fake repo); B stale truncated _job_*.pkl and _tmp_*.h5ad in out_dir; C out_dir missing; D two parallel runs on the same out_dir;
E worker SIGKILLed once (retry must succeed); F worker always fails (exit code + stderr tail must be reported, error raised after the 2nd attempt).
Usage: python audit/test_07a_scgpt_cold.py [one <out_dir> <mode>]  (without args: runs all scenarios)"""
import os, sys, shutil, subprocess, glob, time, signal
HERE = os.path.dirname(os.path.abspath(__file__)); REL = os.path.dirname(HERE)
ENV1 = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", SCGPT_FH_S="600")
PY = sys.executable
if len(sys.argv) > 1 and sys.argv[1] == "one":
    out, mode = sys.argv[2], sys.argv[3]
    sys.path.insert(0, REL)
    import numpy as np, pandas as pd, scipy.sparse as sp
    import frost.data_prep as DP
    rng = np.random.RandomState(3); G, n = 120, 300; genes = [f"G{i:03d}" for i in range(G)]
    X = sp.csr_matrix(rng.poisson(0.7, size=(n, G)).astype(np.float32)); obs = pd.DataFrame({"x": rng.rand(n), "y": rng.rand(n)}, index=[f"c{i}" for i in range(n)])
    var = pd.DataFrame({"symbol": genes}, index=genes)
    kw = dict(model_dir="/tmp/fake_sgs/model" if mode != "alwaysfail" else "/nonexistent_model", out_dir=out, scgpt_repo_dir="/tmp/fake_sgs",
              folds_genes_upper=[genes[:30], genes[30:60]], Xq=X, obs_q=obs, var_q=var)
    if mode == "killonce":   # SIGKILL the first worker shortly after start
        _P = DP.subprocess.Popen; state = {"n": 0}
        class _K(_P):
            def __init__(self, *a, **k):
                super().__init__(*a, **k); state["n"] += 1
                if state["n"] == 1:
                    import threading; threading.Timer(1.0, lambda: self.kill()).start()
        DP.subprocess.Popen = _K
    r = DP.compute_masked_scgpt_folds_isolated("t", "q", "ref", **kw)
    print("RESULT folds", sorted(r)); sys.exit(0)
def run(name, out, mode="normal", clean=()):
    for pat in clean:
        for d in glob.glob(pat): shutil.rmtree(d, ignore_errors=True)
    t = time.time(); r = subprocess.run(["nice", "-n", "20", PY, "-I", __file__, "one", out, mode], env=ENV1, capture_output=True, text=True)
    last = [l for l in (r.stdout + r.stderr).splitlines() if "RESULT" in l or "worker failed" in l or "retrying" in l or "Error" in l][-4:]
    print(f"[{name}] rc={r.returncode} {time.time()-t:.1f}s | {' || '.join(x[:150] for x in last)}", flush=True); return r
base = "/tmp/fake_scgpt_cold"; shutil.rmtree(base, ignore_errors=True); os.makedirs(base)
caches = [os.path.join(REL, "frost", "__pycache__"), "/tmp/fake_sgs/scgpt_spatial/__pycache__", "/tmp/fake_sgs/scgpt_spatial/*/__pycache__"]
run("A cold pycache x3", base + "/a1", clean=caches); run("A cold pycache #2", base + "/a2", clean=caches); run("A cold pycache #3", base + "/a3", clean=caches)
os.makedirs(base + "/b", exist_ok=True)
open(base + "/b/_job_t_q.pkl", "wb").write(b"\x80\x04truncated"); open(base + "/b/_tmp_t_q_f0.h5ad", "wb").write(b"junk"); open(base + "/b/_tmp_t_q_f0.csv", "w").write("junk")
run("B stale partial job/tmp files", base + "/b")
run("C out_dir missing (nested)", base + "/c/x/y/z")
p1 = subprocess.Popen(["nice", "-n", "20", PY, "-I", __file__, "one", base + "/d", "normal"], env=ENV1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
p2 = subprocess.Popen(["nice", "-n", "20", PY, "-I", __file__, "one", base + "/d", "normal"], env=ENV1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
o1, o2 = p1.communicate()[0], p2.communicate()[0]
print(f"[D two parallel runs, same out_dir] rc={p1.returncode},{p2.returncode} | {[l for l in (o1+o2).splitlines() if 'RESULT' in l or 'failed' in l or 'Error' in l][-4:]}", flush=True)
run("E worker SIGKILLed once -> retry", base + "/e", "killonce")
r = run("F worker always fails", base + "/f", "alwaysfail")
print("done")
