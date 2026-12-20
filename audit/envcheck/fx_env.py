"""DIAGNOSTIC (not a release kernel): md5 of Fx (the PCA step of prepare_pair_representations) + library/CPU info, for ONE pair (PAIR_IDX)."""
import os, sys, json, hashlib, importlib.metadata as imd
WORK = os.environ["FROST_WORK_DIR"]
if WORK not in sys.path:
    sys.path.insert(0, WORK)
import numpy as np
from frost.config import BENCHMARK_25_PAIRS
from frost.data_prep import prepare_pair_representations
pi = int(os.environ["PAIR_IDX"]); spec = BENCHMARK_25_PAIRS[pi]; q, rep = spec.combo.split("/")
vers = {p: imd.version(p) for p in ("numpy", "scipy", "scikit-learn", "numba", "llvmlite", "jax", "jaxlib", "pynndescent", "anndata", "pandas", "scib-metrics", "threadpoolctl")}
try:
    from threadpoolctl import threadpool_info
    blas = [(d.get("internal_api"), d.get("version"), d.get("num_threads"), d.get("architecture")) for d in threadpool_info()]
except Exception as e:
    blas = repr(e)
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?") if os.path.exists("/proc/cpuinfo") else "?"
print("[env]", json.dumps({"pair": pi, "name": spec.paper_name, "versions": vers, "blas": blas, "cpu": cpu}), flush=True)
out = os.path.join(WORK, "out_envcheck"); os.makedirs(out, exist_ok=True)
ctx = prepare_pair_representations(spec.tissue, q, spec.target_assay, rep, out_dir=out, need_niche=False)
Fx = np.ascontiguousarray(ctx["Fx"])
print(f"[Fx md5] pair {pi} {spec.paper_name} {hashlib.md5(Fx.tobytes()).hexdigest()[:12]} {Fx.shape} {Fx.dtype}", flush=True)
