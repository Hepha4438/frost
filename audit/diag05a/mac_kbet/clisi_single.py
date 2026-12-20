import os, sys, numpy as np, warnings
sys.path.insert(0, "/tmp/scib0.6.2"); sys.path.insert(0, ".."); sys.path.insert(0, "/tmp/diag05a_orig/pair_18")
os.environ.update(TARGET_ASSAY="stereoseq")
import run11 as R11
from frost.metrics import compute_scib_v2
rng = np.random.RandomState(0); n = 400
Fs = rng.randn(n, 20).astype(np.float32); Fx = rng.randn(n, 20).astype(np.float32); idx = np.arange(n)
for name, ls, lt in (("1 class", np.array(["Hep"] * n), np.array(["Hep"] * n)), ("2 classes", np.array(["A", "B"] * (n // 2)), np.array(["A", "B"] * (n // 2)))):
    mp = R11.metrics_pack(Fs, Fx, ls, lt, idx, idx); rc = compute_scib_v2(Fs, Fx, ls, lt, idx, idx, scib_k=90, seed=0)
    for k in ("clisi", "kbet", "nmi", "ari", "asw", "iso_labels", "bio_v2", "total_v2"):
        print(name, k, "orig", repr(mp.get(k)), "rel", repr(rc.get(k)), "equal(!=)", mp.get(k) == rc.get(k))
