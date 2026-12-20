"""Step 3: Fx of hrtav14 (q/pca vs ref; joint PCA over shared genes, frost.representations.compute_shared_gene_pca) recomputed in whatever Python it is started with, on the FULL lite data.
Prints md5 of Fx (reference side), F_qry, selected HVG indices, and saves Fx to results_pca/<tag>.npy to diff across environments.  Usage: <python> pca_md5.py <tag> [tissue q_assay target root]"""
import os, sys, json, time, hashlib, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import numpy as np, importlib.metadata as imd
from frost.io import load_lite_assay
from frost import representations as RP
tag = sys.argv[1]
tissue, q_assay, ta, root = (sys.argv[2:6] if len(sys.argv) > 5 else ("cvhrtav14", "q", "ref", "/tmp/hrt_av14"))
t0 = time.time()
Xr, obs_r, var_r, _ = load_lite_assay(tissue, ta, roots=[root], reorder_to_emb=True)
Xq, obs_q, var_q, _ = load_lite_assay(tissue, q_assay, roots=[root], reorder_to_emb=True)
md5 = lambda a: hashlib.md5(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()[:12]
ix, is_, genes = RP.shared_gene_cols(var_r, var_q)
import scipy.sparse as sp
Xj = sp.vstack([Xr[:, ix], Xq[:, is_]]).tocsr()
Y = RP.lognorm_cp10k(Xj); g = RP.select_hvg_indices(Y, 2000)
Z = RP.standardize_clipped(Y[:, g], clip_val=10.0)
Fq, Fx, ns = RP.compute_shared_gene_pca(Xr, var_r, Xq, var_q, n_hvg=2000, n_pcs=50)
vers = {p: imd.version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas") }
r = {"tag": tag, "versions": vers, "n_ref": int(Xr.shape[0]), "n_q": int(Xq.shape[0]), "n_shared": int(ns), "md5": {"Xj_data": md5(Xj.data), "Y_data": md5(Y.data), "hvg": md5(g), "Z": md5(Z), "Fx": md5(Fx), "F_qry": md5(Fq)}, "sec": round(time.time() - t0)}
os.makedirs(os.path.join(HERE, "results_pca"), exist_ok=True)
np.savez(os.path.join(HERE, "results_pca", f"{tag}.npz"), Fx=Fx, Fq=Fq, hvg=g)
json.dump(r, open(os.path.join(HERE, "results_pca", f"{tag}.json"), "w"), indent=1)
print(json.dumps(r), flush=True)
