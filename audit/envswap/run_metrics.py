"""Runs the RELEASE metric code (frost.metrics) on the saved small inputs (inputs/pair_XX.npz) in whatever Python it is started with; torch is stubbed (frost.stage2 imports it but metrics only need build_spatial_graph).
Usage: <python> run_metrics.py <tag> <pair_idx>...   -> results/<tag>/pair_XX.json (all scIB components + xfer/st_ari/pas per arm, library versions, md5 of inputs)."""
import os, sys, json, time, types, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
for _n in ("torch", "torch.nn", "torch.nn.functional"): sys.modules[_n] = types.ModuleType(_n)
sys.modules["torch"].Tensor = type("Tensor", (), {}); sys.modules["torch"].nn = sys.modules["torch.nn"]; sys.modules["torch.nn"].functional = sys.modules["torch.nn.functional"]
for _o in [p for p in os.environ.get("OVERLAY", "").split(":") if p]: sys.path.insert(0, _o)   # bisect: a single package from another env placed first on sys.path
import numpy as np, importlib.metadata as imd
if os.environ.get("SCIB_PATH"): sys.path.insert(0, os.environ["SCIB_PATH"])
from frost.metrics import build_scib_eval_indices, compute_scib_v2, evaluate_alignment
from frost.baselines import compute_mix_ref_indices
tag = sys.argv[1]; pairs = [int(x) for x in sys.argv[2:]]
out_dir = os.path.join(HERE, "results", tag); os.makedirs(out_dir, exist_ok=True)
vers = {}
for p in ("numpy", "scipy", "scikit-learn", "numba", "llvmlite", "pynndescent", "igraph", "pandas", "scib-metrics", "jax", "jaxlib", "threadpoolctl"):
    try: vers[p] = imd.version(p)
    except Exception: vers[p] = None
md5 = lambda a: hashlib.md5(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()[:12]
COMP = ("ilisi", "clisi", "kbet", "nmi", "ari", "asw", "bras", "graph_conn", "iso_labels", "batch_v2", "bio_v2", "total_v2")
for pi in pairs:
    d = np.load(os.path.join(HERE, "inputs", f"pair_{pi:02d}.npz"), allow_pickle=False)
    H, Fx, xy = d["H"], d["Fx"], d["xy"]
    if os.environ.get("FX_FULL"):   # replace the reference embedding by the PCA recomputed in another environment (same cells: sel_r)
        Fx = np.load(os.environ["FX_FULL"])["Fx"][d["sel_r"]].astype(np.float32)
    lq, lr, lqc, lrc = d["lq"], d["lr"], d["lqc"], d["lrc"]
    use_coarse = bool(d["use_coarse"]); S = list(d["S"]); cg = list(d["cg"]); ref = d["ref_r"]; r_max = float(d["r_max"])
    ls, lt = (lqc, lrc) if use_coarse else (lq, lr); G = cg if use_coarse else S
    idx_s, idx_t = build_scib_eval_indices(H, ls, lt, G, n_max=1000, seed=0)
    res = {"pair_idx": pi, "versions": vers, "md5": {"Fx": md5(Fx), "idx_s": md5(idx_s), "idx_t": md5(idx_t), "H": md5(H)}, "arms": {}}
    for arm in ("raw", "center", "MNN-ref", "FROST_1.0.5"):
        Fs = d[f"F_{arm}"]; t0 = time.time()
        rc = compute_scib_v2(Fs, Fx, ls, lt, idx_s, idx_t, scib_k=90, seed=0)
        met = evaluate_alignment(Fs, Fx, H, ref, ls, lt, lq, lr, xy, groups_ev=G, r_max_um=r_max, seed=0)
        a = {k: rc[k] for k in COMP}; a.update({k: met[k] for k in ("xfer_main", "st_ari", "pas_pred", "pas_true", "pas_abs_dev", "pas10_abs_dev", "pas15_abs_dev", "n_isolated")})
        a["md5_Fs"] = md5(Fs); a["sec"] = round(time.time() - t0); res["arms"][arm] = a
        print(f"[{tag}] pair {pi} {arm:11s} batch_v2={a['batch_v2']} kbet={a['kbet']} ilisi={a['ilisi']} gconn={a['graph_conn']} bras={a['bras']} | bio_v2={a['bio_v2']} nmi={a['nmi']} ari={a['ari']} | xfer={a['xfer_main']} st_ari={a['st_ari']} pas_dev={a['pas_abs_dev']} ({a['sec']}s)", flush=True)
    json.dump(res, open(os.path.join(out_dir, f"pair_{pi:02d}.json"), "w"), indent=1, default=float)
