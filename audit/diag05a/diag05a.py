"""DIAGNOSTIC (not a release kernel). 05a metric code: ORIGINAL (research/scripts run11/run05c/run45, nguyên văn) vs RELEASE (frost.metrics) on the SAME inputs,
for one benchmark pair, all 8 arms, seed 0. Prints md5 of every input (Fx, labels, H, ref, eval idx, q subset, each map Fs) and, per arm, the components
(ilisi, clisi, kbet, nmi, ari, asw, bras, graph_conn, iso_labels, batch_v2, bio_v2, xfer, st_ari, pas_pred/true/abs_dev, pas10) for both sides.
Env: PAIR_IDX (0..24), MODE=full|md5, FROST_WORK_DIR, ORIG_DIR (dir with the original run*.py), OUT; Mac only: ROOT (lite data dir), MAPS_DIR, SCIB_PATH.
Kaggle: run with the exact env of 05a (OMP/MKL/OPENBLAS=4, no NN_JOBS)."""
import os, sys, json, time, glob, hashlib
WORK = os.environ.get("FROST_WORK_DIR", "/kaggle/working"); ORIG = os.environ.get("ORIG_DIR", os.path.join(WORK, "orig"))
for _p in (WORK, ORIG):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if os.environ.get("SCIB_PATH"):
    sys.path.insert(0, os.environ["SCIB_PATH"])
import numpy as np
from frost.config import ARMS_CANONICAL, BENCHMARK_25_PAIRS, FROST_HYPERPARAMS

pi = int(os.environ["PAIR_IDX"]); MODE = os.environ.get("MODE", "full")
spec = BENCHMARK_25_PAIRS[pi]; q_assay, rep = spec.combo.split("/"); tissue, ta = spec.tissue, spec.target_assay
os.environ["TARGET_ASSAY"] = ta; os.environ["R_MAX_UM"] = str(spec.r_max_um)   # run45 reads both at import
import scib_metrics as sm
if os.environ.get("EIGSH_V0") == "1":   # DIAGNOSTIC only: fix ARPACK start vector (scib-metrics calls eigsh without v0 -> random start)
    import scipy.sparse.linalg as _sl
    _eig = _sl.eigsh
    _sl.eigsh = lambda A, *a, **k: _eig(A, *a, **({**k, "v0": np.ones(A.shape[0])} if "v0" not in k else k))
if os.environ.get("STUB") == "1":   # Mac smoke test only: skip the slow components on BOTH sides
    for _n in ("ilisi_knn", "kbet_per_label", "graph_connectivity"):
        setattr(sm, _n, lambda *a, **k: 0.0)
import run05 as M, run05c as C, run11 as R11, run04b as B, run45 as R45
from frost.data_prep import prepare_pair_representations
from frost.io import find_path, load_recoverable_classes
from frost.baselines import compute_mix_ref_indices
from frost.metrics import (build_scib_eval_indices, compute_scib_v2, evaluate_alignment, transferred_labels, balanced_accuracy_on_groups,
                           pick_holdout_subset)

OUT = os.environ.get("OUT", os.path.join(WORK, "out_diag05a")); os.makedirs(OUT, exist_ok=True)
ROOT = os.environ.get("ROOT"); MAPS = os.environ.get("MAPS_DIR")
kw = {"roots": [ROOT]} if ROOT else {}
T0 = time.time()
def log(m): print(f"[{time.time()-T0:7.0f}s] {m}", flush=True)
def md5(a):
    a = np.asarray(a)
    if a.dtype.kind in "OU": a = np.asarray(a).astype(str).astype("U64")
    return f"{hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]}|{a.shape}|{a.dtype}"
def find_map(fname):
    if MAPS:
        h = glob.glob(os.path.join(MAPS, "**", fname), recursive=True); return h[0] if h else None
    return find_path([fname])

import importlib.metadata as imd
vers = {p: (imd.version(p) if p != "sklearn" else imd.version("scikit-learn")) for p in ("scib-metrics", "pynndescent", "igraph", "numba", "numpy", "scipy", "scikit-learn", "torch")}
log(f"pair {pi} {spec.paper_name} | {spec.combo} | r_max {spec.r_max_um} | MODE {MODE} | versions {vers}")
ctx = prepare_pair_representations(tissue, q_assay, ta, rep, out_dir=OUT, need_niche=False, **kw)
Fx, H = ctx["Fx"], ctx["split_q"]["H"]
lq, lr = ctx["obs_q"]["label"].to_numpy(dtype=str), ctx["obs_r"]["label"].to_numpy(dtype=str)
lqc, lrc = ctx["lab_q_c"], ctx["lab_r_c"]; xy = np.asarray(ctx["xy_q"])
Fx_full_md5 = md5(Fx)
SMALL = int(os.environ.get("N_SUB", "0"))   # >0: fixed random subsample of N_SUB query + N_SUB target cells (seed 0), same arrays for ORIGINAL and RELEASE (as envswap/make_inputs.py)
sel_q = sel_r = None
rec = load_recoverable_classes(tissue, f"{tissue}:{spec.combo}", target_assay=ta, **{"roots": [ROOT]} if ROOT else {}, generate_if_missing=True)
if SMALL:
    _rng = np.random.RandomState(0)
    sel_q = np.sort(_rng.choice(len(lq), min(SMALL, len(lq)), replace=False)); sel_r = np.sort(_rng.choice(len(lr), min(SMALL, len(lr)), replace=False))
    _isH = np.zeros(len(lq), bool); _isH[H] = True; H = np.where(_isH[sel_q])[0]
    lq, lr, lqc, lrc = lq[sel_q], lr[sel_r], np.asarray(lqc)[sel_q], np.asarray(lrc)[sel_r]
    xy = xy[sel_q]; Fx = Fx[sel_r]
    rec = None if rec is None else [c for c in rec if c in set(lq[H]) and c in set(lr)]
cg, _, _, ref = compute_mix_ref_indices(lqc, H, lrc, n_mix=6000, n_ref=20000, seed=0)
S = rec if rec is not None else sorted(set(lq[H]) & set(lr))
use_coarse = len(S) < 3
ls, lt = (lqc, lrc) if use_coarse else (lq, lr)
G = cg if use_coarse else S
ds = {"lab": lq, "lab_c": lqc, "H": H}; dx = {"lab": lr, "lab_c": lrc}
C.TARGET = ta; C.N_BOOT = 2   # bootstrap CI is not compared; point estimates are computed before it
idx_s_o, idx_t_o = R11.build_eval_idx({**ds, "lab": ls}, {**dx, "lab": lt}, G)
idx_s_r, idx_t_r = build_scib_eval_indices(H, ls, lt, G, n_max=int(FROST_HYPERPARAMS["n_max_class_scib"]), seed=0)
_, _, _, ref_o = C.mix_ref(q_assay, {q_assay: ds, ta: dx})
q_o = B.pick(H, 10000); q_r = pick_holdout_subset(H, n_max=int(FROST_HYPERPARAMS["n_holdout_eval_q"]), seed=0)
q_eval = H[np.isin(np.asarray(ls)[H], list(G))]
mu = Fx.mean(0)
inp = {"Fx": md5(Fx), "lab_q": md5(lq), "lab_r": md5(lr), "lab_q_c": md5(lqc), "lab_r_c": md5(lrc), "H": md5(H), "ref_rel": md5(ref), "ref_orig": md5(ref_o),
       "idx_s_rel": md5(idx_s_r), "idx_t_rel": md5(idx_t_r), "idx_s_orig": md5(idx_s_o), "idx_t_orig": md5(idx_t_o), "q_rel": md5(q_r), "q_orig": md5(q_o),
       "xy_q": md5(xy), "sub": SMALL, "Fx_full": Fx_full_md5, "sel_q": md5(sel_q) if SMALL else None, "S": list(map(str, S)), "use_coarse": bool(use_coarse), "n_H": int(len(H)),
       "same_idx": bool(np.array_equal(idx_s_o, idx_s_r) and np.array_equal(idx_t_o, idx_t_r)), "same_ref": bool(np.array_equal(ref, ref_o)),
       "same_q": bool(np.array_equal(q_o, q_r))}
res = {"small": SMALL, "pair_idx": pi, "pair": spec.paper_name, "versions": vers, "inputs": inp, "arms": {}}
log("inputs md5: " + json.dumps(inp))
prefix = f"{tissue}__{spec.combo.replace('/', '_')}"
COMP = ("ilisi", "clisi", "kbet", "nmi", "ari", "asw", "bras", "graph_conn", "iso_labels", "batch_v2", "bio_v2", "total_v2")
_ONLY = [a for a in os.environ.get("ARMS_ONLY", "").split(",") if a]
for arm in ARMS_CANONICAL:
    if _ONLY and arm not in _ONLY:
        continue
    sfx = "" if arm in ("raw", "center", "CORAL", "MNN-ref") else "_s0"
    fp = find_map(f"{prefix}__{arm}{sfx}.npy")
    jf = os.path.join(OUT, f"pair_{pi:02d}__{arm}.json")
    if fp is None:
        log(f"MISSING map {arm}"); continue
    Fs = np.load(fp).astype(np.float32)
    if SMALL:
        Fs = Fs[sel_q]
    if MODE == "md5":
        res["arms"][arm] = {"Fs": md5(Fs)}; log(f"{arm} Fs {md5(Fs)}"); continue
    if os.path.exists(jf):
        res["arms"][arm] = json.load(open(jf)); log(f"[resume] {arm}"); continue
    t0 = time.time()
    # ---- ORIGINAL (verbatim research/scripts) ----
    SIDE = os.environ.get("SIDE", "both")   # DIAGNOSTIC: orig|rel|both; with orig/rel only that side's scIB pack is computed (the other is None), to test process-state dependence of kbet
    mp = R11.metrics_pack(Fs, Fx, ls, lt, idx_s_o, idx_t_o) if SIDE != "rel" else {k: None for k in COMP}
    ev = C.cross_assay_ci(q_assay, {q_assay: ds, ta: dx}, {arm: {q_assay: Fs - mu, ta: Fx - mu}}, S)[arm]
    xfer_o = ev["xfer_coarse" if use_coarse else "xfer_S"]
    cx = {"pctx": {"ref": ref_o}, "Fx": Fx, "dx": {"lab": lr}}
    pred_o = np.asarray(R45.transferred_labels(cx, Fs, q_o)).astype(str)
    st = R45.st_chuan(xy[q_o], pred_o, lq[q_o], np.random.RandomState(0))
    Wn, nn, ok, _, _ = R45.spatial_graph(xy[q_o].astype(np.float64), k=15, r_max=spec.r_max_um)
    pp_o, _ = R45.pas(nn, ok, pred_o); pt_o, _ = R45.pas(nn, ok, lq[q_o])
    orig = {k: mp[k] for k in COMP}; orig.update({"xfer": xfer_o, "st_ari": st["st_ari"], "pas_pred": None if pp_o is None else round(pp_o, 4),
            "pas_true": None if pt_o is None else round(pt_o, 4), "pas_abs_dev": None if (pp_o is None or pt_o is None) else round(abs(pp_o - pt_o), 4),
            "pas10_pred": st.get("pas10_pred"), "pas10_true": st.get("pas10_true"), "pred_md5": md5(pred_o)})
    t1 = time.time()
    REP = int(os.environ.get("REPEAT", "0"))
    rep_log = {}
    # ---- RELEASE ----
    rc = compute_scib_v2(Fs, Fx, ls, lt, idx_s_r, idx_t_r, scib_k=90, seed=0) if SIDE != "orig" else {k: None for k in COMP}
    met = evaluate_alignment(Fs, Fx, H, ref, ls, lt, lq, lr, xy, groups_ev=G, r_max_um=spec.r_max_um, seed=0)
    pred_r = np.asarray(transferred_labels(Fs, Fx, ref, lt, q_eval, k=15))
    rel = {k: rc[k] for k in COMP}; rel.update({"xfer": met["xfer_main"], "st_ari": met["st_ari"], "pas_pred": met["pas_pred"], "pas_true": met["pas_true"],
           "pas_abs_dev": met["pas_abs_dev"], "pas10_pred": met["pas10_pred"], "pas10_true": met["pas10_true"],
           "eval_batch_v2": met["batch_v2"], "eval_bio_v2": met["bio_v2"], "eval_total_v2": met["total_v2"]})
    if REP:   # DIAGNOSTIC: repeat each side and swap order, to see whether kbet depends on call order / global RNG state
        _k = lambda d: d["kbet"]
        o2 = R11.metrics_pack(Fs, Fx, ls, lt, idx_s_o, idx_t_o); r2 = compute_scib_v2(Fs, Fx, ls, lt, idx_s_r, idx_t_r, scib_k=90, seed=0)
        r3 = compute_scib_v2(Fs, Fx, ls, lt, idx_s_r, idx_t_r, scib_k=90, seed=0); o3 = R11.metrics_pack(Fs, Fx, ls, lt, idx_s_o, idx_t_o)
        rep_log = {"kbet_o": [orig["kbet"], _k(o2), _k(o3)], "kbet_r": [rel["kbet"], _k(r2), _k(r3)], "clisi_o": [orig["clisi"], o2["clisi"], o3["clisi"]], "clisi_r": [rel["clisi"], r2["clisi"], r3["clisi"]]}
        log(f"[REPEAT {arm}] order o,r,o2,r2,r3,o3 -> kbet_o {rep_log['kbet_o']} kbet_r {rep_log['kbet_r']}")
    def _same(a, b):   # NaN == NaN and None == None count as equal (single-class subsample gives clisi/bio_v2/total_v2 = NaN on both sides)
        if a is None or b is None: return a is None and b is None
        a, b = float(a), float(b); return a == b or (a != a and b != b)
    bad = [k for k in orig if k in rel and k != "pred_md5" and not _same(orig[k], rel[k])]
    res["arms"][arm] = {"Fs": md5(Fs), "map": os.path.basename(fp), "orig": orig, "rel": rel, "unequal": bad, "repeat": rep_log, "sec_orig": round(t1 - t0), "sec_rel": round(time.time() - t1)}
    json.dump(res["arms"][arm], open(jf, "w"), indent=1, default=float)
    log(f"[{spec.paper_name} | {arm:11s}] Fs {md5(Fs)} | unequal orig-vs-rel: {bad or 'none'} | batch_v2 o={orig['batch_v2']} r={rel['batch_v2']} kbet o={orig['kbet']} r={rel['kbet']} "
        f"ilisi o={orig['ilisi']} r={rel['ilisi']} gconn o={orig['graph_conn']} r={rel['graph_conn']} bras o={orig['bras']} r={rel['bras']} | "
        f"xfer o={orig['xfer']} r={rel['xfer']} st_ari o={orig['st_ari']} r={rel['st_ari']} pas_dev o={orig['pas_abs_dev']} r={rel['pas_abs_dev']} | {round(t1-t0)}s+{round(time.time()-t1)}s")
json.dump(res, open(os.path.join(OUT, f"pair_{pi:02d}{'_md5' if MODE == 'md5' else ''}.json"), "w"), indent=1, default=float)
log("done")
