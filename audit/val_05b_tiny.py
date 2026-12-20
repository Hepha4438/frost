"""Mac, tiny input: ORIGINAL gate code (run45._hoc18, source extracted verbatim from research/scripts/run45.py) vs RELEASE gate
(frost.stage2.fit_nca_microenv_gate) on the same small spatial window of the reference (Fx, xy, labels) of a 05b spec.
Columns compared (gate_86rows.csv): real_on, shuf_on, lam_real, w_real, k_real, lam_shuf, w_shuf, k_shuf (+ bit-equality of sa/sb vectors).
Original pre-steps (spatial_graph, one-hot niche composition, unit rows) are copied from run45 part_b / compute_frost_105_postproc (lines 2146-2221, 930-945).
Inputs Fx/xy/label come from frost.data_prep.prepare_reference_features (real local data) restricted to the N nearest cells of a fixed centre; shared by both sides.
Usage: val_05b_tiny.py <spec_idx> [N]; run with nice -n 19; threads=1 (set below), 8 lambdas as in the release config (identical on both sides)."""
import os, sys, re, json, time, textwrap
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
os.environ["NN_JOBS"] = "1"; os.environ["LOKY_MAX_CPU_COUNT"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(REPO, "research", "scripts"))
import numpy as np, pandas as pd, torch, torch.nn.functional as F_
from sklearn.neighbors import NearestNeighbors
torch.set_num_threads(1)
LAMS = "0,0.01,0.1,1,3,10,30,100"   # = config nca_lambdas; same as 133c D5_LAMS
os.environ.update({"D5_LAMS": LAMS, "D5_FAST": "0", "TARGET_ASSAY": "x"})
from frost.config import GATE_78_SPECS
from frost.data_prep import prepare_reference_features
from frost.stage2 import fit_nca_microenv_gate
import run04 as R04, run45 as R45

spec_i = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
ds, tissue, combo, ta, r_max = GATE_78_SPECS[spec_i]; q_assay, rep = combo.split("/")
ROOTS = {"ov": "/tmp/ov_sub", "hcc": "/tmp/hcc_sub", "dlpfc": "/tmp/dl_dlpfc", "nsclc": "/tmp/o01c", "cvcrc1": "/tmp/crc_test/crc10x_p1",
         "cvhrtd8": "/tmp/hrt_d8"}
root = ROOTS.get(tissue, "/tmp/o01c")
ROOTS_EXTRA = ["/tmp/o01c2"] if tissue == "nsclc" else []
OUT = os.path.join(HERE, "val05b_results"); os.makedirs(OUT, exist_ok=True)
t_all = time.time()
ctx = prepare_reference_features(tissue, q_assay, ta, rep, roots=[root] + ROOTS_EXTRA)
Fx_f, xy_f, lab_f = np.asarray(ctx["Fx"], np.float32), np.asarray(ctx["xy_r"], np.float64), ctx["obs_r"]["label"].to_numpy(dtype=str)
c = int(np.random.RandomState(0).randint(len(xy_f)))
sel = np.sort(NearestNeighbors(n_neighbors=min(N, len(xy_f))).fit(xy_f).kneighbors(xy_f[c:c + 1], return_distance=False)[0])
Fx, xy, lab = Fx_f[sel], xy_f[sel], lab_f[sel]
print(f"[{ds} {combo}] ref n={len(xy_f)} -> window {len(sel)} cells, dim {Fx.shape[1]}, K={len(set(lab))}, load {time.time()-t_all:.0f}s", flush=True)

# ---- original: verbatim source of _hoc18 from run45.py ----
src = open(os.path.join(REPO, "research", "scripts", "run45.py"), encoding="utf-8").read().split("\n")
i0 = next(i for i, l in enumerate(src) if l.strip() == "def _hoc18(shuf):")
ind = len(src[i0]) - len(src[i0].lstrip())
i1 = i0 + 1
while i1 < len(src) and (not src[i1].strip() or len(src[i1]) - len(src[i1].lstrip()) > ind):
    i1 += 1
code = textwrap.dedent("\n".join(src[i0:i1]))
LAMS18 = tuple(float(x) for x in os.environ["D5_LAMS"].split(",")); D5_FAST = False
_unit = R04._unit
mu14 = Fx.mean(0)
Wx14 = R45.spatial_graph(xy, k=15, r_max=r_max)[0]; isox14 = np.asarray(Wx14.sum(1)).ravel() <= 0
codesx14 = pd.factorize(pd.Series(lab))[0]; Kx14 = int(codesx14.max()) + 1
OH14 = np.zeros((len(Fx), Kx14), np.float32); OH14[np.arange(len(Fx)), codesx14] = 1.0
Cx14 = np.asarray(Wx14 @ OH14, np.float32); Cx14[isox14] = OH14[isox14]; cm14 = Cx14.mean(0)
Dxe15 = _unit(Fx - mu14); Dxn15 = _unit(Cx14 - cm14)
ns = dict(np=np, torch=torch, F_=F_, NearestNeighbors=NearestNeighbors, Fx=Fx, Dxe15=Dxe15, Dxn15=Dxn15, codesx14=codesx14, Kx14=Kx14,
          LAMS18=LAMS18, D5_FAST=D5_FAST)
exec(code, ns)
res = {"spec": [ds, tissue, combo, ta, r_max], "n": int(len(sel)), "dim": int(Fx.shape[1]), "K": int(Kx14), "frac_isolated": float(isox14.mean()), "rows": {}}
for nm, shuf in (("real", False), ("shuf", True)):
    t0 = time.time(); sa_o, sb_o, mt = ns["_hoc18"](shuf); t_o = time.time() - t0
    o = {"on": bool(mt["w_vimoitruong"] > 0.0), "lam": float(mt["lambda_chon"]), "w": mt["w_vimoitruong"], "k": mt["so_chieu_vmt_khac0"]}
    t0 = time.time(); g = fit_nca_microenv_gate(Fx, xy, lab, r_max_um=r_max, fast=False, shuffle_descriptor=shuf, device="cpu"); t_r = time.time() - t0
    r = {"on": bool(g["gate_on"]), "lam": float(g["lam"]), "w": g["w_microenv"], "k": g["k_nonzero"]}
    bit = bool(np.array_equal(sa_o, g["sa"]) and np.array_equal(sb_o, g["sb"]))
    res["rows"][nm] = {"orig": o, "rel": r, "equal_cols": o == r, "sa_sb_bitequal": bit, "w_expr_equal": mt["w_bieuhien"] == g["w_expr"],
                       "loss_grid_orig": mt["loss_kd"], "sec_orig": round(t_o, 1), "sec_rel": round(t_r, 1)}
    print(f"  [{nm}] orig={o} rel={r} cols_equal={o == r} sa/sb bit-equal={bit} ({t_o:.0f}s/{t_r:.0f}s)", flush=True)
res["all_equal"] = all(v["equal_cols"] and v["sa_sb_bitequal"] for v in res["rows"].values())
res["seconds"] = round(time.time() - t_all, 1)
json.dump(res, open(os.path.join(OUT, f"spec_{spec_i:02d}_{tissue}_{combo.replace('/', '_')}.json"), "w"), indent=1)
print(f"RESULT spec {spec_i} {tissue} {combo}: all_equal={res['all_equal']} in {res['seconds']}s", flush=True)
