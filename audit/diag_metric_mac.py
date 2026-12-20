"""Mac: ORIGINAL metric code (run05c.cross_assay_ci + run11.build_eval_idx/metrics_pack) vs RELEASE evaluate_alignment
on IDENTICAL inputs (release lite data, release ctx, raw map = query PCA). Usage: diag_metric_mac.py <tissue> <q_assay> <t_assay> <rep> <root> <r_max>
env SCIB_PATH=/tmp/scib63 puts another scib_metrics first."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, "..", "..")
if os.environ.get("SCIB_PATH"): sys.path.insert(0, os.environ["SCIB_PATH"])
tissue, qa, ta, rep, root, rmax = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], float(sys.argv[6])
os.environ["TARGET_ASSAY"] = ta
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(REPO, "research", "scripts"))
import numpy as np, scib_metrics
import run05c as C, run11 as R11
from frost.data_prep import prepare_pair_representations
from frost.io import load_recoverable_classes
from frost.baselines import compute_mix_ref_indices
from frost.metrics import evaluate_alignment
print("scib_metrics", scib_metrics.__version__, "| sklearn", __import__("sklearn").__version__, flush=True)
ctx = prepare_pair_representations(tissue, qa, ta, rep, out_dir="/tmp/diag_metric_out", roots=[root], need_niche=False)
Fs, Fx, H = ctx["Fs"], ctx["Fx"], ctx["split_q"]["H"]
lq, lr = ctx["obs_q"]["label"].to_numpy(str), ctx["obs_r"]["label"].to_numpy(str)
S = load_recoverable_classes(tissue, f"{tissue}:{qa}/{rep}", target_assay=ta, roots=[root], generate_if_missing=True)
S = S if S is not None else sorted(set(lq[H]) & set(lr))
use_coarse = len(S) < 3
cg, _, _, ref = compute_mix_ref_indices(ctx["lab_q_c"], H, ctx["lab_r_c"], n_mix=6000, n_ref=20000, seed=0)
ls, lt = (ctx["lab_q_c"], ctx["lab_r_c"]) if use_coarse else (lq, lr)
G = cg if use_coarse else S
print("S_shared", S, "use_coarse", use_coarse, "n_H", len(H), "n_ref", len(ref), flush=True)
t = time.time()
rel = evaluate_alignment(Fs, Fx, H, ref, ls, lt, lq, lr, ctx["xy_q"], groups_ev=G, r_max_um=rmax, seed=0)
print(f"release {time.time()-t:.0f}s", {k: rel[k] for k in ("total_v2", "batch_v2", "bio_v2", "xfer_main", "st_ari", "pas_abs_dev") if k in rel}, flush=True)
# ---- original
ds = {"lab": lq, "lab_c": ctx["lab_q_c"], "H": H}; dx = {"lab": lr, "lab_c": ctx["lab_r_c"]}
mu = Fx.mean(0)
D = {qa: ds, ta: dx}
C.TARGET = ta
ev = C.cross_assay_ci(qa, D, {"raw": {qa: Fs - mu, ta: Fx - mu}}, S)["raw"]
idx_s, idx_t = R11.build_eval_idx({**ds, "lab": ls}, {**dx, "lab": lt}, G)
t = time.time(); mp = R11.metrics_pack(Fs, Fx, ls, lt, idx_s, idx_t)
orig = {**{k: mp[k] for k in ("total_v2", "batch_v2", "bio_v2")}, "xfer_S": ev["xfer_S"], "xfer_coarse": ev["xfer_coarse"]}
print(f"original {time.time()-t:.0f}s", orig, "warn", mp["_warnings"], flush=True)
print("DIFF total_v2 %.4f batch_v2 %.4f bio_v2 %.4f xfer %.4f" % (rel["total_v2"] - orig["total_v2"], rel["batch_v2"] - orig["batch_v2"], rel["bio_v2"] - orig["bio_v2"],
      rel["xfer_main"] - orig["xfer_coarse" if use_coarse else "xfer_S"]), flush=True)
print("components orig:", {k: mp[k] for k in ("ilisi", "clisi", "kbet", "nmi", "ari", "asw", "bras", "graph_conn", "iso_labels")}, flush=True)
json.dump({"release": {k: v for k, v in rel.items() if k != "scib_warnings"}, "orig": orig, "orig_components": {k: mp[k] for k in mp if not k.startswith("_")}},
          open(f"/tmp/diag_metric_{tissue}_{qa}_{os.environ.get('TAG','a')}.json", "w"), default=str, indent=1)
