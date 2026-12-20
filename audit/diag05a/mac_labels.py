"""Mac, labels only: raw + coarse labels of q and r produced by the ORIGINAL run04.load_assay + run04b.to_coarse (script package of the original kernel of the pair,
ORIG_DIR) vs the release ctx (frost.data_prep.prepare_pair_representations: lab_q, lab_r, lab_q_c, lab_r_c). Prints md5 + array_equal.
Usage: mac_labels.py <pair_idx>; env ROOT (release data root), LITE (dir with <assay>_sub.h5ad for the original loader), EMB (emb_scgpt dir or empty), SCIB_PATH."""
import os, sys, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); REL = os.path.abspath(os.path.join(HERE, "..", ".."))
pi = int(sys.argv[1]); ORIG = f"/tmp/diag05a_orig/pair_{pi:02d}"
sys.path.insert(0, REL); sys.path.insert(0, ORIG)
import numpy as np
from frost.config import BENCHMARK_25_PAIRS
spec = BENCHMARK_25_PAIRS[pi]; q_assay, rep = spec.combo.split("/"); tissue, ta = spec.tissue, spec.target_assay
os.environ.update({"TISSUE": tissue, "TARGET_ASSAY": ta, "LITE_DIR": os.environ["LITE"]})
if os.environ.get("EMB"): os.environ["EMB_SCGPT"] = os.environ["EMB"]
import run04 as R, run04b as B
from frost.data_prep import prepare_pair_representations
md5 = lambda a: hashlib.md5(np.ascontiguousarray(np.asarray(a).astype(str).astype("U64")).tobytes()).hexdigest()[:12]
ctx = prepare_pair_representations(tissue, q_assay, ta, rep, out_dir=f"/tmp/diag05a_lab_{pi}", need_niche=False, roots=[os.environ["ROOT"]])
out = {"pair": spec.paper_name, "ORIG_run04b": __import__("hashlib").md5(open(B.__file__, "rb").read()).hexdigest()[:8], "LITE": R.LITE, "EMB_DIRS": R.EMB_DIRS, "cmp": {}}
for side, assay, rl, rlc in (("q", q_assay, ctx["obs_q"]["label"].to_numpy(str), ctx["lab_q_c"]), ("r", ta, ctx["obs_r"]["label"].to_numpy(str), ctx["lab_r_c"])):
    X, obs, var, src = R.load_assay(assay); del X
    lo = obs["label"].to_numpy().astype(str); lc = B.to_coarse(lo)
    out["cmp"][side] = {"n_orig": int(len(lo)), "n_rel": int(len(rl)), "src": src,
                        "raw_equal": bool(len(lo) == len(rl) and np.array_equal(lo, rl)), "coarse_equal": bool(len(lc) == len(rlc) and np.array_equal(lc, np.asarray(rlc).astype(str))),
                        "md5_raw_orig": md5(lo), "md5_raw_rel": md5(rl), "md5_coarse_orig": md5(lc), "md5_coarse_rel": md5(rlc),
                        "coarse_classes_orig": sorted(set(lc)), "coarse_classes_rel": sorted(set(np.asarray(rlc).astype(str)))}
    print(f"[{spec.paper_name}] {side} ({assay}): n {len(lo)}/{len(rl)} raw_equal={out['cmp'][side]['raw_equal']} coarse_equal={out['cmp'][side]['coarse_equal']} "
          f"coarse classes orig={out['cmp'][side]['coarse_classes_orig']} rel={out['cmp'][side]['coarse_classes_rel']}", flush=True)
os.makedirs(os.path.join(HERE, "mac_labels"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "mac_labels", f"pair_{pi:02d}.json"), "w"), indent=1)
