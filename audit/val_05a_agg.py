"""Aggregate /tmp/val05a/pair_*.json: Mac original code vs Mac release code (bit-equality per component) and vs per_seed_25pairs.csv / 05a Kaggle v2.
Usage: val_05a_agg.py [val_dir] [per_seed_csv] [kaggle_v2_csv]"""
import glob, json, os, sys
import pandas as pd
vd = sys.argv[1] if len(sys.argv) > 1 else "/tmp/val05a"
ps = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "..", "..", "paper", "notes", "per_seed_25pairs.csv")
kv = sys.argv[3] if len(sys.argv) > 3 else "/tmp/o05a_v2/out_metrics/metrics_25pairs_seed0.csv"
COMP = ("nmi", "ari", "clisi", "asw", "iso_labels", "bio_v2", "xfer")
rows = []
for f in sorted(glob.glob(os.path.join(vd, "pair_*.json"))):
    d = json.load(open(f))
    for arm, v in d["arms"].items():
        r = {"pair": d["pair"], "arm": arm, "same_eval_idx": d["same_eval_idx"]}
        for k in COMP:
            r[f"o_{k}"], r[f"r_{k}"] = v["orig"][k], v["rel"][k]
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(vd, "val_orig_vs_release.csv"), index=False)
print(f"pairs={df.pair.nunique()} rows={len(df)}  same_eval_idx all: {bool(df.same_eval_idx.all())}")
print("component: bit-equal rows / rows (max |orig-rel|)")
for k in COMP:
    dd = (df[f"o_{k}"].astype(float) - df[f"r_{k}"].astype(float)).abs()
    print(f"  {k:10s} {int((dd == 0).sum())}/{len(df)}  max={dd.max():.2e}")
uneq = df[(sum((df[f"o_{k}"].astype(float) != df[f"r_{k}"].astype(float)).astype(int) for k in COMP)) > 0]
print(f"rows with any unequal component: {len(uneq)}")
if len(uneq):
    print(uneq[["pair", "arm"] + [c for k in COMP for c in (f"o_{k}", f"r_{k}")]].to_string(index=False))
# vs paper (per_seed_25pairs.csv, seed 0) and Kaggle v2: bio_v2 / xfer
try:
    p = pd.read_csv(ps)
    p = p[p["seed"] == 0] if "seed" in p else p
    pc = {c.lower(): c for c in p.columns}
    print("per_seed columns:", list(p.columns)[:14])
    m = df.merge(p.rename(columns={"pair": "pair", "arm": "arm"}), on=["pair", "arm"], how="left")
    for k, pk in (("bio_v2", "bio_v2"), ("xfer", "xfer_main")):
        if pk in m:
            m[f"d_{k}_orig_vs_paper"] = m[f"o_{k}"].astype(float) - m[pk].astype(float)
            m[f"d_{k}_rel_vs_paper"] = m[f"r_{k}"].astype(float) - m[pk].astype(float)
    kcsv = pd.read_csv(kv)
    kcsv = kcsv.rename(columns={"bio_v2": "kg_bio_v2", "xfer_main": "kg_xfer"})[["pair", "arm", "kg_bio_v2", "kg_xfer"]]
    m = m.merge(kcsv, on=["pair", "arm"], how="left")
    m["d_bio_v2_mac_vs_kaggle"] = m["r_bio_v2"].astype(float) - m["kg_bio_v2"].astype(float)
    m.to_csv(os.path.join(vd, "val_vs_paper_kaggle.csv"), index=False)
    for c in ("d_bio_v2_orig_vs_paper", "d_xfer_orig_vs_paper", "d_bio_v2_mac_vs_kaggle"):
        if c in m:
            s = m[c].abs()
            print(f"{c}: rows |d|<=5e-4: {int((s <= 5e-4).sum())}/{int(s.notna().sum())}  max={s.max():.4f}")
except Exception as e:
    print("paper/kaggle comparison skipped:", repr(e))
