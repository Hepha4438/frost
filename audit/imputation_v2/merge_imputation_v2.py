"""Merge the 5 imputation shards (07a1..07a5, Kaggle release, seed-level) into a NEW downstream table (does NOT overwrite reference_data/pair_seed_level_summary.csv).
Rule (FROST/owner): USHER seed 0 = new shard; USHER seed 1,2 = reference; FROST and FROST-EM seeds 0,1,2 = new shard where the shard has them, else reference (flagged in `source`).
Adds `source` (new|ref) and d_<metric> = value - reference value (same pair/method/level/seed; NaN when the reference has no such row, e.g. frost_em)."""
import pandas as pd, glob
REF = "reference_data/pair_seed_level_summary.csv"   # run from the repo root
SH = {"07a1": "/tmp/o07a1v4/out_imputation_cv_s1/pair_seed_level_summary_s0_1_2_s1.csv", "07a2": "/tmp/o07a2new/out_imputation_cv_s2/pair_seed_level_summary_s0_1_2_s2.csv",
      "07a3": "/tmp/o07a3/out_imputation_cv_s3/pair_seed_level_summary_s0_1_2_s3.csv", "07a4": "/tmp/o07a4v3/out_imputation_cv_s4/pair_seed_level_summary_s0_1_2_s4.csv",
      "07a5": "/tmp/o07a5/out_imputation_cv_s5/pair_seed_level_summary_s0_1_2_s5.csv"}
KEY = ["pair_id", "method", "level", "seed"]; MET = ["pcc_med", "ssim_med", "rmse_med", "js_med", "pcc_mean", "ssim_mean", "rmse_mean", "js_mean"]
ref = pd.read_csv(REF); new = pd.concat([pd.read_csv(f).assign(shard=k) for k, f in SH.items()], ignore_index=True)
assert not new.duplicated(KEY).any()
new = new[~((new.method == "usher") & (new.seed != 0))]          # usher: only seed 0 comes from the new run
new["source"] = "new"
refonly = ref.merge(new[KEY], on=KEY, how="left", indicator=True); refonly = refonly[refonly._merge == "left_only"].drop(columns="_merge")
refonly = refonly.assign(source="ref", shard="ref")
out = pd.concat([new, refonly], ignore_index=True)
r = ref.set_index(KEY)[MET].add_prefix("ref_")
out = out.merge(r.reset_index(), on=KEY, how="left")
for m in MET: out["d_" + m] = out[m] - out["ref_" + m]
out = out.drop(columns=["ref_" + m for m in MET]).sort_values(KEY).reset_index(drop=True)
out.to_csv("pair_seed_level_summary_v2.csv", index=False)
print(len(out), "rows;", out.groupby(["method", "source"]).size().to_dict())
cov = out.groupby(["pair_id", "method", "level"]).seed.apply(lambda s: sorted(s)); print("coverage (pair,method,level) with seeds != [0,1,2]:"); print(cov[cov.apply(lambda s: s != [0, 1, 2])].to_string())
print("usher seed0 |d| max per pair (new vs ref):"); u = out[(out.method == "usher") & (out.seed == 0)]; print(u.groupby("pair_id")[["d_" + m for m in MET]].apply(lambda g: g.abs().max().max()).round(6).to_string())
f = out[(out.method == "frost") & (out.source == "new")]; print("frost new vs ref |d| max per pair:"); print(f.groupby("pair_id")[["d_" + m for m in MET]].apply(lambda g: g.abs().max().max()).round(5).to_string())
print("frost new, d_pcc_med: mean %.5f min %.5f max %.5f" % (f.d_pcc_med.mean(), f.d_pcc_med.min(), f.d_pcc_med.max()))
