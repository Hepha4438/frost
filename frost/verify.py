"""Paper verification suite (08_verify): compares seed-0 outputs against paper reference CSVs."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from frost.config import ARMS_CANONICAL, BENCHMARK_25_PAIRS, DEFAULT_VERIFY_TOL


METRICS_25PAIRS_COLS: Tuple[str, ...] = (
    "total_v2",
    "xfer_main",
    "batch_v2",
    "bio_v2",
    "st_ari",
    "pas_pred",
    "pas_true",
    "pas_abs_dev",
    "pas10_pred",
    "pas10_true",
    "pas10_abs_dev",
    "pas15_pred",
    "pas15_true",
)


def compare_25pairs_seed0(
    produced_df: pd.DataFrame,
    ref_csv_path: str,
    tol: float = DEFAULT_VERIFY_TOL,
) -> pd.DataFrame:
    """Compare seed-0 25-pair x 8-arm outputs against `paper/notes/per_seed_25pairs.csv`."""
    ref = pd.read_csv(ref_csv_path)
    ref0 = ref[ref["seed"] == 0].copy()
    prod0 = produced_df[produced_df["seed"] == 0].copy() if "seed" in produced_df.columns else produced_df.copy()

    rows: List[Dict[str, Any]] = []
    prod_idx = prod0.set_index(["pair", "arm"]) if not prod0.empty else pd.DataFrame()

    for _, r in ref0.iterrows():
        pair = r["pair"]
        arm = r["arm"]
        has_row = not prod_idx.empty and (pair, arm) in prod_idx.index
        p_row = prod_idx.loc[(pair, arm)] if has_row else None
        if isinstance(p_row, pd.DataFrame):
            p_row = p_row.iloc[0]

        for col in METRICS_25PAIRS_COLS:
            ref_val = r.get(col, np.nan)
            if pd.isna(ref_val):
                continue
            obs_val = float(p_row[col]) if (has_row and col in p_row.index and pd.notna(p_row[col])) else np.nan
            if np.isnan(obs_val):
                status = "MISSING"
                diff = np.nan
            else:
                diff = float(obs_val - float(ref_val))
                status = "PASS" if abs(diff) <= tol else "FAIL"
            rows.append({
                "suite": "benchmark_25pairs",
                "pair": pair,
                "arm": arm,
                "metric": col,
                "expected": float(ref_val),
                "observed": obs_val,
                "diff": diff,
                "abs_diff": abs(diff) if np.isfinite(diff) else np.nan,
                "status": status,
            })
    return pd.DataFrame(rows)


def compare_gate_86(
    produced_df: pd.DataFrame,
    ref_csv_path: str,
    tol: float = DEFAULT_VERIFY_TOL,
    exclude_seaad: bool = True,
) -> pd.DataFrame:
    """Compare microenvironment gate benchmark (real & shuffled) against `gate_86rows.csv` (excluding SEA-AD)."""
    ref = pd.read_csv(ref_csv_path)
    if exclude_seaad:
        ref = ref[~ref["dataset"].astype(str).str.startswith("SEA-AD")].copy()
    prod = produced_df.set_index(["dataset", "combo"]) if not produced_df.empty else pd.DataFrame()
    rows: List[Dict[str, Any]] = []

    for _, r in ref.iterrows():
        key = (r["dataset"], r["combo"])
        has_row = not prod.empty and key in prod.index
        p_row = prod.loc[key] if has_row else None
        if isinstance(p_row, pd.DataFrame):
            p_row = p_row.iloc[0]

        for col in ("real_on", "shuf_on", "lam_real", "w_real", "k_real", "lam_shuf", "w_shuf", "k_shuf"):
            exp = r[col]
            obs = p_row[col] if (has_row and col in p_row.index) else np.nan
            if pd.isna(obs):
                status = "MISSING"
                diff = np.nan
            elif isinstance(exp, (bool, np.bool_)):
                diff = 0.0 if bool(obs) == bool(exp) else 1.0
                status = "PASS" if diff == 0.0 else "FAIL"
            else:
                diff = float(obs) - float(exp)
                status = "PASS" if abs(diff) <= tol else "FAIL"
            rows.append({
                "suite": "gate_86",
                "pair": f"{r['dataset']}:{r['combo']}",
                "arm": "gate",
                "metric": col,
                "expected": exp,
                "observed": obs,
                "diff": diff,
                "abs_diff": abs(float(diff)) if isinstance(diff, float) and np.isfinite(diff) else np.nan,
                "status": status,
            })
    return pd.DataFrame(rows)


def compare_tma_malignant_seed0(
    produced_df: pd.DataFrame,
    ref_csv_path: str,
    tol: float = DEFAULT_VERIFY_TOL,
) -> pd.DataFrame:
    """Compare TMA CRC malignant classification metrics at seed 0 against `tma/results/metrics.csv`."""
    ref = pd.read_csv(ref_csv_path)
    ref0 = ref[ref["seed"] == 0].copy()
    prod0 = produced_df[produced_df["seed"] == 0] if "seed" in produced_df.columns else produced_df
    prod_idx = prod0.set_index(["scope", "level", "arm"]) if not prod0.empty else pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for _, r in ref0.iterrows():
        key = (r["scope"], r["level"], r["arm"])
        has_row = not prod_idx.empty and key in prod_idx.index
        p_row = prod_idx.loc[key] if has_row else None
        if isinstance(p_row, pd.DataFrame):
            p_row = p_row.iloc[0]
        for col in ("auroc", "auprc", "f1", "bacc"):
            exp = float(r[col])
            obs = float(p_row[col]) if (has_row and col in p_row.index) else np.nan
            diff = (obs - exp) if np.isfinite(obs) else np.nan
            status = "MISSING" if np.isnan(obs) else ("PASS" if abs(diff) <= tol else "FAIL")
            rows.append({
                "suite": "malignant_tma",
                "pair": f"cvt1crc/{r['scope']}/{r['level']}",
                "arm": r["arm"],
                "metric": col,
                "expected": exp,
                "observed": obs,
                "diff": diff,
                "abs_diff": abs(diff) if np.isfinite(diff) else np.nan,
                "status": status,
            })
    return pd.DataFrame(rows)


def compare_malignant_tables_seed0(
    produced_df: pd.DataFrame,
    ref_csv_path: str,
    tol: float = DEFAULT_VERIFY_TOL,
    suite_name: str = "malignant_tables",
) -> pd.DataFrame:
    """Compare seed-0 downstream malignant table metrics against paper summary CSVs (`primary_tier1_tier2b.csv`, `supp_tier2a_12pairs.csv`)."""
    ref = pd.read_csv(ref_csv_path)
    prod0 = produced_df[produced_df["seed"] == 0] if "seed" in produced_df.columns else produced_df
    prod_idx = prod0.set_index(["tissue", "combo", "task", "classifier", "arm"]) if not prod0.empty else pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for _, r in ref.iterrows():
        key = (r["tissue"], r["combo"], r["task"], r["classifier"], r["arm"])
        has_row = not prod_idx.empty and key in prod_idx.index
        p_row = prod_idx.loc[key] if has_row else None
        if isinstance(p_row, pd.DataFrame):
            p_row = p_row.iloc[0]
        for col in ("auroc", "auprc", "f1", "bacc", "cell_iou", "grid_dice_100", "grid_iou_100"):
            exp = r.get(f"{col}_mean", np.nan)
            if pd.isna(exp):
                continue
            exp = float(exp)
            ref_n_seeds = int(r.get("n_seeds", 1))
            ref_sd = float(r.get(f"{col}_sd", 0.0)) if pd.notna(r.get(f"{col}_sd", np.nan)) else 0.0
            obs = float(p_row[col]) if (has_row and col in p_row.index and pd.notna(p_row[col])) else np.nan
            diff = (obs - exp) if np.isfinite(obs) else np.nan
            eff_tol = tol if ref_n_seeds == 1 else max(tol, 3.0 * ref_sd)
            status = "MISSING" if np.isnan(obs) else ("PASS" if abs(diff) <= eff_tol else "FAIL")
            rows.append({
                "suite": suite_name,
                "pair": f"{r['tissue']}/{r['combo']}/{r['task']}",
                "arm": f"{r['arm']}({r['classifier']})",
                "metric": col,
                "expected": exp,
                "observed": obs,
                "diff": diff,
                "abs_diff": abs(diff) if np.isfinite(diff) else np.nan,
                "ref_n_seeds": ref_n_seeds,
                "ref_sd": ref_sd,
                "status": status,
            })
    return pd.DataFrame(rows)


def compare_imputation_seed0(
    produced_df: pd.DataFrame,
    ref_csv_path: str,
    tol: float = DEFAULT_VERIFY_TOL,
) -> pd.DataFrame:
    """Compare seed-0 imputation summary against `pair_seed_level_summary.csv`."""
    ref = pd.read_csv(ref_csv_path)
    ref0 = ref[ref["seed"] == 0].copy()
    prod0 = produced_df[produced_df["seed"] == 0] if "seed" in produced_df.columns else produced_df
    prod_idx = prod0.set_index(["pair_id", "method", "level"]) if not prod0.empty else pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for _, r in ref0.iterrows():
        key = (r["pair_id"], r["method"], r["level"])
        has_row = not prod_idx.empty and key in prod_idx.index
        p_row = prod_idx.loc[key] if has_row else None
        if isinstance(p_row, pd.DataFrame):
            p_row = p_row.iloc[0]
        for col in ("pcc_med", "ssim_med", "rmse_med", "js_med"):
            exp = float(r[col])
            obs = float(p_row[col]) if (has_row and col in p_row.index) else np.nan
            diff = (obs - exp) if np.isfinite(obs) else np.nan
            status = "MISSING" if np.isnan(obs) else ("PASS" if abs(diff) <= tol else "FAIL")
            if np.isnan(exp) and np.isnan(obs):   # metric undefined on both sides (e.g. too few bins at this level)
                status, diff = "PASS", 0.0
            rows.append({
                "suite": "imputation_cv",
                "pair": f"{r['pair_id']}[{r['level']}]",
                "arm": r["method"],
                "metric": col,
                "expected": exp,
                "observed": obs,
                "diff": diff,
                "abs_diff": abs(diff) if np.isfinite(diff) else np.nan,
                "status": status,
            })
    return pd.DataFrame(rows)


def compare_oop_seed0(
    produced_df: pd.DataFrame,
    ref_csv_path: str,
    tol: float = DEFAULT_VERIFY_TOL,
) -> pd.DataFrame:
    """Compare COAD out-of-panel seed-0 summary against `oop_summary_all.csv`."""
    ref = pd.read_csv(ref_csv_path)
    ref0 = ref[ref["seed"] == 0].copy()
    prod0 = produced_df[produced_df["seed"] == 0] if "seed" in produced_df.columns else produced_df
    prod_idx = prod0.set_index(["method", "k", "bin_um"]) if not prod0.empty else pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for _, r in ref0.iterrows():
        key = (r["method"], int(r["k"]), float(r["bin_um"]))
        has_row = not prod_idx.empty and key in prod_idx.index
        p_row = prod_idx.loc[key] if has_row else None
        if isinstance(p_row, pd.DataFrame):
            p_row = p_row.iloc[0]
        for col in ("pcc_med", "ssim_med", "rmse_med", "js_med"):
            exp = float(r[col])
            obs = float(p_row[col]) if (has_row and col in p_row.index) else np.nan
            diff = (obs - exp) if np.isfinite(obs) else np.nan
            status = "MISSING" if np.isnan(obs) else ("PASS" if abs(diff) <= tol else "FAIL")
            rows.append({
                "suite": "imputation_oop",
                "pair": f"coad_oop/k{int(r['k'])}/bin{int(r['bin_um'])}",
                "arm": r["method"],
                "metric": col,
                "expected": exp,
                "observed": obs,
                "diff": diff,
                "abs_diff": abs(diff) if np.isfinite(diff) else np.nan,
                "status": status,
            })
    return pd.DataFrame(rows)


RELEASE_BIT_TOL = 1e-12


def compare_release_run(
    produced_df: pd.DataFrame,
    release_csv_path: str,
    keys: List[str],
    suite: str,
    tol: float = RELEASE_BIT_TOL,
) -> pd.DataFrame:
    """Compare a produced table with the output of the release run (same table, same columns) cell by cell.

    Numeric cells must agree within `tol` (bit-equal in practice; two NaN count as equal), other cells must be equal.
    Rows present on one side only are reported as MISSING.
    """
    ref = pd.read_csv(release_csv_path)
    cols = [c for c in ref.columns if c in produced_df.columns and c not in keys]
    prod = produced_df.drop_duplicates(subset=keys).set_index(keys)
    rows: List[Dict[str, Any]] = []
    for _, r in ref.iterrows():
        key = tuple(r[k] for k in keys)
        key = key[0] if len(key) == 1 else key
        name = "|".join(str(r[k]) for k in keys)
        has = key in prod.index
        for col in cols:
            exp, obs = r[col], (prod.loc[key, col] if has else np.nan)
            e_num, o_num = isinstance(exp, (int, float, np.number)) and not isinstance(exp, (bool, np.bool_)), isinstance(obs, (int, float, np.number)) and not isinstance(obs, (bool, np.bool_))
            if not has:
                status, diff = "MISSING", np.nan
            elif e_num and o_num:
                if np.isnan(exp) and np.isnan(obs):
                    status, diff = "PASS", 0.0
                else:
                    diff = float(obs) - float(exp)
                    status = "PASS" if np.isfinite(diff) and abs(diff) <= tol else "FAIL"
            else:
                status, diff = ("PASS" if str(exp) == str(obs) else "FAIL"), np.nan
            rows.append({"suite": suite, "pair": name, "arm": "", "metric": col,
                         "expected": exp if e_num else np.nan, "observed": obs if o_num else np.nan,
                         "diff": diff, "abs_diff": abs(diff) if np.isfinite(diff) else (0.0 if status == "PASS" else np.nan), "status": status})
    # produced rows that the release run did not have
    ref_keys = set(tuple(x) for x in ref[keys].itertuples(index=False, name=None))
    for key in prod.index:
        k = key if isinstance(key, tuple) else (key,)
        if k not in ref_keys:
            rows.append({"suite": suite, "pair": "|".join(str(x) for x in k), "arm": "", "metric": "(row not in release run)",
                         "expected": np.nan, "observed": np.nan, "diff": np.nan, "abs_diff": np.nan, "status": "MISSING"})
    return pd.DataFrame(rows)


def summarize_verification(results_df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize total PASS, FAIL, and MISSING checks across all verification suites."""
    if results_df.empty:
        return {"total": 0, "pass": 0, "fail": 0, "missing": 0}
    counts = results_df["status"].value_counts().to_dict()
    by_suite = results_df.groupby(["suite", "status"]).size().unstack(fill_value=0).to_dict(orient="index")
    max_err = results_df.loc[results_df["abs_diff"].notna(), "abs_diff"].max() if results_df["abs_diff"].notna().any() else None
    return {
        "total": int(len(results_df)),
        "pass": int(counts.get("PASS", 0)),
        "fail": int(counts.get("FAIL", 0)),
        "missing": int(counts.get("MISSING", 0)),
        "max_abs_diff": float(max_err) if max_err is not None else None,
        "by_suite": by_suite,
    }
