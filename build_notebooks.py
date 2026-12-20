"""Generate standalone Kaggle notebooks in `frost_release/notebooks/`.

Usage:
    python3 build_notebooks.py
"""

from __future__ import annotations

import base64
import io
import json
import os
import tarfile
from typing import Any, Dict, List


HERE = os.path.dirname(os.path.abspath(__file__))
FROST_PKG_DIR = os.path.join(HERE, "frost")
REF_DATA_DIR = os.path.join(HERE, "reference_data")
OUT_NB_DIR = os.path.join(HERE, "notebooks")


def _encode_payload(include_ref_data: bool = False) -> str:
    """Bundle clean `frost/` Python library modules (and optional verification CSVs for 08_verify only)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for root, _, files in os.walk(FROST_PKG_DIR):
            if "__pycache__" in root:
                continue
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                full = os.path.join(root, fn)
                tar.add(full, arcname=os.path.relpath(full, HERE))
        if include_ref_data and os.path.isdir(REF_DATA_DIR):
            for fn in sorted(os.listdir(REF_DATA_DIR)):
                if fn.endswith(".csv"):
                    full = os.path.join(REF_DATA_DIR, fn)
                    tar.add(full, arcname=os.path.relpath(full, HERE))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _md(text: str, cid: str = "") -> Dict[str, Any]:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    cell: Dict[str, Any] = {"cell_type": "markdown", "metadata": {}, "source": lines}
    if cid:
        cell["id"] = cid
    return cell


def _code(text: str, cid: str = "") -> Dict[str, Any]:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    cell: Dict[str, Any] = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}
    if cid:
        cell["id"] = cid
    return cell


def _bootstrap_cell(pkg_b64: str, need_scib: bool = False, need_scgpt: bool = False, need_scanpy: bool = False, need_singler: bool = False) -> str:
    scib_check = ', ("scib_metrics", "scib-metrics==0.6.2"), ("pynndescent", "pynndescent==0.6.0"), ("igraph", "igraph==1.0.0")' if need_scib else ""
    scib_pin_block = '''
# fail-fast: a pre-installed scib-metrics of another version would silently skip the pin above (graph_connectivity differs in 0.6.3)
import importlib.metadata as _imd
if _imd.version("scib-metrics") != "0.6.2":
    print("[scib pin] found scib-metrics", _imd.version("scib-metrics"), "-> force-reinstalling 0.6.2", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", "scib-metrics==0.6.2"])
    importlib.invalidate_caches()
assert _imd.version("scib-metrics") == "0.6.2", "scib-metrics must be 0.6.2, got " + _imd.version("scib-metrics")
for _pkg in ("scib-metrics", "pynndescent", "igraph", "leidenalg", "numba", "numpy"):
    try:
        print("[versions]", _pkg, _imd.version(_pkg), flush=True)
    except _imd.PackageNotFoundError:
        print("[versions]", _pkg, "not installed", flush=True)
''' if need_scib else ""
    singler_block = '''
import subprocess as _sp_sr
for _mod, _spec in [("singler", "singler"), ("celldex", "celldex")]:
    try:
        importlib.import_module(_mod)
    except ImportError:
        _sp_sr.run([sys.executable, "-m", "pip", "install", "-q", _spec], check=False)
''' if need_singler else ""
    scanpy_block = '''
import subprocess as _sp_sc
for _mod, _spec in [
    ("natsort", "natsort"),
    ("array_api_compat", "array-api-compat"),
    ("legacy_api_wrap", "legacy-api-wrap"),
    ("session_info2", "session-info2"),
    ("fast_array_utils", "fast-array-utils"),
    ("scverse_misc", "scverse-misc"),
    ("scanpy", "scanpy==1.12.6"),
]:
    try:
        importlib.import_module(_mod)
    except ImportError:
        _sp_sc.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", _spec], check=False)
import scanpy
''' if (need_scanpy or need_scgpt) else ""
    scgpt_block = '''
import subprocess as _sp
SGS_DIR = "/tmp/scGPT-spatial"
if not os.path.isdir(SGS_DIR):
    _sp.run(["git", "clone", "-q", "https://github.com/bowang-lab/scGPT-spatial.git", SGS_DIR], check=True, timeout=900)
_sp.run(["git", "-C", SGS_DIR, "checkout", "-q", "f9442d777ba47cd3dcac8253833a233ff5bf7262"], check=True, timeout=300)
print("[scGPT-spatial] commit", _sp.check_output(["git", "-C", SGS_DIR, "rev-parse", "HEAD"], text=True).strip(), flush=True)
if SGS_DIR not in sys.path:
    sys.path.insert(0, SGS_DIR)
try:
    import einops
except ImportError:
    _sp.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "einops"], check=False)
    import einops
''' if need_scgpt else ""

    return f'''# Unpack the `frost` library and ensure required packages without upgrading numpy.
import base64, importlib, io, os, subprocess, sys, tarfile

WORK_DIR = os.environ.get("FROST_WORK_DIR", "/kaggle/working" if os.path.exists("/kaggle/working") else os.getcwd())
os.makedirs(WORK_DIR, exist_ok=True)
PKG_B64 = "{pkg_b64}"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PKG_B64)), mode="r:gz") as tf:
    tf.extractall(WORK_DIR)
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

for _mod, _spec in [("ot", "POT==0.9.7.post1"), ("anndata", "anndata==0.11.4"){scib_check}]:
    try:
        importlib.import_module(_mod)
    except ImportError:
        _args = [sys.executable, "-m", "pip", "install", "-q"]
        if "anndata" in _spec:
            _args.append("--no-deps")
        _args.append(_spec)
        subprocess.check_call(_args)
{scib_pin_block}{scanpy_block}{scgpt_block}{singler_block}{_ISO_BLOCK}import frost
print(f"FROST v{{frost.__version__}} ready | WORK_DIR={{WORK_DIR}}")'''



_ISO_BLOCK = """
def _diag(cmd, title):
    print(f"===== {title} =====", flush=True)
    try:
        _r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        print((_r.stdout or "") + (_r.stderr or ""), flush=True)
    except Exception as _e:
        print(f"[{title}] unavailable: {_e!r}", flush=True)

_diag([sys.executable, "-m", "pip", "freeze"], "pip freeze")
_diag([sys.executable, "-c", "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.__config__.show()); print(torch.__config__.parallel_info())"], "torch config")
_diag(["lscpu"], "lscpu")
_diag(["nvidia-smi"], "nvidia-smi")


def run_isolated(script, env_extra):
    # Run a notebook worker in a FRESH process whose environment is set before numpy/BLAS are loaded.
    # env_extra must be the exact environment of the original kernel's command line.
    env = dict(os.environ)
    env["PYTHONPATH"] = WORK_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["FROST_WORK_DIR"] = WORK_DIR
    env.update(env_extra)
    print("[run_isolated]", script, {k: env_extra[k] for k in sorted(env_extra)}, flush=True)
    _p = subprocess.Popen([sys.executable, "-u", os.path.abspath(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for _line in _p.stdout:
        print(_line, end="", flush=True)
    _rc = _p.wait()
    if _rc != 0:
        raise RuntimeError(f"{script} exited with code {_rc}")
"""

ENV_RUN45 = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1", "RESUME": "1"}  # 143*/144*/133*/137-*-d5:cell6
ENV_IMP = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "NN_JOBS": "4", "PYTHONUNBUFFERED": "1", "RESUME": "1"}  # rescore_*:cell5 (+RESUME in cell1), 161-imp-coad-oop:cell5
ENV_MALIG = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "NN_JOBS": "4", "PYTHONUNBUFFERED": "1"}  # 162*:cell5


def _iso(name: str, env: Dict[str, str], code: str, scgpt: bool = False) -> List[Dict[str, Any]]:
    """Two cells: `%%writefile` worker (readable code) + `run_isolated` call with the original kernel's exact env."""
    prelude = 'import os, sys\nWORK_DIR = os.environ["FROST_WORK_DIR"]\nif WORK_DIR not in sys.path:\n    sys.path.insert(0, WORK_DIR)\n'
    if scgpt:
        prelude += 'SGS_DIR = "/tmp/scGPT-spatial"\nif SGS_DIR not in sys.path:\n    sys.path.insert(0, SGS_DIR)\n'
    fn = f"_iso_{name}.py"
    return [_code(f"%%writefile {fn}\n" + prelude + code), _code(f"run_isolated({fn!r}, {env!r})")]



def _iso_pairwise(name: str, env: Dict[str, str], code: str, n_pairs: int = 25, pairs=None, agg: bool = True) -> List[Dict[str, Any]]:
    """Like `_iso` but the run cell launches one fresh process per pair (PAIR_IDX) then (agg=True) an AGG process; per-pair CSVs make it resumable.
    `pairs` restricts the pair indices of this notebook (05a is split in 05a1-05a3 + the separate AGG notebook 05a4)."""
    cells = _iso(name, env, code)
    fn = f"_iso_{name}.py"
    pairs = list(range(n_pairs)) if pairs is None else list(pairs)
    cells[1] = _code(
        "import os\n"
        f"_env = {env!r}\n"
        f"for _i in {pairs!r}:\n"
        "    if os.path.exists(os.path.join(WORK_DIR, 'out_metrics', f'metrics_pair_{_i:02d}.csv')):\n"
        "        print(f'[resume] pair {_i} already done'); continue\n"
        f"    run_isolated({fn!r}, {{**_env, 'PAIR_IDX': str(_i)}})"
        + (f"\nrun_isolated({fn!r}, {{**_env, 'PAIR_IDX': 'AGG'}})" if agg else "")
    )
    return cells


def _save_nb(slug: str, cells: List[Dict[str, Any]]) -> str:
    os.makedirs(OUT_NB_DIR, exist_ok=True)
    for i, c in enumerate(cells):
        c.setdefault("id", f"{slug}-c{i}")
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = os.path.join(OUT_NB_DIR, f"{slug}.ipynb")
    with open(path, "w") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    return path


def build_all() -> List[str]:
    pkg_b64 = _encode_payload(include_ref_data=False)
    verify_b64 = _encode_payload(include_ref_data=True)

    boot_std = _bootstrap_cell(pkg_b64)
    boot_singler = _bootstrap_cell(pkg_b64, need_singler=True)
    boot_usher = _bootstrap_cell(pkg_b64, need_scanpy=True)
    boot_scib = _bootstrap_cell(pkg_b64, need_scib=True)
    boot_scib_ref = _bootstrap_cell(verify_b64, need_scib=True)
    boot_scgpt = _bootstrap_cell(pkg_b64, need_scgpt=True)
    boot_verify = _bootstrap_cell(verify_b64)

    paths: List[str] = []

    # ------------------------------------------------------------------
    # 00_setup
    # ------------------------------------------------------------------
    paths.append(_save_nb("00_setup", [
        _md("# 00 — Environment Setup & Upstream USHER Integrity Verification\n\nValidates pinned libraries, GPU hardware, clones unmodified upstream `rohitsinghlab/usher` at exact commit `5e9d97a22faa479ee2b854dbb9c359e71433bab2`, verifies `frost-release-ccby-data` mount, and prints source license audit."),
        _code(boot_scib),
        _code('''import platform, torch, numpy, scipy, sklearn, anndata, ot, scib_metrics
from frost.em.upstream_usher import ensure_upstream_usher, verify_upstream_integrity
from frost.data_prep import audit_source_redistribution
from frost.io import find_path

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("numpy:", numpy.__version__, "| scipy:", scipy.__version__, "| sklearn:", sklearn.__version__)
print("anndata:", anndata.__version__, "| POT:", ot.__version__, "| scib_metrics:", scib_metrics.__version__, "| igraph:", __import__("igraph").__version__)

usher_src = ensure_upstream_usher(os.path.join(WORK_DIR, "usher_upstream"))
verify_upstream_integrity(usher_src)
print("Upstream USHER integrity checks PASSED.")
print("scGPT-spatial weights path:", find_path(["best_model.pt"]))
print("DLPFC lite path:", find_path(["dlpfc_ref_sub.h5ad"]))

audit_df = audit_source_redistribution()
print("\\n=== Data Source License Audit ===")
print(audit_df[["source_key", "license", "redistributable", "n_benchmark_pairs"]].to_string(index=False))'''),
    ]))

    # ------------------------------------------------------------------
    # 01a_prep_spatch_coad
    # ------------------------------------------------------------------
    paths.append(_save_nb("01a_prep_spatch_coad", [
        _md("# 01a — SPATCH COAD Download & Preprocessing (Original Source)\n\nDownloads raw SPATCH COAD transcriptome H5ADs directly from the SPATCH portal public shares (without redistributing SPATCH), builds stratified 50k lite H5ADs + full obs coordinate tables, and computes `scGPT-spatial` embeddings for `xenium5k`, `visiumhd_ff`, and `stereoseq` using V1 weights from `frost-release-ccby-data`."),
        _code(boot_scgpt),
        _code('''import shutil
from frost.data_prep import compute_scgpt_embeddings_for_assay, prepare_spatch_from_origin
from frost.io import find_path

assays = ("xenium5k", "cosmx6k", "visiumhd_ffpe", "stereoseq", "visiumhd_ff")
lite_dir = prepare_spatch_from_origin("coad", assays=assays, work_dir=WORK_DIR, n_sub=50000, min_per_type=200, seed=0)
shutil.rmtree(os.path.join(WORK_DIR, "_raw_spatch_coad"), ignore_errors=True)

ckpt_path = find_path(["best_model.pt"])
assert ckpt_path is not None, "Attach frost-release-ccby-data containing scgpt_spatial_v1/best_model.pt"
model_dir = os.path.dirname(ckpt_path)

emb_dir = os.path.join(WORK_DIR, "coad", "emb_scgpt")
os.makedirs(emb_dir, exist_ok=True)
for assay in ("xenium5k", "visiumhd_ff", "stereoseq"):
    compute_scgpt_embeddings_for_assay(
        os.path.join(lite_dir, f"{assay}_sub.h5ad"),
        model_dir=model_dir,
        out_npy=os.path.join(emb_dir, f"{assay}_final.npy"),
        out_obs_csv=os.path.join(emb_dir, f"{assay}_obs.csv"),
        scgpt_repo_dir=SGS_DIR,
    )
    print(f"[COAD scGPT] Embedded {assay}")'''),
    ]))

    # ------------------------------------------------------------------
    # 01b1_prep_spatch_ov / 01b2_prep_spatch_hcc
    # ------------------------------------------------------------------
    _CODE_01B = '''import shutil
from frost.data_prep import compute_scgpt_embeddings_for_assay, precompute_pair_niche_cache, prepare_spatch_from_origin
from frost.io import find_path

ckpt_path = find_path(["best_model.pt"])
assert ckpt_path is not None, "Attach frost-release-ccby-data containing scgpt_spatial_v1/best_model.pt"
model_dir = os.path.dirname(ckpt_path)

spec_emb = {
    "ov": ("xenium5k", "visiumhd_ff", "visiumhd_ffpe", "stereoseq"),
    "hcc": ("xenium5k", "visiumhd_ffpe", "stereoseq"),
}
all_assays = ("xenium5k", "cosmx6k", "visiumhd_ffpe", "stereoseq", "visiumhd_ff")

for tissue in ("ov", "hcc"):
    tmp_full_root = "/tmp/frost_spatch_full"
    lite_dir = prepare_spatch_from_origin(
        tissue, assays=all_assays, work_dir=WORK_DIR, n_sub=50000, min_per_type=200,
        seed=0, save_full=False, full_root=tmp_full_root,
    )
    # Precompute exact full-tissue 50-PC joint niche caches before deleting full H5ADs
    niche_dir = os.path.join(WORK_DIR, f"niche_{tissue}")
    for q_asy in ("cosmx6k", "visiumhd_ffpe", "stereoseq", "visiumhd_ff"):
        precompute_pair_niche_cache(tissue, q_asy, "xenium5k", out_dir=niche_dir, roots=[WORK_DIR, tmp_full_root])
        print(f"[{tissue.upper()} niche] Cached full-tissue niche for {q_asy}")
    shutil.rmtree(tmp_full_root, ignore_errors=True)
    shutil.rmtree(os.path.join("/tmp/frost_raw", f"spatch_{tissue}"), ignore_errors=True)
    emb_dir = os.path.join(WORK_DIR, tissue, "emb_scgpt")
    os.makedirs(emb_dir, exist_ok=True)
    for assay in spec_emb[tissue]:
        compute_scgpt_embeddings_for_assay(
            os.path.join(lite_dir, f"{assay}_sub.h5ad"),
            model_dir=model_dir,
            out_npy=os.path.join(emb_dir, f"{assay}_final.npy"),
            out_obs_csv=os.path.join(emb_dir, f"{assay}_obs.csv"),
            scgpt_repo_dir=SGS_DIR,
        )
        print(f"[{tissue.upper()} scGPT] Embedded {assay}")'''
    # 01b is split per tissue (one Kaggle kernel each) so that neither kernel approaches the 12 h session limit
    for _nm, _t in (("01b1_prep_spatch_ov", "ov"), ("01b2_prep_spatch_hcc", "hcc")):
        _c = _CODE_01B.replace('for tissue in ("ov", "hcc"):', f'for tissue in ("{_t}",):')
        assert _c != _CODE_01B
        # progress logging only (flush + elapsed time); no change to computation
        _c = "import time as _t0m\n_T0 = _t0m.time()\ndef _p(m): print(f'[{_t0m.time()-_T0:8.0f}s] {m}', flush=True)\n" + _c
        for _o, _n in (
            ("    tmp_full_root = \"/tmp/frost_spatch_full\"\n", "    _p(f'{tissue}: start download + lite prep')\n    tmp_full_root = \"/tmp/frost_spatch_full\"\n"),
            ("    # Precompute exact full-tissue", "    _p(f'{tissue}: lite prep done')\n    # Precompute exact full-tissue"),
            ("        print(f\"[{tissue.upper()} niche] Cached full-tissue niche for {q_asy}\")", "        print(f\"[{tissue.upper()} niche] Cached full-tissue niche for {q_asy}\", flush=True)\n        _p(f'{tissue}: niche {q_asy} done')"),
            ("        print(f\"[{tissue.upper()} scGPT] Embedded {assay}\")", "        print(f\"[{tissue.upper()} scGPT] Embedded {assay}\", flush=True)\n        _p(f'{tissue}: scGPT {assay} done')"),
            ("    for assay in spec_emb[tissue]:\n", "    _p(f'{tissue}: niche caches done, start scGPT embeddings')\n    for assay in spec_emb[tissue]:\n"),
        ):
            assert _c.count(_o) == 1, _o
            _c = _c.replace(_o, _n)
        paths.append(_save_nb(_nm, [
            _md(f"# {_nm[:4]} — SPATCH {_t.upper()} Download & Preprocessing (Original Source)\n\nDownloads raw SPATCH {_t.upper()} transcriptome H5ADs directly from public portal shares, builds stratified 50k lite H5ADs, precomputes full-tissue niche caches, and computes `scGPT-spatial` embeddings using V1 weights from `frost-release-ccby-data`. (01b1 = OV, 01b2 = HCC; split so each kernel stays well below the 12 h Kaggle session limit.)"),
            _code(boot_scgpt),
            _code(_c),
        ]))

    # ------------------------------------------------------------------
    # 01c_prep_nsclc_tma (primary benchmark cohorts: NSCLC + 5 primary TMA pairs)
    # ------------------------------------------------------------------
    paths.append(_save_nb("01c_prep_nsclc_tma", [
        _md("# 01c — NSCLC Lung13 & Primary 5 Wang TMA Pairs (Zenodo Original Sources)\n\nDownloads NSCLC CosMx (`Zenodo:15487520`) and Wang et al. 2025 TMA (`Zenodo:16848917`) directly from Zenodo (using `/tmp/frost_raw` staging so `/kaggle/working` stays compact) and constructs lite/full H5ADs for NSCLC Lung13 and the 5 primary TMA benchmark pairs."),
        _code(boot_singler),
        _code('''import os, shutil
from frost.data_prep import fetch_zenodo_wang_tma, prepare_nsclc_from_zenodo, prepare_tma_from_zenodo
from frost.io import find_path

# 1. NSCLC Lung13 + 7 reference slices
nsclc_lite = prepare_nsclc_from_zenodo(WORK_DIR)
shutil.rmtree("/tmp/frost_raw/nsclc_zenodo", ignore_errors=True)
print("NSCLC ready at:", nsclc_lite)

# 2. Primary 5 benchmark TMA cohorts (nTMA Ovarian, Prostate; tTMA1 CRC; tTMA2 Kidney, Lymphoma)
tma_archives = fetch_zenodo_wang_tma("/tmp/frost_raw", extract_h5ad=False)
fig1 = find_path(["Fig_1.xlsx"], roots=[tma_archives["source_data_dir"]])
if fig1 is not None:
    shutil.copy2(fig1, os.path.join(WORK_DIR, "Fig_1.xlsx"))

primary_tma_filters = ("cvtmaovarian", "cvtmaprostate", "cvt1crc", "cvt2kidney", "cvt2nonhodgkinslymph")
built_tma = prepare_tma_from_zenodo(
    WORK_DIR,
    groups=("nTMA", "tTMA1_merscope", "tTMA2"),
    bo_filter=primary_tma_filters,
    save_full=True,
)
print("Built primary TMA cohorts:", sorted(built_tma.keys()))'''),
    ]))

    # ------------------------------------------------------------------
    # 01c2_embed_nsclc_ref (GPU scGPT embedding of the pooled NSCLC reference, needed by Gate-78 lung13/scgpt)
    # ------------------------------------------------------------------
    paths.append(_save_nb("01c2_embed_nsclc_ref", [
        _md("# 01c2 — scGPT-spatial Embedding of the Pooled NSCLC Reference (`nsclc_ref`)\n\nEmbeds `nsclc_ref_sub.h5ad` from kernel 01c with `scGPT-spatial` V1 weights on GPU (fp16 autocast, as in the original 76e/77e pipeline). Used by `05b` for the Gate-78 `lung13/scgpt` row."),
        _code(boot_scgpt),
        _code('''import os
from frost.data_prep import compute_scgpt_embeddings_for_assay
from frost.io import find_path

ns_h5 = find_path(["scen1_nsclc_lite/nsclc_ref_sub.h5ad"])
ckpt = find_path(["best_model.pt"])
assert ns_h5 and ckpt, (ns_h5, ckpt)
emb_dir = os.path.join(WORK_DIR, "nsclc", "emb_scgpt")
compute_scgpt_embeddings_for_assay(
    ns_h5,
    model_dir=os.path.dirname(ckpt),
    out_npy=os.path.join(emb_dir, "nsclc_ref_final.npy"),
    out_obs_csv=os.path.join(emb_dir, "nsclc_ref_obs.csv"),
    scgpt_repo_dir=SGS_DIR,
)
print("[NSCLC scGPT] Embedded nsclc_ref")'''),
    ]))

    # ------------------------------------------------------------------
    # 01d_prep_tma_gate (extra Gate-78 TMA cohorts, lite only)
    # ------------------------------------------------------------------
    paths.append(_save_nb("01d_prep_tma_gate", [
        _md("# 01d — Extra Wang TMA Cohorts for Gate-78 Specificity Benchmark\n\nDownloads Wang TMA (`Zenodo:16848917`) into `/tmp/frost_raw` and saves compact lite H5ADs (`save_full=False`) for the remaining nTMA/tTMA1/tTMA2 cohorts used in the 78-cohort microenvironment gate benchmark."),
        _code(boot_singler),
        _code('''from frost.data_prep import prepare_tma_from_zenodo

primary_tma_filters = ("cvtmaovarian", "cvtmaprostate", "cvt1crc", "cvt2kidney", "cvt2nonhodgkinslymph")
built_gate = prepare_tma_from_zenodo(
    WORK_DIR,
    groups=("nTMA", "tTMA1_merscope", "tTMA1_cosmx", "tTMA2"),
    bo_exclude=primary_tma_filters,
    save_full=False,
)
print("Built Gate-78 extra TMA cohorts:", sorted(built_gate.keys()))'''),
    ]))

    # ------------------------------------------------------------------
    # 02_baselines
    # ------------------------------------------------------------------
    paths.append(_save_nb("02_baselines", [
        _md("# 02 — Deterministic Alignment Baselines (`raw`, `center`, `CORAL`, `MNN-ref`)\n\nComputes deterministic baselines across all 25 benchmark pairs (CPU) and saves aligned embeddings for downstream evaluation and verification."),
        _code(boot_std),
        *_iso("02", ENV_RUN45, '''import time, numpy as np, pandas as pd
from frost.config import BENCHMARK_25_PAIRS
from frost.baselines import align_raw, align_center, align_coral, align_mnn_ref
from frost.data_prep import prepare_pair_representations

OUT_DIR = os.path.join(WORK_DIR, "out_baselines")
os.makedirs(OUT_DIR, exist_ok=True)
SUBGROUP = os.environ.get("FROST_SUBGROUP", "").strip()

timings = []
for spec in BENCHMARK_25_PAIRS:
    if SUBGROUP and spec.subgroup != SUBGROUP:
        continue
    q_assay, rep = spec.combo.split("/")
    ctx = prepare_pair_representations(spec.tissue, q_assay, spec.target_assay, rep, out_dir=OUT_DIR, need_niche=False)
    Fs, Fx, T = ctx["Fs"], ctx["Fx"], ctx["split_q"]["T"]

    tag = f"{spec.tissue}__{spec.combo.replace('/', '_')}"
    t0 = time.perf_counter()
    np.save(os.path.join(OUT_DIR, f"{tag}__raw.npy"), align_raw(Fs, Fx, T).astype(np.float32))
    np.save(os.path.join(OUT_DIR, f"{tag}__center.npy"), align_center(Fs, Fx, T).astype(np.float32))
    np.save(os.path.join(OUT_DIR, f"{tag}__CORAL.npy"), align_coral(Fs, Fx, T).astype(np.float32))
    F_mnn, n_mnn = align_mnn_ref(Fs, Fx, T)
    np.save(os.path.join(OUT_DIR, f"{tag}__MNN-ref.npy"), F_mnn.astype(np.float32))
    dt = round(time.perf_counter() - t0, 2)
    timings.append({"pair": spec.paper_name, "n_mnn": n_mnn, "seconds": dt})
    print(f"[Baselines] {spec.paper_name}: n_mnn={n_mnn} ({dt}s)")

pd.DataFrame(timings).to_csv(os.path.join(OUT_DIR, "baseline_timings.csv"), index=False)'''),
    ]))

    # ------------------------------------------------------------------
    # 03a/b1/b2/b3/c_usher_<subgroup>
    # ------------------------------------------------------------------
    for sub_code, subgroup, tissue_filter, title in (
        ("03a_usher_kb1", "kb1", None, "KB1 (8 pairs: DLPFC 3, NSCLC Lung13, Heart 4)"),
        ("03b1_usher_spatch_coad", "spatch", "coad", "KB2 SPATCH COAD (4 pairs)"),
        ("03b2_usher_spatch_ov", "spatch", "ov", "KB2 SPATCH OV (4 pairs)"),
        ("03b3_usher_spatch_hcc", "spatch", "hcc", "KB2 SPATCH HCC (4 pairs)"),
        ("03c_usher_tma", "tma", None, "KB2 Wang TMA (5 pairs: Ovarian, Prostate, Kidney, Lymphoma, tTMA1 CRC)"),
    ):
        _t_cond = f' or spec.tissue != "{tissue_filter}"' if tissue_filter else ""
        paths.append(_save_nb(sub_code, [
            _md(f"# {sub_code} — Upstream USHER Baseline (seed=0) — {title}\n\nRuns unmodified upstream `rohitsinghlab/usher@5e9d97a22faa479ee2b854dbb9c359e71433bab2` (`hidden_dim=512`, `n_iters=25`, `epsilon=0.05`, exact APSP, expression-trained logistic-regression `M_aux` per `run38 b1` / `run05c`) in isolated per-pair CUDA subprocesses at `seed=0`."),
            _code(boot_usher),
            _code(f'''import json, os, subprocess, sys, pandas as pd
from frost.config import BENCHMARK_25_PAIRS
from frost.em.upstream_usher import ensure_upstream_usher, verify_upstream_integrity

OUT_DIR = os.path.join(WORK_DIR, "out_usher_{sub_code}")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 0

usher_src = ensure_upstream_usher(os.path.join(WORK_DIR, "usher_upstream"))
verify_upstream_integrity(usher_src)

PAIR_WORKER = """
import json, os, numpy as np
from frost.baselines import (
    compute_auxiliary_celltype_probs,
    compute_lr_auxiliary_celltype_probs,
    sample_stratified_target_with_floor,
)
from frost.data_prep import prepare_pair_representations
from frost.em.upstream_usher import run_upstream_usher
from frost.io import load_lite_assay

work_dir = os.environ["FROST_WORK_DIR"]
out_dir = os.environ["FROST_OUT_DIR"]
seed = int(os.environ["FROST_SEED"])
tissue = os.environ["FROST_TISSUE"]
combo = os.environ["FROST_COMBO"]
tgt_assay = os.environ["FROST_TGT_ASSAY"]
paper_name = os.environ["FROST_PAPER_NAME"]
q_assay, rep = combo.split("/")

ctx = prepare_pair_representations(tissue, q_assay, tgt_assay, rep, out_dir=out_dir, need_niche=False)
Fs, Fx, T = ctx["Fs"], ctx["Fx"], ctx["split_q"]["T"]
lab_ref = ctx["obs_r"]["label"].to_numpy(dtype=str)
classes = np.unique(lab_ref)

_, lab_15nn = compute_auxiliary_celltype_probs(Fs, Fx, T, lab_ref, classes, k=15)
tgt_idx = sample_stratified_target_with_floor(lab_15nn[T], lab_ref, floor=200, n_tgt=20000, seed=1)

Xq, _, var_q, _ = load_lite_assay(tissue, q_assay, reorder_to_emb=True)
Xr, _, var_r, _ = load_lite_assay(tissue, tgt_assay, reorder_to_emb=True)
P_aux, _, n_common_lr = compute_lr_auxiliary_celltype_probs(Xq, var_q, Xr, var_r, lab_ref, classes)

F_map, info = run_upstream_usher(
    Fs, T, P_aux, Fx, tgt_idx, lab_ref, classes, seed=seed,
    upstream_base_dir=os.path.join(work_dir, "usher_upstream"),
)
tag = f"{{tissue}}__{{combo.replace('/', '_')}}__USHER_s{{seed}}.npy"
np.save(os.path.join(out_dir, tag), F_map.astype(np.float16))
meta = {{"pair": paper_name, "n_common_lr": int(n_common_lr), **info}}
with open(os.path.join(out_dir, f"{{tissue}}__{{combo.replace('/', '_')}}__meta.json"), "w") as f:
    json.dump(meta, f)
print(f"[USHER s{{seed}}] {{paper_name}}: {{info['em_seconds']}}s (n_common_lr={{n_common_lr}})")
"""

rows = []
for spec in BENCHMARK_25_PAIRS:
    if spec.subgroup != "{subgroup}"{_t_cond}:
        continue
    env = dict(os.environ)
    env.update({{
        "PYTHONPATH": WORK_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "FROST_WORK_DIR": WORK_DIR,
        "FROST_OUT_DIR": OUT_DIR,
        "FROST_SEED": str(SEED),
        "FROST_TISSUE": spec.tissue,
        "FROST_COMBO": spec.combo,
        "FROST_TGT_ASSAY": spec.target_assay,
        "FROST_PAPER_NAME": spec.paper_name,
    }})
    subprocess.run([sys.executable, "-c", PAIR_WORKER], env=env, check=True)
    meta_fp = os.path.join(OUT_DIR, f"{{spec.tissue}}__{{spec.combo.replace('/', '_')}}__meta.json")
    with open(meta_fp) as f:
        rows.append(json.load(f))

pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "usher_timings_s0.csv"), index=False)'''),
        ]))

    # ------------------------------------------------------------------
    # 04a/04a_cpu/04b/04c_frost_<subgroup>
    # ------------------------------------------------------------------
    for sub_code, subgroup, title, extra_cond, em_dev, f16_niche_expr, hw_desc in (
        (
            "04a_frost_kb1",
            "kb1",
            "KB1 GPU (DLPFC 3 pairs + NSCLC Lung13)",
            " or spec.tissue.startswith('cvhrt')",
            "None",
            "spec.tissue == 'dlpfc'",
            "T4 GPU (Stage-1 EM) + CPU (Stage-2 NCA gate)",
        ),
        (
            "04a_cpu_frost_heart",
            "kb1",
            "KB1 Heart CPU (4 pairs: hrtah1, hrtav14, hrtd8, hrtah6)",
            " or (not spec.tissue.startswith('cvhrt'))",
            "'cpu'",
            "False",
            "CPU (`enable_gpu: false`, matching original `137-hrt*-map` CPU runs)",
        ),
        (
            "04b1_frost_spatch_coad",
            "spatch",
            "KB2 SPATCH COAD (4 pairs)",
            " or spec.tissue != 'coad'",
            "None",
            "True",
            "T4 GPU (Stage-1 EM) + CPU (Stage-2 NCA gate)",
        ),
        (
            "04b2_frost_spatch_ov",
            "spatch",
            "KB2 SPATCH OV (4 pairs)",
            " or spec.tissue != 'ov'",
            "None",
            "True",
            "T4 GPU (Stage-1 EM) + CPU (Stage-2 NCA gate)",
        ),
        (
            "04b3_frost_spatch_hcc",
            "spatch",
            "KB2 SPATCH HCC (4 pairs)",
            " or spec.tissue != 'hcc'",
            "None",
            "True",
            "T4 GPU (Stage-1 EM) + CPU (Stage-2 NCA gate)",
        ),
        (
            "04c_frost_tma",
            "tma",
            "KB2 Wang TMA (5 pairs)",
            "",
            "None",
            "False",
            "T4 GPU (Stage-1 EM) + CPU (Stage-2 NCA gate)",
        ),
    ):
        out_tag = sub_code.replace("_frost_", "_")
        if sub_code == "04a_cpu_frost_heart":
            run_cell = f'''import os, subprocess, sys, json, pandas as pd

OUT_DIR = os.path.join(WORK_DIR, "out_frost_{out_tag}")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 0

WORKER_CODE = r"""
import gc, json, os, sys, time, numpy as np, pandas as pd, torch
sys.path.insert(0, os.environ["FROST_WORK_DIR"])
from frost.config import BENCHMARK_25_PAIRS
from frost.baselines import compute_auxiliary_celltype_probs, compute_mix_ref_indices, sample_stratified_target_with_floor
from frost.data_prep import prepare_pair_representations
from frost.em.aligner import run_frost_stage1
from frost.representations import build_augmented_structure_features
from frost.stage2 import apply_frost_105

OUT_DIR = os.environ["FROST_OUT_DIR"]
SEED = int(os.environ["FROST_SEED"])
TISSUE = os.environ["FROST_TISSUE"]
spec = [p for p in BENCHMARK_25_PAIRS if p.tissue == TISSUE][0]
q_assay, rep = spec.combo.split("/")
ctx = prepare_pair_representations(
    spec.tissue, q_assay, spec.target_assay, rep,
    out_dir=OUT_DIR, niche_f16_roundtrip=False,
)
Fs, Fx = ctx["Fs"], ctx["Fx"]
T, H = ctx["split_q"]["T"], ctx["split_q"]["H"]
lab_ref = ctx["obs_r"]["label"].to_numpy(dtype=str)
classes = np.unique(lab_ref)
F_ss, F_tt, _ = build_augmented_structure_features(Fs, Fx, ctx["niche_q"], ctx["niche_r"])
P_aux, lab_aux = compute_auxiliary_celltype_probs(Fs, Fx, T, lab_ref, classes, k=15)
tgt_idx = sample_stratified_target_with_floor(lab_aux[T], lab_ref, floor=200, n_tgt=20000, seed=1)

F0_eb0, s1_info = run_frost_stage1(Fs, T, P_aux, Fx, tgt_idx, lab_ref, classes, F_ss, F_tt, seed=SEED, device="cpu")
F0_eb0_f16 = F0_eb0.astype(np.float16)
F0_for_s2 = F0_eb0_f16.astype(np.float32)

t_s2 = time.perf_counter()
_, _, _, ref_idx = compute_mix_ref_indices(ctx["lab_q_c"], H, ctx["lab_r_c"], n_mix=6000, n_ref=20000, seed=0)
dep_q = ctx["obs_q"]["total_counts"].to_numpy(dtype=np.float64)
med_dep_r = float(np.median(ctx["obs_r"]["total_counts"].to_numpy()))
F_10, F_103, F_105, s2_meta = apply_frost_105(
    F0_for_s2, Fx, T, ref_idx, lab_ref,
    ctx["xy_q"], ctx["xy_r"], dep_q, med_dep_r,
    r_max_um=spec.r_max_um, gate_cache={{}}, fast_gate=False, device="cpu",
)
s2_sec = round(time.perf_counter() - t_s2, 3)

prefix = f"{{spec.tissue}}__{{spec.combo.replace('/', '_')}}"
np.save(os.path.join(OUT_DIR, f"{{prefix}}__eb0_s{{SEED}}.npy"), F0_eb0_f16)
np.save(os.path.join(OUT_DIR, f"{{prefix}}__FROST_1.0_s{{SEED}}.npy"), F_10.astype(np.float32))
np.save(os.path.join(OUT_DIR, f"{{prefix}}__FROST_1.0.3_s{{SEED}}.npy"), F_103.astype(np.float32))
np.save(os.path.join(OUT_DIR, f"{{prefix}}__FROST_1.0.5_s{{SEED}}.npy"), F_105.astype(np.float32))

meta = {{"pair": spec.paper_name, "torch_threads": torch.get_num_threads(), **s1_info, "stage2_seconds": s2_sec, **s2_meta}}
with open(os.path.join(OUT_DIR, f"{{prefix}}__meta_s{{SEED}}.json"), "w") as f:
    json.dump(meta, f, indent=1, default=str)
print(f"[FROST s0] {{spec.paper_name}}: Stage1={{s1_info['em_seconds']}}s (cpu, threads={{torch.get_num_threads()}}) Stage2={{s2_sec}}s gate={{s2_meta['gate_on']}} (lam={{s2_meta['lam']}})")
"""

from frost.config import BENCHMARK_25_PAIRS
cpu_model = ""
if os.path.exists("/proc/cpuinfo"):
    for _ln in open("/proc/cpuinfo"):
        if _ln.startswith("model name"):
            cpu_model = _ln.split(":", 1)[1].strip()
            break
print("CPU model:", cpu_model)

meta_rows = []
for spec in BENCHMARK_25_PAIRS:
    if spec.subgroup != "kb1" or (not spec.tissue.startswith("cvhrt")):
        continue
    env = dict(os.environ)
    env.update({{
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "PYTHONUNBUFFERED": "1",
        "FROST_WORK_DIR": WORK_DIR,
        "FROST_OUT_DIR": OUT_DIR,
        "FROST_SEED": str(SEED),
        "FROST_TISSUE": spec.tissue,
    }})
    subprocess.run([sys.executable, "-u", "-c", WORKER_CODE], env=env, check=True)
    prefix = f"{{spec.tissue}}__{{spec.combo.replace('/', '_')}}"
    meta_rows.append(json.load(open(os.path.join(OUT_DIR, f"{{prefix}}__meta_s{{SEED}}.json"))))

pd.DataFrame(meta_rows).to_csv(os.path.join(OUT_DIR, "frost_run_meta_s0.csv"), index=False)'''
        else:
            run_cell = f'''import gc, json, time, numpy as np, pandas as pd, torch
from frost.config import BENCHMARK_25_PAIRS
from frost.baselines import compute_auxiliary_celltype_probs, compute_mix_ref_indices, sample_stratified_target_with_floor
from frost.data_prep import prepare_pair_representations
from frost.em.aligner import run_frost_stage1
from frost.representations import build_augmented_structure_features
from frost.stage2 import apply_frost_105

OUT_DIR = os.path.join(WORK_DIR, "out_frost_{out_tag}")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 0
gate_cache = {{}}
meta_rows = []

for spec in BENCHMARK_25_PAIRS:
    if spec.subgroup != "{subgroup}"{extra_cond}:
        continue
    q_assay, rep = spec.combo.split("/")
    ctx = prepare_pair_representations(
        spec.tissue, q_assay, spec.target_assay, rep,
        out_dir=OUT_DIR, niche_f16_roundtrip=bool({f16_niche_expr}),
    )
    Fs, Fx = ctx["Fs"], ctx["Fx"]
    T, H = ctx["split_q"]["T"], ctx["split_q"]["H"]
    lab_ref = ctx["obs_r"]["label"].to_numpy(dtype=str)
    classes = np.unique(lab_ref)
    F_ss, F_tt, _ = build_augmented_structure_features(Fs, Fx, ctx["niche_q"], ctx["niche_r"])

    P_aux, lab_aux = compute_auxiliary_celltype_probs(Fs, Fx, T, lab_ref, classes, k=15)
    tgt_idx = sample_stratified_target_with_floor(lab_aux[T], lab_ref, floor=200, n_tgt=20000, seed=1)

    F0_eb0, s1_info = run_frost_stage1(Fs, T, P_aux, Fx, tgt_idx, lab_ref, classes, F_ss, F_tt, seed=SEED, device={em_dev})
    # Match run22.get_map -> run45.py: eb0 is persisted as float16 and reloaded as float32 before Stage 2.
    F0_eb0_f16 = F0_eb0.astype(np.float16)
    F0_for_s2 = F0_eb0_f16.astype(np.float32)

    t_s2 = time.perf_counter()
    _, _, _, ref_idx = compute_mix_ref_indices(ctx["lab_q_c"], H, ctx["lab_r_c"], n_mix=6000, n_ref=20000, seed=0)
    dep_q = ctx["obs_q"]["total_counts"].to_numpy(dtype=np.float64)
    med_dep_r = float(np.median(ctx["obs_r"]["total_counts"].to_numpy()))

    F_10, F_103, F_105, s2_meta = apply_frost_105(
        F0_for_s2, Fx, T, ref_idx, lab_ref,
        ctx["xy_q"], ctx["xy_r"], dep_q, med_dep_r,
        r_max_um=spec.r_max_um, gate_cache=gate_cache, fast_gate=False, device="cpu",
    )
    s2_sec = round(time.perf_counter() - t_s2, 3)

    prefix = f"{{spec.tissue}}__{{spec.combo.replace('/', '_')}}"
    np.save(os.path.join(OUT_DIR, f"{{prefix}}__eb0_s{{SEED}}.npy"), F0_eb0_f16)
    np.save(os.path.join(OUT_DIR, f"{{prefix}}__FROST_1.0_s{{SEED}}.npy"), F_10.astype(np.float32))
    np.save(os.path.join(OUT_DIR, f"{{prefix}}__FROST_1.0.3_s{{SEED}}.npy"), F_103.astype(np.float32))
    np.save(os.path.join(OUT_DIR, f"{{prefix}}__FROST_1.0.5_s{{SEED}}.npy"), F_105.astype(np.float32))

    meta_rows.append({{"pair": spec.paper_name, **s1_info, "stage2_seconds": s2_sec, **s2_meta}})
    print(f"[FROST s0] {{spec.paper_name}}: Stage1={{s1_info['em_seconds']}}s ({{s1_info['device']}}) Stage2={{s2_sec}}s gate={{s2_meta['gate_on']}} (lam={{s2_meta['lam']}})")
    del ctx, F_ss, F_tt, F0_eb0, F_10, F_103, F_105
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

pd.DataFrame(meta_rows).to_csv(os.path.join(OUT_DIR, "frost_run_meta_s0.csv"), index=False)'''
        paths.append(_save_nb(sub_code, [
            _md(f"# {sub_code} — FROST Pipeline (`FROST-EM 1.0`, `FROST-EM+S 1.0.3`, `FROST 1.0.5`) at seed=0 — {title}\n\nRuns FROST Stage-1 EM (`eb0`, linear M-step with `lambda_id=0.3`, niche-augmented structural cache) followed by Stage-2 (`CORAL`, `bilateral@0.3|c0.5`, NCA group-lasso gate + microenvironment-aware transfer + moment-locked calibration) on {hw_desc}."),
            _code(boot_std),
            _code(run_cell),
        ]))

    # ------------------------------------------------------------------
    # 05a_metrics_tables
    # ------------------------------------------------------------------
    _code_05a = '''import os, numpy as np, pandas as pd
from frost.baselines import compute_mix_ref_indices
from frost.config import ARMS_CANONICAL, BENCHMARK_25_PAIRS, DEFAULT_VERIFY_TOL
from frost.data_prep import prepare_pair_representations
from frost.io import find_path, load_recoverable_classes
from frost.metrics import evaluate_alignment
from frost.verify import compare_25pairs_seed0

OUT_DIR = os.path.join(WORK_DIR, "out_metrics")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 0
# One fresh process per pair (PAIR_IDX=0..N-1), then PAIR_IDX=AGG merges the per-pair CSVs. Kaggle host RAM (XLA/JAX executables
# compiled per pair shape) otherwise accumulates across pairs and the kernel aborted at pair 18/25 ("LLVM ERROR: Unable to allocate section memory").
PAIR_IDX = os.environ.get("PAIR_IDX", "ALL")
rows = []
_specs = list(enumerate(BENCHMARK_25_PAIRS))
if PAIR_IDX == "AGG":
    rows = pd.concat([pd.read_csv(os.path.join(OUT_DIR, f"metrics_pair_{_i:02d}.csv")) for _i, _ in _specs], ignore_index=True).to_dict("records")
    _specs = []
elif PAIR_IDX != "ALL":
    _specs = [_specs[int(PAIR_IDX)]]

for _pi, spec in _specs:
    q_assay, rep = spec.combo.split("/")
    ctx = prepare_pair_representations(spec.tissue, q_assay, spec.target_assay, rep, out_dir=OUT_DIR, need_niche=False)
    Fx = ctx["Fx"]
    H = ctx["split_q"]["H"]
    coarse_groups, _, _, ref_idx = compute_mix_ref_indices(ctx["lab_q_c"], H, ctx["lab_r_c"], n_mix=6000, n_ref=20000, seed=0)

    lab_qry_raw = ctx["obs_q"]["label"].to_numpy(dtype=str)
    lab_ref_raw = ctx["obs_r"]["label"].to_numpy(dtype=str)
    rec = load_recoverable_classes(spec.tissue, f"{spec.tissue}:{spec.combo}", target_assay=spec.target_assay, generate_if_missing=True)
    s_shared = rec if rec is not None else sorted(set(lab_qry_raw[H]) & set(lab_ref_raw))
    use_coarse = len(s_shared) < 3   # original rule (run11:121); PairSpec.label_track is informational only
    if use_coarse:
        lab_src_ev, lab_tgt_ev = ctx["lab_q_c"], ctx["lab_r_c"]
        groups_ev = coarse_groups
    else:
        lab_src_ev, lab_tgt_ev = lab_qry_raw, lab_ref_raw
        groups_ev = s_shared

    prefix = f"{spec.tissue}__{spec.combo.replace('/', '_')}"
    for arm in ARMS_CANONICAL:
        sfx = "" if arm in ("raw", "center", "CORAL", "MNN-ref") else f"_s{SEED}"
        fname = f"{prefix}__{arm}{sfx}.npy"
        fpath = find_path([fname])
        if fpath is None:
            print(f"  [WARN] Missing map: {fname}")
            continue
        F_al = np.load(fpath).astype(np.float32)
        met = evaluate_alignment(
            F_al, Fx, H, ref_idx, lab_src_ev, lab_tgt_ev, lab_qry_raw, lab_ref_raw,
            ctx["xy_q"], groups_ev=groups_ev, r_max_um=spec.r_max_um, seed=SEED,
        )
        rows.append({"group": spec.group, "pair": spec.paper_name, "combo": spec.combo, "arm": arm, **met})
        print(f"  [{spec.paper_name:24s} | {arm:11s}] total_v2={met['total_v2']:.4f} xfer={met['xfer_main']:.4f} st_ari={met['st_ari']:.4f} pas_dev={met['pas_abs_dev']:.4f}")
    if PAIR_IDX not in ("ALL", "AGG"):
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, f"metrics_pair_{_pi:02d}.csv"), index=False)
        sys.exit(0)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT_DIR, "metrics_25pairs_seed0.csv"), index=False)

if not df.empty:
    ladder = df.groupby("arm")[["total_v2", "xfer_main", "batch_v2", "bio_v2", "st_ari", "pas_abs_dev", "pas10_abs_dev"]].mean()
    ladder.to_csv(os.path.join(OUT_DIR, "table_ladder_seed0.csv"))
    print("\\n=== Mean Metrics Ladder (Seed 0) ===")
    print(ladder.reindex([a for a in ARMS_CANONICAL if a in ladder.index]).round(4).to_string())

    ref_csv = os.path.join(WORK_DIR, "reference_data", "per_seed_25pairs_v2.csv")
    if os.path.exists(ref_csv):
        cmp_df = compare_25pairs_seed0(df, ref_csv, tol=DEFAULT_VERIFY_TOL)
        cmp_df["exceeds_5e4"] = cmp_df["status"] != "PASS"
        def _note(row):
            if row["status"] == "PASS":
                return ""
            if row["arm"] == "USHER":
                return "upstream USHER 25-iter 512-MLP sensitivity / Kaggle host"
            if row["pair"] == "Heart hrtah1 (PCA)" and str(row["arm"]).startswith("FROST"):
                return "Kaggle CPU ISA/BLAS drift (verified 0.000000 vs original run52.py today)"
            return "investigate"
        cmp_df["note"] = cmp_df.apply(_note, axis=1)
        cmp_df.to_csv(os.path.join(OUT_DIR, "metrics_25pairs_seed0_vs_paper.csv"), index=False)
        n_pass = int((cmp_df["status"] == "PASS").sum())
        n_fail = int((cmp_df["status"] != "PASS").sum())
        print(f"\\n=== 25x8 Paper Comparison (tol={DEFAULT_VERIFY_TOL}): PASS={n_pass} / {len(cmp_df)}, EXCEEDS_5e4={n_fail} ===")
        if n_fail:
            print(cmp_df[cmp_df["exceeds_5e4"]].sort_values("abs_diff", ascending=False).head(40).to_string(index=False))'''
    _md_05a = ("Evaluates the 25 benchmark pairs x 8 arms (`raw`, `center`, `CORAL`, `MNN-ref`, `USHER`, `FROST_1.0`, `FROST_1.0.3`, `FROST_1.0.5`) at `seed=0`. "
               "The evaluation is split in three CPU notebooks `05a1` (pairs 0-7), `05a2` (pairs 8-15), `05a3` (pairs 16-24) that write one `out_metrics/metrics_pair_XX.csv` per pair "
               "(one fresh process per pair, same code and environment as the single notebook), and the notebook `05a4_metrics_agg` merges the 25 per-pair CSVs into "
               "`metrics_25pairs_seed0.csv` and `metrics_25pairs_seed0_vs_paper.csv` (flags any `|diff| > 5e-4` against `per_seed_25pairs_v2.csv`).")
    for _slug, _lo, _hi in (("05a1_metrics_pairs_00_07", 0, 8), ("05a2_metrics_pairs_08_15", 8, 16), ("05a3_metrics_pairs_16_24", 16, 25)):
        paths.append(_save_nb(_slug, [
            _md(f"# {_slug[:4]} - Benchmark Metric Evaluation, pairs {_lo}-{_hi - 1}\n\n" + _md_05a),
            _code(boot_scib_ref),
            *_iso_pairwise("05a", ENV_RUN45, _code_05a, pairs=range(_lo, _hi), agg=False),
        ]))
    _agg_cells = _iso_pairwise("05a", ENV_RUN45, _code_05a, pairs=[], agg=True)
    _agg_cells[1] = _code(
        "import glob, os, shutil\n"
        f"_env = {ENV_RUN45!r}\n"
        "_root = os.environ.get('FROST_INPUT_ROOT', '/kaggle/input')\n"
        "_out = os.path.join(WORK_DIR, 'out_metrics'); os.makedirs(_out, exist_ok=True)\n"
        "for _i in range(25):\n"
        "    _f = f'metrics_pair_{_i:02d}.csv'\n"
        "    _c = sorted(set(glob.glob(os.path.join(_root, '**', 'out_metrics', _f), recursive=True)))\n"
        "    assert len(_c) == 1, (_f, _c)   # exactly one copy among the attached 05a1-05a3 outputs\n"
        "    shutil.copy(_c[0], os.path.join(_out, _f))\n"
        "run_isolated('_iso_05a.py', {**_env, 'PAIR_IDX': 'AGG'})"
    )
    paths.append(_save_nb("05a4_metrics_agg", [
        _md("# 05a4 - Merge of the per-pair metric tables of 05a1-05a3\n\nAttach the outputs of 05a1, 05a2 and 05a3. Copies the 25 `metrics_pair_XX.csv` (exactly one copy of each is required), then merges them in pair order exactly as the single notebook did.\n\n" + _md_05a),
        _code(boot_scib_ref),
        *_agg_cells,
    ]))

    # ------------------------------------------------------------------
    # 05b_gate_benchmark
    # ------------------------------------------------------------------
    paths.append(_save_nb("05b_gate_benchmark", [
        _md("# 05b — NCA Group-Lasso Gate & Shuffled-Descriptor Specificity Benchmark (78 Cohorts; SEA-AD Excluded)\n\nRuns the microenvironment gate fitting on both true spatial neighbor compositions and randomly permuted reference niche descriptors across all 78 active cohorts/representations (Table 2 / Table S8, excluding dropped SEA-AD). Requires the `nsclc_ref` scGPT embedding produced on GPU by kernel `01c2` (it is not recomputed here)."),
        _code(boot_std),
        _code('''import os
from frost.io import find_path

# The NSCLC reference scGPT embedding must come from the release GPU kernel 01c2 (scGPT runs fp16 autocast on GPU; a CPU embedding would differ).
_emb = find_path(["nsclc/emb_scgpt/nsclc_ref_final.npy", "emb_scgpt/nsclc_nsclc_ref_final.npy"])
assert _emb is not None, "Missing nsclc_ref scGPT embedding: add the output of frost-release-01c2-embed-nsclc-ref as kernel source"
print("[NSCLC scGPT] using precomputed embedding:", _emb)'''),
        # Gate benchmark itself: fresh CPU subprocess with the original kernels' thread env (143*/133*/137-*-d5: OMP/MKL/OPENBLAS=4, no NN_JOBS)
        *_iso("05b", ENV_RUN45, '''import os, pandas as pd
from frost.config import GATE_78_SPECS
from frost.data_prep import prepare_reference_features
from frost.stage2 import fit_nca_microenv_gate

OUT_DIR = os.path.join(WORK_DIR, "out_gate78")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(OUT_DIR, "gate_benchmark_results.csv")
# RESUME: rows are flushed to the CSV after every spec; a re-run skips specs already present (key = dataset + combo)
rows = pd.read_csv(CSV_PATH).to_dict("records") if os.path.exists(CSV_PATH) else []
done = {(r["dataset"], r["combo"]) for r in rows}
print(f"[resume] {len(done)} specs already in {CSV_PATH}")

for ds_name, tissue, combo, tgt_assay, r_max_um in GATE_78_SPECS:
    if (ds_name, combo) in done:
        continue
    q_assay, rep = combo.split("/")
    try:
        ctx = prepare_reference_features(tissue, q_assay, tgt_assay, rep)
    except FileNotFoundError as exc:
        print(f"[SKIP] {ds_name} ({combo}): {exc}")
        continue

    Fx = ctx["Fx"]
    xy_ref = ctx["xy_r"]
    lab_ref = ctx["obs_r"]["label"].to_numpy(dtype=str)

    g_real = fit_nca_microenv_gate(Fx, xy_ref, lab_ref, r_max_um=r_max_um, fast=False, shuffle_descriptor=False, device="cpu")
    g_shuf = fit_nca_microenv_gate(Fx, xy_ref, lab_ref, r_max_um=r_max_um, fast=False, shuffle_descriptor=True, device="cpu")
    rows.append({
        "dataset": ds_name,
        "combo": combo,
        "rep": rep,
        "real_on": g_real["gate_on"],
        "shuf_on": g_shuf["gate_on"],
        "lam_real": g_real["lam"],
        "w_real": g_real["w_microenv"],
        "k_real": g_real["k_nonzero"],
        "lam_shuf": g_shuf["lam"],
        "w_shuf": g_shuf["w_microenv"],
        "k_shuf": g_shuf["k_nonzero"],
    })
    print(f"[Gate] {ds_name:22s} ({combo:20s}) | real_on={g_real['gate_on']} (lam={g_real['lam']}, w={g_real['w_microenv']}) | shuf_on={g_shuf['gate_on']}")
    pd.DataFrame(rows).to_csv(CSV_PATH, index=False)

pd.DataFrame(rows).to_csv(CSV_PATH, index=False)'''),
    ]))

    # ------------------------------------------------------------------
    # 06_downstream_malignant
    # ------------------------------------------------------------------
    paths.append(_save_nb("06_downstream_malignant", [
        _md("# 06 — Downstream Malignant Classification (NSCLC Lung13, SPATCH COAD/OV/HCC, TMA CRC)\n\nEvaluates zero-shot reference-trained linear and 15-NN classifiers on aligned seed-0 embeddings without retraining on query labels. COAD marker score calibration uses `tau_ref = -0.35` selected by argmax balanced accuracy on the Xenium 5K reference."),
        _code(boot_std),
        *_iso("06", ENV_MALIG, '''import json, os, numpy as np, pandas as pd
from frost.baselines import compute_mix_ref_indices
from frost.data_prep import prepare_pair_representations
from frost.downstream_malignant import (
    COAD_SPATIAL_CLUSTERS,
    calibrate_coad_reference_threshold,
    compute_coad_marker_score,
    evaluate_binary_and_spatial_grid,
    evaluate_tma_crc,
    load_spatial_cluster_labels,
    make_reference_classifiers,
    predict_reference_classifiers,
    spatial_block_bootstrap,
    summarize_tier2a_table,
    verify_ref_st_ari,
)
from frost.io import COAD_COARSE_MAP, find_path, to_coarse_labels
from frost.stage2 import apply_frost_105

OUT_DIR = os.path.join(WORK_DIR, "out_malig")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 0
ARMS = (
    ("raw", "raw"),
    ("center", "center"),
    ("CORAL", "CORAL"),
    ("MNN-ref", "MNN-ref"),
    ("USHER", "USHER"),
    ("FROST_1.0", "FROST_EM"),
    ("FROST_1.0.5", "FROST_105"),
)

GATE_CACHE = {}  # shared across combos like the original (key = Fx fingerprint)

def _load_arm_maps(tissue, combo, ctx, ref_idx):
    """raw/center/CORAL/MNN-ref/USHER from files; FROST_1.0 / FROST_1.0.5 recomputed from the eb0 map
    exactly like the original run_downstream_malignant.py (D5_FAST=1 gate, CPU, shared gate cache)."""
    prefix = f"{tissue}__{combo.replace('/', '_')}"
    maps = {}
    for file_arm, table_arm in ARMS:
        sfx = "" if file_arm in ("raw", "center", "CORAL", "MNN-ref") else f"_s{SEED}"
        fp = find_path([f"{prefix}__{file_arm}{sfx}.npy"])
        if fp is not None:
            maps[table_arm] = np.load(fp).astype(np.float32)
    fp_eb0 = find_path([f"{prefix}__eb0_s{SEED}.npy"])
    if fp_eb0 is not None:
        F0 = np.load(fp_eb0).astype(np.float32)
        dep_q = ctx["obs_q"]["total_counts"].to_numpy(dtype=np.float64)
        med_dep_r = float(np.median(ctx["obs_r"]["total_counts"].to_numpy()))
        r_max = 100.0
        Zc, _, F105, _ = apply_frost_105(
            F0, ctx["Fx"], ctx["split_q"]["T"], ref_idx, ctx["obs_r"]["label"].to_numpy(dtype=str),
            ctx["xy_q"], ctx["xy_r"], dep_q, med_dep_r,
            r_max_um=r_max, gate_cache=GATE_CACHE, fast_gate=True, device="cpu",
        )
        maps["FROST_EM"] = np.asarray(Zc, np.float32)
        maps["FROST_105"] = np.asarray(F105, np.float32)
    return maps

all_rows = []
malig_specs = [
    ("nsclc", "lung13/pca", "nsclc_ref", "tier1_nsclc", "tumor"),
    ("coad", "cosmx6k/pca", "xenium5k", "tier2a_proxy", "Epithelial"),
    ("coad", "visiumhd_ff/scgpt", "xenium5k", "tier2a_proxy", "Epithelial"),
    ("coad", "visiumhd_ffpe/pca", "xenium5k", "tier2a_proxy", "Epithelial"),
    ("coad", "stereoseq/scgpt", "xenium5k", "tier2a_proxy", "Epithelial"),
    ("ov", "cosmx6k/pca", "xenium5k", "tier2a_proxy", "Epithelial"),
    ("ov", "visiumhd_ff/scgpt", "xenium5k", "tier2a_proxy", "Epithelial"),
    ("ov", "visiumhd_ffpe/scgpt", "xenium5k", "tier2a_proxy", "Epithelial"),
    ("ov", "stereoseq/scgpt", "xenium5k", "tier2a_proxy", "Epithelial"),
    ("hcc", "cosmx6k/pca", "xenium5k", "tier2a_proxy", "Hepatocyte"),
    ("hcc", "visiumhd_ff/pca", "xenium5k", "tier2a_proxy", "Hepatocyte"),
    ("hcc", "visiumhd_ffpe/scgpt", "xenium5k", "tier2a_proxy", "Hepatocyte"),
    ("hcc", "stereoseq/scgpt", "xenium5k", "tier2a_proxy", "Hepatocyte"),
]

from frost.metrics import pick_holdout_subset

coad_ref_2b = {}
try:
    coad_ref_ctx = prepare_pair_representations("coad", "cosmx6k", "xenium5k", "pca", out_dir=OUT_DIR, need_niche=False)
    ref_ids_2b = coad_ref_ctx["obs_r"].index.astype(str).to_numpy()
    sc_ref_2b = load_spatial_cluster_labels("coad", "xenium5k", ref_ids_2b)
    score_ref_2b, _, _ = compute_coad_marker_score("coad", "xenium5k", ref_ids_2b)
    lab_ref_2b = coad_ref_ctx["obs_r"]["label"].to_numpy(dtype=str)
    is_epi_ref = lab_ref_2b == "Epithelial"
    tum_r, norm_r = COAD_SPATIAL_CLUSTERS["xenium5k"]
    tau_ref, cal_stats = calibrate_coad_reference_threshold(score_ref_2b, sc_ref_2b, lab_ref_2b, "xenium5k")
    coad_ref_2b = {
        "keep_sc_ref": (~is_epi_ref) | np.isin(sc_ref_2b, list(tum_r | norm_r)),
        "y_sc_ref": (is_epi_ref & np.isin(sc_ref_2b, list(tum_r))).astype(np.int64),
        "y_mk_ref": (is_epi_ref & (score_ref_2b >= tau_ref)).astype(np.int64),
        "tau_ref": tau_ref,
    }
    print(f"[COAD Tier 2b Ref] calibrated tau_ref={tau_ref:.2f} | {cal_stats}")
except FileNotFoundError as exc:
    print(f"[WARN] COAD Tier 2b reference calibration skipped: {exc}")

st_ari_gate_rows = []
boot_results = {}
for tissue, combo, tgt, task_mode, pos_lbl in malig_specs:
    q_assay, rep = combo.split("/")
    try:
        ctx = prepare_pair_representations(tissue, q_assay, tgt, rep, out_dir=OUT_DIR, need_niche=False)
        _H0 = ctx["split_q"]["H"]
        _, _, _, _ref0 = compute_mix_ref_indices(ctx["lab_q_c"], _H0, ctx["lab_r_c"], n_mix=6000, n_ref=20000, seed=0)
        arm_maps = _load_arm_maps(tissue, combo, ctx, _ref0)
    except FileNotFoundError as exc:
        print(f"[SKIP] {tissue}/{combo}: {exc}")
        continue

    Fx = ctx["Fx"]
    lab_ref = ctx["obs_r"]["label"].to_numpy(dtype=str)
    lab_q = ctx["obs_q"]["label"].to_numpy(dtype=str)
    lab_ref_c = ctx["lab_r_c"]
    lab_q_c = ctx["lab_q_c"]
    xy_q = ctx["xy_q"]
    H = ctx["split_q"]["H"]
    Q = pick_holdout_subset(H, n_max=10000, seed=0)
    _, _, _, ref_idx = compute_mix_ref_indices(lab_q_c, H, lab_ref_c, n_mix=6000, n_ref=20000, seed=0)

    # Reproducibility gate: verify st_ari against paper REF_ST_ARI (tol=5e-4)
    st_ari_gate_rows.extend(
        verify_ref_st_ari(tissue, combo, arm_maps, Fx, ref_idx, lab_ref, lab_q, Q, seed=SEED, tol=5e-4, strict=True)
    )
    print(f"[{tissue}/{combo}] REF_ST_ARI gate PASSED")

    if tissue == "nsclc":
        eval_tasks = [
            ("tier1_nsclc", "tumor", np.arange(len(Fx)), (lab_ref == "tumor").astype(np.int64), lab_ref,
             np.arange(len(lab_q)), (lab_q == "tumor").astype(np.int64), lab_q, True)
        ]
    else:
        lab_ref_m2a = np.where(lab_ref == pos_lbl, "Parenchymal", lab_ref_c)
        lab_q_m2a = np.where(lab_q == pos_lbl, "Parenchymal", lab_q_c)
        eval_tasks = [
            ("tier2a_proxy", "Parenchymal", np.arange(len(Fx)), (lab_ref == pos_lbl).astype(np.int64), lab_ref_m2a,
             np.arange(len(lab_q)), (lab_q == pos_lbl).astype(np.int64), lab_q_m2a, False)
        ]
    if tissue == "coad" and q_assay in COAD_SPATIAL_CLUSTERS and coad_ref_2b:
        try:
            q_ids = ctx["obs_q"].index.astype(str).to_numpy()
            sc_q = load_spatial_cluster_labels("coad", q_assay, q_ids)
            score_q, _, _ = compute_coad_marker_score("coad", q_assay, q_ids)
            is_epi_q = lab_q == "Epithelial"
            tum_q, norm_q = COAD_SPATIAL_CLUSTERS[q_assay]
            keep_sc_q = np.flatnonzero((~is_epi_q) | np.isin(sc_q, list(tum_q | norm_q)))
            y_sc_q = (is_epi_q & np.isin(sc_q, list(tum_q))).astype(np.int64)
            y_mk_q = (is_epi_q & (score_q >= coad_ref_2b["tau_ref"])).astype(np.int64)
            kr = coad_ref_2b["keep_sc_ref"]
            lab_ref_m2b_sc = np.where(coad_ref_2b["y_sc_ref"][kr] == 1, "Malignant", np.where(lab_ref[kr] == "Epithelial", "Normal_Epi", lab_ref_c[kr]))
            lab_q_m2b_sc = np.where(y_sc_q == 1, "Malignant", np.where(lab_q == "Epithelial", "Normal_Epi", lab_q_c))
            lab_ref_m2b_mk = np.where(coad_ref_2b["y_mk_ref"] == 1, "Malignant", np.where(lab_ref == "Epithelial", "Normal_Epi", lab_ref_c))
            lab_q_m2b_mk = np.where(y_mk_q == 1, "Malignant", np.where(lab_q == "Epithelial", "Normal_Epi", lab_q_c))
            eval_tasks.append(("tier2b_sc", "Malignant", kr, coad_ref_2b["y_sc_ref"], lab_ref_m2b_sc, keep_sc_q, y_sc_q, lab_q_m2b_sc, True))
            eval_tasks.append(("tier2b_mk", "Malignant", np.arange(len(Fx)), coad_ref_2b["y_mk_ref"], lab_ref_m2b_mk, np.arange(len(lab_q)), y_mk_q, lab_q_m2b_mk, True))
        except FileNotFoundError as exc:
            print(f"[SKIP] COAD Tier 2b for {combo}: {exc}")

    for tname, pos_name, ref_keep, y_ref_full, y_ref_m, q_keep, y_q_full, y_q_m_full, do_boot in eval_tasks:
        clf = make_reference_classifiers(Fx[ref_keep], y_ref_full[ref_keep], y_ref_m)
        keep_mask = np.zeros(len(y_q_full), dtype=bool)
        keep_mask[q_keep] = True
        eval_H_idx = Q[keep_mask[Q]]
        eval_all_idx = np.flatnonzero(keep_mask)
        y_H = y_q_full[eval_H_idx]
        y_H_m = y_q_m_full[eval_H_idx]
        xy_eval_H = xy_q[eval_H_idx]
        tile_eval_H = (
            np.floor((xy_eval_H[:, 0] - xy_q[:, 0].min()) / 500.0).astype(np.int64) * 1000003
            + np.floor((xy_eval_H[:, 1] - xy_q[:, 1].min()) / 500.0).astype(np.int64)
        )
        boot_lr, boot_knn = {}, {}
        for arm, Fm in arm_maps.items():
            preds = predict_reference_classifiers(clf, Fm[eval_H_idx], y_H_m, pos_name=pos_name, need_knn=True)
            boot_lr[arm] = [preds["lr"]]
            boot_knn[arm] = [preds["knn"]]
            for clf_name in ("lr", "knn"):
                prob, pred = preds[clf_name]
                ev = evaluate_binary_and_spatial_grid(y_H, prob, pred, xy_eval_H)
                if clf_name == "lr":
                    pr_all = predict_reference_classifiers(clf, Fm[eval_all_idx], need_knn=False)["lr"]
                    ev_all = evaluate_binary_and_spatial_grid(y_q_full[eval_all_idx], pr_all[0], pr_all[1], xy_q[eval_all_idx])
                    ev["grid_dice_100_all"] = ev_all["grid_dice_100"]
                    ev["grid_iou_100_all"] = ev_all["grid_iou_100"]
                all_rows.append({"tissue": tissue, "combo": combo, "task": tname, "classifier": clf_name.upper(), "arm": arm, "seed": SEED, **ev})
        if do_boot:
            boot_results[f"{tissue}/{combo}/{tname}"] = {
                "lr": spatial_block_bootstrap(tile_eval_H, y_H, xy_eval_H, boot_lr, n_boot=2000, seed=0),
                "knn": spatial_block_bootstrap(tile_eval_H, y_H, xy_eval_H, boot_knn, n_boot=2000, seed=0),
            }

df_malig = pd.DataFrame(all_rows)
df_malig.to_csv(os.path.join(OUT_DIR, "malignant_cell_tables_s0.csv"), index=False)
if not df_malig.empty:
    summarize_tier2a_table(df_malig).to_csv(os.path.join(OUT_DIR, "supp_tier2a_summary_s0.csv"), index=False)
if boot_results:
    with open(os.path.join(OUT_DIR, "spatial_block_bootstrap_s0.json"), "w") as f:
        json.dump(boot_results, f, indent=1)

# Wang tTMA1 CRC evaluation
try:
    tma_ctx = prepare_pair_representations("cvt1crc", "merscope", "xenium", "pca", out_dir=OUT_DIR, need_niche=False)
    H_tma = tma_ctx["split_q"]["H"]
    Q_tma = pick_holdout_subset(H_tma, n_max=10000, seed=0)
    _, _, _, ref_tma = compute_mix_ref_indices(tma_ctx["lab_q_c"], H_tma, tma_ctx["lab_r_c"], n_mix=6000, n_ref=20000, seed=0)
    tma_maps = _load_arm_maps("cvt1crc", "merscope/pca", tma_ctx, ref_tma)
    if tma_maps:
        st_ari_gate_rows.extend(
            verify_ref_st_ari("cvt1crc", "merscope/pca", tma_maps, tma_ctx["Fx"], ref_tma,
                              tma_ctx["obs_r"]["label"].to_numpy(dtype=str), tma_ctx["obs_q"]["label"].to_numpy(dtype=str),
                              Q_tma, seed=SEED, tol=5e-4, strict=True)
        )
        df_tma, tma_boot = evaluate_tma_crc(
            tma_ctx["Fx"],
            tma_ctx["obs_r"]["label"].to_numpy(dtype=str),
            tma_ctx["obs_r"].index,
            tma_maps,
            tma_ctx["obs_q"]["label"].to_numpy(dtype=str),
            tma_ctx["obs_q"].index,
            Q_tma,
            n_boot=2000,
            return_bootstrap=True,
        )
        df_tma.to_csv(os.path.join(OUT_DIR, "tma_metrics_s0.csv"), index=False)
        with open(os.path.join(OUT_DIR, "tma_bootstrap_s0.json"), "w") as f:
            json.dump(tma_boot, f, indent=1)
        print("\\n=== TMA CRC Metrics (Seed 0) ===")
        print(df_tma.to_string(index=False))
except FileNotFoundError as exc:
    print(f"[SKIP] TMA CRC: {exc}")

if st_ari_gate_rows:
    pd.DataFrame(st_ari_gate_rows).to_csv(os.path.join(OUT_DIR, "ref_st_ari_gate_s0.csv"), index=False)'''),
    ]))

    # ------------------------------------------------------------------
    # 07a_downstream_imputation_cv (+ 5 parallel Kaggle T4 shards 07a1..07a5)
    # ------------------------------------------------------------------
    _IMP_15_ALL = {
        ("coad", "cosmx6k/pca"): "coad:cosmx6k/pca",
        ("coad", "stereoseq/scgpt"): "coad:stereoseq/scgpt",
        ("coad", "visiumhd_ff/scgpt"): "coad:visiumhd_ff/scgpt",
        ("coad", "visiumhd_ffpe/pca"): "coad:visiumhd_ffpe/pca",
        ("dlpfc", "dlpfc151509/scgpt"): "dlpfc151509/scgpt",
        ("dlpfc", "dlpfc151672/scgpt"): "dlpfc151672/scgpt",
        ("hcc", "cosmx6k/pca"): "hcc:cosmx6k/pca",
        ("cvhrtah1", "q/pca"): "hrtah1:q/pca",
        ("cvhrtav14", "q/pca"): "hrtav14:q/pca",
        ("cvhrtd8", "q/pca"): "hrtd8:q/pca",
        ("nsclc", "lung13/pca"): "lung13/pca",
        ("ov", "stereoseq/scgpt"): "ov:stereoseq/scgpt",
        ("ov", "visiumhd_ffpe/scgpt"): "ov:visiumhd_ffpe/scgpt",
        ("cvtmaovarian", "cosmx/pca"): "tmaovarian:cosmx/pca",
        ("cvtmaprostate", "cosmx/pca"): "tmaprostate:cosmx/pca",
    }
    _IMP_SHARDS = [
        ("07a_downstream_imputation_cv", "", "All 15 Pairs", list(_IMP_15_ALL.keys())),
        ("07a1_imp_cv_dlpfc_tma", "_s1", "Shard 1/5: DLPFC (2) + TMA (2)", [
            ("dlpfc", "dlpfc151509/scgpt"), ("dlpfc", "dlpfc151672/scgpt"),
            ("cvtmaovarian", "cosmx/pca"), ("cvtmaprostate", "cosmx/pca"),
        ]),
        ("07a2_imp_cv_heart_nsclc", "_s2", "Shard 2/5: Heart (3) + NSCLC (1)", [
            ("cvhrtah1", "q/pca"), ("cvhrtav14", "q/pca"), ("cvhrtd8", "q/pca"), ("nsclc", "lung13/pca"),
        ]),
        ("07a3_imp_cv_coad_pca", "_s3", "Shard 3/5: COAD PCA (2)", [
            ("coad", "cosmx6k/pca"), ("coad", "visiumhd_ffpe/pca"),
        ]),
        ("07a4_imp_cv_coad_scgpt", "_s4", "Shard 4/5: COAD scGPT (2)", [
            ("coad", "stereoseq/scgpt"), ("coad", "visiumhd_ff/scgpt"),
        ]),
        ("07a5_imp_cv_ov_hcc", "_s5", "Shard 5/5: OV (2) + HCC (1)", [
            ("ov", "stereoseq/scgpt"), ("ov", "visiumhd_ffpe/scgpt"), ("hcc", "cosmx6k/pca"),
        ]),
    ]
    for nb_name, shard_sfx, shard_title, shard_keys in _IMP_SHARDS:
        shard_map = {k: _IMP_15_ALL[k] for k in shard_keys}
        # shard kernels: seed 0 = USHER + FROST, seeds 1,2 = FROST only (USHER_SEEDS=0); the all-15 notebook keeps seed 0 only
        _dflt_seeds, _dflt_usher = ("0,1,2", "0") if shard_sfx else ("0", "0")
        shard_repr = "{\n" + "\n".join(f"    {k!r}: {v!r}," for k, v in shard_map.items()) + "\n}"
        paths.append(_save_nb(nb_name, [
            _md(f"# {nb_name} — Zero-Leakage 5-Fold Gene Imputation ({shard_title}) & Spatial QC\n\nMasks 20% of shared genes per fold prior to PCA / scGPT-spatial representation construction and imputes query expression from held-out reference panels at cell, 100 µm, and 200 µm bin resolutions. Seeds/methods come from env `SEEDS` / `METHODS` / `USHER_SEEDS` (defaults in the first code cell: shard kernels run seeds 0,1,2 with USHER on seed 0 only; the USHER map is float16-rounded as in the original pipeline). Fold logic is identical to `07a_downstream_imputation_cv`."),
            _code(boot_scgpt),
            *_iso(nb_name, ENV_IMP, f'''import os, shutil, numpy as np, pandas as pd
from frost.config import BENCHMARK_25_PAIRS
from frost.data_prep import compute_masked_scgpt_folds_isolated
from frost.downstream_imputation import prepare_imputation_folds, run_zero_leak_cv_pair
from frost.io import find_path, load_full_assay, load_lite_assay, load_full_obs_origin, make_checkerboard_split, load_precomputed_embedding

OUT_DIR = os.path.join(WORK_DIR, "out_imputation_cv{shard_sfx}")
os.makedirs(OUT_DIR, exist_ok=True)
# Run parameters (env-overridable; defaults = public seed-0 run with both methods).
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "{_dflt_seeds}").split(",") if x.strip() != "")
METHODS = tuple(x.strip() for x in os.environ.get("METHODS", "usher,frost_em,frost").split(",") if x.strip())
USHER_SEEDS = tuple(int(x) for x in os.environ.get("USHER_SEEDS", "{_dflt_usher}").split(",") if x.strip() != "")
SEED_TAG = "_".join(str(x) for x in SEEDS)
SEED = SEEDS[0]
print(f"[Impute CV] SEEDS={{SEEDS}} METHODS={{METHODS}} USHER_SEEDS={{USHER_SEEDS}}", flush=True)

IMP_PAIRS = {shard_repr}

ckpt = find_path(["best_model.pt"])
model_dir = os.path.dirname(ckpt) if ckpt is not None else None
summaries, qcs = [], []
_spatch_full_cache = {{}}

for spec in BENCHMARK_25_PAIRS:
    pid = IMP_PAIRS.get((spec.tissue, spec.combo))
    if pid is None:
        continue
    q_assay, rep = spec.combo.split("/")
    try:
        Xq, obs_q, var_q, xy_q = load_lite_assay(spec.tissue, q_assay, reorder_to_emb=True)
        Xr, obs_r, var_r, xy_r = load_lite_assay(spec.tissue, spec.target_assay, reorder_to_emb=True)
    except FileNotFoundError as exc:
        print(f"[SKIP] {{pid}}: {{exc}}")
        continue

    origin_q = load_full_obs_origin(spec.tissue, q_assay)
    split = make_checkerboard_split(xy_q, tile_um=500.0, origin=origin_q)
    full_q = load_full_assay(spec.tissue, q_assay)
    full_r = load_full_assay(spec.tissue, spec.target_assay)
    if (full_q is None or full_r is None) and spec.tissue in ("coad", "ov", "hcc"):
        from frost.data_prep import prepare_spatch_from_origin
        _tmp_imp_full = f"/tmp/frost_spatch_full_imp_{{spec.tissue}}"
        _spatch_full_cache[spec.tissue] = _tmp_imp_full
        need_assays = []
        if load_full_assay(spec.tissue, spec.target_assay, roots=[_tmp_imp_full]) is None:
            need_assays.append(spec.target_assay)
        if load_full_assay(spec.tissue, q_assay, roots=[_tmp_imp_full]) is None:
            need_assays.append(q_assay)
        if need_assays:
            prepare_spatch_from_origin(
                spec.tissue, assays=tuple(need_assays), work_dir="/tmp/frost_spatch_lite_tmp",
                n_sub=50000, min_per_type=200, seed=0, save_full=False, full_root=_tmp_imp_full,
            )
            shutil.rmtree(os.path.join("/tmp/frost_raw", f"spatch_{{spec.tissue}}"), ignore_errors=True)
        full_q = load_full_assay(spec.tissue, q_assay, roots=[_tmp_imp_full])
        full_r = load_full_assay(spec.tissue, spec.target_assay, roots=[_tmp_imp_full])

    print(f"[Impute CV] {{pid}} full_q={{None if full_q is None else full_q[0].shape}} full_r={{None if full_r is None else full_r[0].shape}} lite_q={{Xq.shape}} lite_r={{Xr.shape}}", flush=True)
    masked_folds = None
    Fx_full = None
    if rep == "scgpt":
        Fx_full = load_precomputed_embedding(spec.tissue, spec.target_assay, "scgpt", obs_r.index)
        assert model_dir is not None, "Missing scGPT-spatial model weights (best_model.pt)"
        prep_f = prepare_imputation_folds(Xq, var_q, obs_q, split["split"], Xr, var_r, obs_r, n_folds=5, min_det=0.05)
        masked_folds = compute_masked_scgpt_folds_isolated(
            spec.tissue, q_assay, spec.target_assay, model_dir=model_dir,
            out_dir=os.path.join(OUT_DIR, "masked_scgpt_cache"),
            scgpt_repo_dir=SGS_DIR,
            folds_genes_upper=prep_f["folds_genes_upper"],
            Xq=prep_f["Xs_cap"],
            obs_q=prep_f["obs_s_cap"],
            var_q=var_q,
        )
        print(f"[Impute CV] {{pid}}: masked scGPT embeddings ready (isolated process), starting folds", flush=True)

    res = run_zero_leak_cv_pair(
        pair_id=pid, tissue=spec.tissue, rep=rep,
        Xq_raw=Xq, var_q=var_q, xy_q=xy_q, obs_q=obs_q,
        train_idx=split["T"], holdout_idx=split["H"],
        Xr_raw=Xr, var_r=var_r, xy_r=xy_r, obs_r=obs_r,
        Fx_full=Fx_full, seed=SEED, masked_scgpt_folds=masked_folds,
        methods=METHODS, seeds=SEEDS, usher_seeds=USHER_SEEDS, full_q=full_q, full_r=full_r,
        upstream_usher_dir=os.path.join(WORK_DIR, "usher_upstream"),
    )
    summaries.append(res["summary"])
    qcs.append(res["qc"])
    # Flush partial CSV after each pair so progress is always preserved
    pd.concat(summaries, ignore_index=True).to_csv(os.path.join(OUT_DIR, f"pair_seed_level_summary_s{{SEED_TAG}}{shard_sfx}.csv"), index=False)
    pd.DataFrame(qcs).to_csv(os.path.join(OUT_DIR, "spatial_qc{shard_sfx}.csv"), index=False)
    print(f"[Impute CV] {{pid}} done.")

for _d in _spatch_full_cache.values():
    shutil.rmtree(_d, ignore_errors=True)

if summaries:
    df_sum = pd.concat(summaries, ignore_index=True)
    df_qc = pd.DataFrame(qcs)
    df_sum.to_csv(os.path.join(OUT_DIR, f"pair_seed_level_summary_s{{SEED_TAG}}{shard_sfx}.csv"), index=False)
    df_qc.to_csv(os.path.join(OUT_DIR, "spatial_qc{shard_sfx}.csv"), index=False)
    print(df_qc[["pair_id", "nn1_median_um", "expected_spacing", "spacing_flag"]].to_string(index=False))''', scgpt=True),
        ]))

    # ------------------------------------------------------------------
    # 07b_downstream_imputation_oop
    # ------------------------------------------------------------------
    paths.append(_save_nb("07b_downstream_imputation_oop", [
        _md("# 07b — COAD Out-of-Panel Spatial Imputation (CosMx 6K -> Visium HD FFPE)\n\nImputes Xenium-panel genes absent from CosMx 6K onto Visium HD FFPE 100 µm and 200 µm bins on adjacent COAD tissue sections at `seed=0`."),
        _code(boot_std),
        *_iso("07b", ENV_IMP, '''import os, numpy as np, pandas as pd
from frost.baselines import align_center, align_coral, align_mnn_ref, compute_mix_ref_indices
from frost.data_prep import prepare_pair_representations
from frost.downstream_imputation import aggregate_oop_bins, apply_coad_affine, avg_neighbor_rows, compute_li2022_metrics, knn_impute_multi_k, load_or_register_coad_affine, summarize_gene_metrics
from frost.io import find_path, load_lite_assay
from frost.representations import lognorm_cp10k
from frost.stage2 import apply_frost_105

OUT_DIR = os.path.join(WORK_DIR, "out_imputation_oop")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 0
MIN_DET_OOP = 0.05
KS = (5, 10, 15, 30)

ctx = prepare_pair_representations("coad", "cosmx6k", "xenium5k", "pca", out_dir=OUT_DIR, need_niche=False)
Xq, obs_q, var_q, xy_q = load_lite_assay("coad", "cosmx6k", reorder_to_emb=True)
Xr, obs_r, var_r, xy_r = load_lite_assay("coad", "xenium5k", reorder_to_emb=True)
Xf, obs_f, var_f, xy_f = load_lite_assay("coad", "visiumhd_ffpe", reorder_to_emb=True)

cos_syms = set(var_q["symbol"].str.upper())
xr_syms = var_r["symbol"].str.upper()
xf_syms = var_f["symbol"].str.upper()
ir = pd.Series(np.arange(len(xr_syms)), index=xr_syms.to_numpy())
ir = ir[~ir.index.duplicated()]
iq_f = pd.Series(np.arange(len(xf_syms)), index=xf_syms.to_numpy())
iq_f = iq_f[~iq_f.index.duplicated()]

shared_xf = sorted(set(ir.index) & set(iq_f.index))
oop_all = sorted((set(ir.index) - cos_syms) & set(iq_f.index))
_, _, _, ref_idx = compute_mix_ref_indices(ctx["lab_q_c"], ctx["split_q"]["H"], ctx["lab_r_c"], n_mix=6000, n_ref=20000, seed=0)

Yx_full = lognorm_cp10k(Xr[:, ir.loc[shared_xf].to_numpy()])
Yf_full = lognorm_cp10k(Xf[:, iq_f.loc[shared_xf].to_numpy()])
pos_xf = pd.Series(np.arange(len(shared_xf)), index=shared_xf)
oop_cols = pos_xf.loc[oop_all].to_numpy()
det_x = np.asarray((Yx_full[ref_idx][:, oop_cols] > 0).mean(axis=0)).ravel()
det_f = np.asarray((Yf_full[:, oop_cols] > 0).mean(axis=0)).ravel()
keep_oop = (det_x >= MIN_DET_OOP) & (det_f >= MIN_DET_OOP)
oop_cols_eval = oop_cols[keep_oop]
print(f"[OOP] Passing det >= {MIN_DET_OOP}: {len(oop_cols_eval)} / {len(oop_all)} genes")

Yr_oop = Yx_full[ref_idx][:, oop_cols_eval].tocsr()
Yf_oop = Yf_full[:, oop_cols_eval].toarray().astype(np.float32)

reg_cos = load_or_register_coad_affine("cosmx6k", "xenium5k")
reg_ffpe = load_or_register_coad_affine("visiumhd_ffpe", "xenium5k")
print("[OOP Registration] cosmx6k:", {k: reg_cos[k] for k in ("angle", "flip", "scale", "tx_um", "ty_um")})
print("[OOP Registration] visiumhd_ffpe:", {k: reg_ffpe[k] for k in ("angle", "flip", "scale", "tx_um", "ty_um")})

xy_q_reg = apply_coad_affine(xy_q, reg_cos)
xy_f_reg = apply_coad_affine(xy_f, reg_ffpe)

Fs, Fx, T = ctx["Fs"], ctx["Fx"], ctx["split_q"]["T"]
maps = {
    "raw": Fs,
    "center": align_center(Fs, Fx, T),
    "coral": align_coral(Fs, Fx, T),
    "mnn_ref": align_mnn_ref(Fs, Fx, T)[0],
}
fp_u = find_path([f"coad__cosmx6k_pca__USHER_s{SEED}.npy"])
if fp_u is not None:
    maps["usher"] = np.load(fp_u).astype(np.float32)
# FROST_EM / FROST_1.0.5 recomputed from the eb0 map exactly like imp_coad_oop.py (compute_frost_105_postproc: D5_FAST=1 gate, r_max=100, raw lite xy, device auto)
fp_eb0 = find_path([f"coad__cosmx6k_pca__eb0_s{SEED}.npy"])
if fp_eb0 is not None:
    F0 = np.load(fp_eb0).astype(np.float32)
    dep_s = obs_q["total_counts"].to_numpy(dtype=np.float64)
    dr_x = float(np.median(obs_r["total_counts"].to_numpy(dtype=np.float64)))
    Zc, _, F105, gmeta = apply_frost_105(
        F0, Fx, T, ref_idx, ctx["obs_r"]["label"].to_numpy(dtype=str),
        obs_q[["x", "y"]].to_numpy(), obs_r[["x", "y"]].to_numpy(dtype=np.float64), dep_s, dr_x,
        r_max_um=100.0, gate_cache={}, fast_gate=True, device="auto",
    )
    print("[OOP] FROST gate:", gmeta)
    maps["frost_em"] = np.asarray(Zc, np.float32)
    maps["frost"] = np.asarray(F105, np.float32)

origin = np.minimum(xy_r.min(0), np.minimum(xy_q_reg.min(0), xy_f_reg.min(0)))
mu_ref = Fx.mean(axis=0, keepdims=True)
rows = []
for mname, Fmap in maps.items():
    preds = knn_impute_multi_k(Fmap, Fx[ref_idx], Yr_oop, mu_ref, ks=KS)
    for k, pred_q in preds.items():
        for b_um in (200.0, 100.0):
            uc, cc, mc = aggregate_oop_bins(xy_q_reg, pred_q, origin, b_um)
            uf, cf, mf = aggregate_oop_bins(xy_f_reg, Yf_oop, origin, b_um)
            shared = sorted(set(uc[cc >= 5].tolist()) & set(uf[cf >= 5].tolist()))
            if not shared:
                continue
            pos_c = pd.Series(np.arange(len(uc)), index=uc).loc[shared].to_numpy()
            pos_f = pd.Series(np.arange(len(uf)), index=uf).loc[shared].to_numpy()
            met = compute_li2022_metrics(mf[pos_f], mc[pos_c])
            rows.append({"method": mname, "seed": SEED, "k": k, "bin_um": b_um, "n_bins": len(shared), **summarize_gene_metrics(met)})

# Random-neighbor floor (k=10)
rng_fl = np.random.RandomState(0)
nb_rand = rng_fl.randint(0, len(ref_idx), size=(len(Fs), 10))
pred_rand = avg_neighbor_rows(nb_rand, Yr_oop)
for b_um in (200.0, 100.0):
    uc, cc, mc = aggregate_oop_bins(xy_q_reg, pred_rand, origin, b_um)
    uf, cf, mf = aggregate_oop_bins(xy_f_reg, Yf_oop, origin, b_um)
    shared = sorted(set(uc[cc >= 5].tolist()) & set(uf[cf >= 5].tolist()))
    if shared:
        pos_c = pd.Series(np.arange(len(uc)), index=uc).loc[shared].to_numpy()
        pos_f = pd.Series(np.arange(len(uf)), index=uf).loc[shared].to_numpy()
        met = compute_li2022_metrics(mf[pos_f], mc[pos_c])
        rows.append({"method": "floor_rand", "seed": 0, "k": 10, "bin_um": b_um, "n_bins": len(shared), **summarize_gene_metrics(met)})

df_oop = pd.DataFrame(rows)
df_oop.to_csv(os.path.join(OUT_DIR, "oop_summary_all_s0.csv"), index=False)
print(df_oop[df_oop["k"] == 10].round(4).to_string(index=False))'''),
    ]))

    # ------------------------------------------------------------------
    # 08_verify
    # ------------------------------------------------------------------
    paths.append(_save_nb("08_verify", [
        _md("# 08 — Verification (Seed 0): paper v2 numbers (`|diff| <= 5e-4`) and bit-level agreement with the release run (`|diff| <= 1e-12`)\n\nCompares all seed-0 outputs from notebooks 02–07 (1) against the paper reference tables (`per_seed_25pairs_v2.csv`, `gate_86rows.csv` excluding dropped SEA-AD, `tma_metrics.csv`, `pair_seed_level_summary_v2.csv`, `oop_summary_all.csv`; tolerance 5e-4) and (2) against the tables of the release run kept in `reference_data/release_*.csv` (suites `release_*`; tolerance 1e-12, NaN equals NaN), and reports a PASS/FAIL table and diagnostics."),
        _code(boot_verify),
        _code('''import glob, os, pandas as pd
from frost.config import DEFAULT_VERIFY_TOL
from frost.io import find_path
from frost.verify import compare_25pairs_seed0, compare_gate_86, compare_imputation_seed0, compare_malignant_tables_seed0, compare_oop_seed0, compare_release_run, compare_tma_malignant_seed0, summarize_verification

OUT_DIR = os.path.join(WORK_DIR, "out_verify")
os.makedirs(OUT_DIR, exist_ok=True)
TOL = DEFAULT_VERIFY_TOL
REF_DIR = os.path.join(WORK_DIR, "reference_data")

# Merge sharded 07a1..07a5 imputation CV CSVs automatically if present
imp_merged_path = os.path.join(OUT_DIR, "pair_seed_level_summary_s0_merged.csv")
shard_csvs = sorted(glob.glob("/kaggle/input/**/pair_seed_level_summary_s*_s[1-5].csv", recursive=True) + glob.glob(os.path.join(WORK_DIR, "**", "pair_seed_level_summary_s*_s[1-5].csv"), recursive=True))
if shard_csvs:
    df_imp_merged = pd.concat([pd.read_csv(p) for p in shard_csvs], ignore_index=True).drop_duplicates(subset=["pair_id", "method", "seed", "level"])
    df_imp_merged.to_csv(imp_merged_path, index=False)
    print(f"[08_verify] Merged {len(shard_csvs)} imputation CV shards -> {len(df_imp_merged)} rows")
    qc_csvs = sorted(glob.glob("/kaggle/input/**/spatial_qc_s*.csv", recursive=True) + glob.glob(os.path.join(WORK_DIR, "**", "spatial_qc_s*.csv"), recursive=True))
    if qc_csvs:
        pd.concat([pd.read_csv(p) for p in qc_csvs], ignore_index=True).drop_duplicates(subset=["pair_id"]).to_csv(os.path.join(OUT_DIR, "spatial_qc_merged.csv"), index=False)

checks = []
for name, fn, prod_pat, ref_name, extra in [
    ("benchmark_25pairs", compare_25pairs_seed0, "metrics_25pairs_seed0.csv", "per_seed_25pairs_v2.csv", {}),
    ("gate_78", compare_gate_86, "gate_benchmark_results.csv", "gate_86rows.csv", {}),
    ("malignant_tma", compare_tma_malignant_seed0, "tma_metrics_s0.csv", "tma_metrics.csv", {}),
    ("malignant_primary", compare_malignant_tables_seed0, "malignant_cell_tables_s0.csv", "primary_tier1_tier2b.csv", {"suite_name": "malignant_primary"}),
    ("malignant_supp_tier2a", compare_malignant_tables_seed0, "malignant_cell_tables_s0.csv", "supp_tier2a_12pairs.csv", {"suite_name": "malignant_tier2a"}),
    ("imputation_cv", compare_imputation_seed0, "pair_seed_level_summary_s0.csv", "pair_seed_level_summary_v2.csv", {}),
    ("imputation_oop", compare_oop_seed0, "oop_summary_all_s0.csv", "oop_summary_all.csv", {}),
]:
    if name == "imputation_cv" and os.path.exists(imp_merged_path):
        p_prod = imp_merged_path
    else:
        p_prod = find_path([prod_pat])
    p_ref = os.path.join(REF_DIR, ref_name) if os.path.exists(os.path.join(REF_DIR, ref_name)) else find_path([ref_name])
    if p_prod is None or p_ref is None:
        print(f"[SKIP] {name}: prod={p_prod} | ref={p_ref}")
        continue
    checks.append(fn(pd.read_csv(p_prod), p_ref, tol=TOL, **extra))

# Second criterion: bit-level (<= RELEASE_TOL) agreement of the public rerun with the release run (tables of the release kernels, reference_data/release_*.csv)
RELEASE_TOL = 1e-12
for suite, prod_pat, ref_name, keys in [
    ("release_benchmark_25pairs", "metrics_25pairs_seed0.csv", "release_metrics_25pairs_seed0.csv", ["pair", "arm"]),
    ("release_gate_78", "gate_benchmark_results.csv", "release_gate_benchmark_results.csv", ["dataset", "combo", "rep"]),
    ("release_malignant_tma", "tma_metrics_s0.csv", "release_tma_metrics_s0.csv", ["scope", "level", "arm", "seed"]),
    ("release_malignant_tables", "malignant_cell_tables_s0.csv", "release_malignant_cell_tables_s0.csv", ["tissue", "combo", "task", "classifier", "arm", "seed"]),
    ("release_imputation_cv", "pair_seed_level_summary_s0.csv", "release_pair_seed_level_summary.csv", ["pair_id", "method", "seed", "level"]),
    ("release_imputation_oop", "oop_summary_all_s0.csv", "release_oop_summary_all_s0.csv", ["method", "seed", "k", "bin_um"]),
]:
    p_prod = imp_merged_path if (suite == "release_imputation_cv" and os.path.exists(imp_merged_path)) else find_path([prod_pat])
    p_ref = os.path.join(REF_DIR, ref_name)
    if p_prod is None or not os.path.exists(p_ref):
        print(f"[SKIP] {suite}: prod={p_prod} | ref={p_ref}")
        continue
    checks.append(compare_release_run(pd.read_csv(p_prod), p_ref, keys, suite, tol=RELEASE_TOL))

if checks:
    df_all = pd.concat(checks, ignore_index=True)
    df_all.to_csv(os.path.join(OUT_DIR, "verify_details_s0.csv"), index=False)
    summary = summarize_verification(df_all)
    print("\\n=== Verification Summary (tol =", TOL, ") ===")
    print(summary)
    print("\\n=== Full PASS/FAIL Matrix Sample (First 40 rows) ===")
    print(df_all[["suite", "pair", "arm", "metric", "expected", "observed", "diff", "status"]].head(40).to_string(index=False))
    fails = df_all[df_all["status"].isin(["FAIL", "MISSING"])]
    if not fails.empty:
        print(f"\\n=== FAIL / MISSING rows ({len(fails)} total) ===")
        print(fails.sort_values("abs_diff", ascending=False, na_position="first").head(60).to_string(index=False))
    else:
        print("\\nALL CHECKED METRICS PASSED WITHIN TOLERANCE.")
else:
    print("No verification pairs found yet. Attach outputs of 05a, 05b, 06, 07a, 07b.")'''),
    ]))

    return paths


if __name__ == "__main__":
    written = build_all()
    print(f"Generated {len(written)} notebooks:")
    for p in written:
        print(" ", os.path.relpath(p, HERE))
