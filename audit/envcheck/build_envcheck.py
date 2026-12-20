"""Builds frost-diag-envcheck.ipynb (DIAGNOSTIC, small CPU kernel): env of 05a v3 vs env of the ORIGINAL pip command at the original date; prints pip freeze diff + Fx md5."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); REL = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REL)
import json, build_notebooks as BN
CUT = os.environ.get("CUTOFF", "2026-12-08T10:18:00Z")   # latest lastRunTime among the original kernels (hrtav14); window 2026-12-06..12-08
PAIRS = [5, 21]   # hrtav14 (PCA raw deviates), nTMA Prostate
ORIG_PIP = 'pot "anndata>=0.10,<0.12" scib-metrics harmonypy scanorama umap-learn'   # cell 1 of every original 143*/144* kernel
src = open(os.path.join(HERE, "fx_env.py"), encoding="utf-8").read()
boot = BN._bootstrap_cell(BN._encode_payload(include_ref_data=False), need_scib=True)
run = lambda tag: ("import os\n" f"print('######## {tag}')\n" f"for _i in {PAIRS!r}:\n"
                   f"    run_isolated('fx_env.py', {{**{BN.ENV_RUN45!r}, 'PAIR_IDX': str(_i)}})\n")
cells = [
    BN._md("# DIAG env check (small, CPU)\n\nA = environment exactly as release 05a v3 (image + bootstrap). B = same image + the ORIGINAL pip command "
           f"(`pip install {ORIG_PIP}`) resolved as of `{CUT}` with `uv pip install --system --exclude-newer`. Prints pip freeze, the diff A->B, and md5 of Fx for pairs {PAIRS}. "
           "Reference md5 of Fx (hrtav14): Kaggle 05a v3 env fc58067f1a52; Mac env reproducing the old numbers cb25af7a8c2f."),
    BN._code(boot),
    BN._code("%%writefile fx_env.py\n" + src),
    BN._code("import subprocess, sys\nFREEZE_A = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout\n"
             "open(os.path.join(WORK_DIR, 'freeze_A.txt'), 'w').write(FREEZE_A)\n" + run("A: release 05a v3 env")),
    BN._code("import subprocess, sys, difflib\n"
             "print(subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], capture_output=True, text=True).stdout)\n"
             f"_cmd = [sys.executable, '-m', 'uv', 'pip', 'install', '--system', '--python', sys.executable, '--exclude-newer', {CUT!r}, 'pot', 'anndata>=0.10,<0.12', 'scib-metrics', 'harmonypy', 'scanorama', 'umap-learn']\n"
             "_r = subprocess.run(_cmd, capture_output=True, text=True); print(_r.stdout[-6000:], _r.stderr[-6000:])\n"
             "FREEZE_B = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout\n"
             "open(os.path.join(WORK_DIR, 'freeze_B.txt'), 'w').write(FREEZE_B)\n"
             "print('===== pip freeze diff A -> B =====')\nprint('\\n'.join(difflib.unified_diff(FREEZE_A.splitlines(), FREEZE_B.splitlines(), 'A', 'B', lineterm='', n=0)))\n"
             + run("B: original pip command, exclude-newer " + CUT)),
]
for i, c in enumerate(cells):
    c.setdefault("id", f"envcheck-c{i}")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.13"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "frost-diag-envcheck.ipynb"); json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1); print("->", out, os.path.getsize(out))
