"""Builds the DIAGNOSTIC notebook frost-diag-05a-orig-vs-release.ipynb (NOT part of the release set). Usage: python build_diag05a.py [pair_idx,...]
Embeds (a) the frost package (like 05a), (b) per pair, the script package embedded in the ORIGINAL kernel notebook that produced the paper number (kaggle_push/...), de-duplicated blobs, (c) diag05a.py."""
import base64, io, json, os, re, sys, tarfile
HERE = os.path.dirname(os.path.abspath(__file__)); REL = os.path.abspath(os.path.join(HERE, "..", "..")); REPO = os.path.abspath(os.path.join(REL, ".."))
sys.path.insert(0, REL)
import build_notebooks as BN

PAIRS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "5,7,10,21,23").split(",")]   # hrtav14, hrtah6, COAD FFPE, nTMA Prostate, tTMA2 Lymphoma
SRC = os.path.join(REPO, "research", "scripts")


# pair idx -> (kernel that produced the paper numbers = per_seed_25pairs source_dir, its pushed notebook under kaggle_push/)
KERNEL = {5: ("tmp_b_hrtav14 / 144-hrtav14-base", "b_hrtav14/144-hrtav14-base.ipynb"), 7: ("tmp_b_hrtah6 / 144-hrtah6-base", "b_hrtah6/144-hrtah6-base.ipynb"),
          10: ("tmp_w143_a / 143a-usher", "143a/143a-usher.ipynb"), 21: ("tmp_w144_tmaprostate / 144-tmaprostate-base", "b_tmaprostate/144-tmaprostate-base.ipynb"),
          23: ("tmp_w144_t2nonhodgkinslymph / 144-t2nonhodgkinslymph-base", "b_t2nonhodgkinslymph/144-t2nonhodgkinslymph-base.ipynb"),
          # round 2 (owner decision item 9): remaining pairs whose 05a v3 numbers deviate from the old ones
          4: ("tmp_b_hrtah1 / 144-hrtah1-base", "b_hrtah1/144-hrtah1-base.ipynb"), 18: ("tmp_w143_c / 143c-usher", "143c/143c-usher.ipynb"),
          1: ("tmp_w143_d / 143d-usher", "143d/143d-usher.ipynb"), 2: ("tmp_w143_d / 143d-usher", "143d/143d-usher.ipynb"),
          3: ("tmp_w143_e / 143e-usher", "143e/143e-usher.ipynb"), 6: ("tmp_b_hrtd8 / 144-hrtd8-base", "b_hrtd8/144-hrtd8-base.ipynb"),
          8: ("tmp_w143_a / 143a-usher", "143a/143a-usher.ipynb"), 12: ("tmp_w143_b / 143b-usher", "143b/143b-usher.ipynb"), 13: ("tmp_w143_b / 143b-usher", "143b/143b-usher.ipynb"),
          16: ("tmp_w143_c / 143c-usher", "143c/143c-usher.ipynb"), 17: ("tmp_w143_c / 143c-usher", "143c/143c-usher.ipynb"),
          20: ("tmp_w144_tmaovarian / 144-tmaovarian-base", "b_tmaovarian/144-tmaovarian-base.ipynb"), 22: ("tmp_w144_t2kidney / 144-t2kidney-base", "b_t2kidney/144-t2kidney-base.ipynb"),
          24: ("tmp_w144_t1crc / 144-t1crc-base", "b_t1crc/144-t1crc-base.ipynb")}
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
NSUB = int(sys.argv[3]) if len(sys.argv) > 3 else 0   # >0: small mode (N_SUB query + N_SUB target cells, seed 0)
import hashlib
SRC_PUSH = os.path.join(REPO, "kaggle_push")


def closure():
    seen, todo = [], ["run45", "run05c", "run11", "run04b", "run05", "run04"]
    while todo:
        m = todo.pop()
        if m in seen or not os.path.exists(os.path.join(SRC, m + ".py")):
            continue
        seen.append(m)
        s = open(os.path.join(SRC, m + ".py"), encoding="utf-8").read()
        for ln in re.findall(r"^[ \t]*(?:import|from)[ \t]+([^\n#]+)", s, re.M):
            todo += re.findall(r"\b(run\d+[a-z]?|struct_cache|baselines20_env|aux_spatial|imp_\w+)\b", ln)
    return sorted(seen)


def kernel_package(nb_rel):
    """Extract the script package embedded in the ORIGINAL pushed notebook (cell with `B = "<base64 tar.gz>"`) -> {module: bytes}."""
    nb = json.load(open(os.path.join(SRC_PUSH, nb_rel)))
    for c in nb["cells"]:
        t = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        if c["cell_type"] == "code" and "base64.b64decode(B)" in t:
            raw = base64.b64decode(re.search(r'\bB = "([A-Za-z0-9+/=]+)"', t).group(1))
            tf = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")
            return {os.path.basename(m.name)[:-3]: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile() and m.name.endswith(".py")}
    raise RuntimeError("no embedded package in " + nb_rel)


mods = closure()
blobs, manifest, table = {}, {}, {}
research = {m: open(os.path.join(SRC, m + ".py"), "rb").read() for m in mods}
for pi_, (kname, nb_rel) in KERNEL.items():
    if pi_ not in PAIRS:
        continue
    pk = kernel_package(nb_rel); manifest[pi_] = {}
    for m in mods:
        if m not in pk:
            raise RuntimeError(f"module {m} missing in original package of pair {pi_} ({kname})")
        h = hashlib.md5(pk[m]).hexdigest()[:8]; blobs[f"{m}__{h}"] = pk[m]; manifest[pi_][m] = h
        same = pk[m] == research[m]; ws = pk[m].rstrip(b"\n") == research[m].rstrip(b"\n")
        table.setdefault(m, {})[pi_] = (h, "giống" if same else ("giống (chỉ khác dòng cuối)" if ws else "KHÁC"))
    d = f"/tmp/diag05a_orig/pair_{pi_:02d}"; os.makedirs(d, exist_ok=True)       # local assembled copies for Mac tests
    for m in mods:
        open(os.path.join(d, m + ".py"), "wb").write(pk[m])
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for name, data in blobs.items():
        ti = tarfile.TarInfo(f"blobs/{name}.py"); ti.size = len(data); tar.addfile(ti, io.BytesIO(data))
orig_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
json.dump({str(k): v for k, v in manifest.items()}, open(os.path.join(HERE, f"orig_manifest{TAG}.json"), "w"), indent=1)
rows = ["| module | research md5 | " + " | ".join(f"pair {k}: {KERNEL[k][0]}" for k in manifest) + " |", "|---|---|" + "---|" * len(manifest)]
for m in mods:
    rows.append(f"| {m} | {hashlib.md5(research[m]).hexdigest()[:8]} | " + " | ".join(f"{table[m][k][0]} {table[m][k][1]}" for k in manifest) + " |")
open(os.path.join(HERE, f"orig_vs_research_table{TAG}.md"), "w").write("\n".join(rows) + "\n")
diag_src = open(os.path.join(HERE, "diag05a.py"), encoding="utf-8").read()
boot = BN._bootstrap_cell(BN._encode_payload(include_ref_data=False), need_scib=True)
cells = [
    BN._md("# DIAG 05a — ORIGINAL metric code (research/scripts, today) vs RELEASE v3 on identical inputs\n\n"
           f"Pairs {PAIRS}: md5 of Fx / labels / H / ref / eval idx / q subset / each map Fs; per arm all scIB components (ilisi, clisi, kbet, nmi, ari, asw, bras, graph_conn, iso_labels), "
           "batch_v2, bio_v2, xfer, st_ari, pas. Same env as 05a (OMP/MKL/OPENBLAS=4, no NN_JOBS). Not a release kernel; no output is used in the paper tables."),
    BN._code(boot),
    BN._code("import base64, io, tarfile\nORIG_B64 = \"" + orig_b64 + "\"\nwith tarfile.open(fileobj=io.BytesIO(base64.b64decode(ORIG_B64)), mode='r:gz') as tf:\n    tf.extractall(WORK_DIR)\n"
             "import json, subprocess, sys\nr = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'POT==0.9.7.post1'], capture_output=True, text=True)\n"
             "MANIFEST = " + repr({k: v for k, v in manifest.items()}) + "\n"
             "for _pi, _mm in MANIFEST.items():\n    _d = os.path.join(WORK_DIR, f'orig_pair{_pi:02d}'); os.makedirs(_d, exist_ok=True)\n    for _m, _h in _mm.items():\n        open(os.path.join(_d, _m + '.py'), 'wb').write(open(os.path.join(WORK_DIR, 'blobs', f'{_m}__{_h}.py'), 'rb').read())\n    print('orig package', _pi, len(_mm), 'modules')"),
    BN._code("%%writefile diag05a.py\n" + diag_src),
    BN._code("import os\n"
             f"PAIRS = {PAIRS!r}\n"
             "for _i in PAIRS:\n"
             "    if os.path.exists(os.path.join(WORK_DIR, 'out_diag05a', f'pair_{_i:02d}.json')):\n"
             "        print(f'[resume] pair {_i} already done'); continue\n"
             f"    run_isolated('diag05a.py', {{**{BN.ENV_RUN45!r}, 'PAIR_IDX': str(_i), 'MODE': 'full', 'N_SUB': '{NSUB}', 'ORIG_DIR': os.path.join(WORK_DIR, f'orig_pair{{_i:02d}}')}})\n"),
]
out = os.path.join(HERE, f"frost-diag-05a-orig-vs-release{TAG}.ipynb")
for i, c in enumerate(cells):
    c.setdefault("id", f"diag05a-c{i}")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.13"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
print("modules", mods, "| nb bytes", os.path.getsize(out), "->", out)
