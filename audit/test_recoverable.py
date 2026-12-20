"""Check: release-regenerated recoverable_classes.json == original kernels' files (04b/26c/27c SPATCH; 136/141 TMA).
Usage: FROST_INPUT_ROOT unused; python audit/test_recoverable.py COAD_ROOT OV_ROOT HCC_ROOT   (roots containing spatch_<t>_lite/)"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from frost.recoverable import compute_recoverable_classes
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orig_recoverable")
for (t, f), root in zip((("coad", "coad_04b"), ("ov", "spatch_26c"), ("hcc", "spatch_27c")), sys.argv[1:4]):
    o = json.load(open(os.path.join(D, f + ".json")))
    r = compute_recoverable_classes(t, roots=[root])
    for a, v in r.items():
        assert v == o[a], f"{t}/{a}: release {v} != original {o[a]}"
    print(t, "OK", sorted(r))
