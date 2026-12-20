"""05b cvcrc1/2/5: prepare_reference_features must not pick another tissue's embedding order (cvlung/emb_scgpt/visiumhd_obs.csv collides).
Usage: python audit/test_crc_prepare.py <root with crc10x_p*/ and cvlung/>"""
import os, sys, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from frost.data_prep import prepare_reference_features
from frost.io import find_embedding_obs_ids
root = [sys.argv[1]]
for t in ("cvcrc1", "cvcrc2", "cvcrc5"):
    assert find_embedding_obs_ids(t, "visiumhd", "scgpt", roots=root) is None, f"{t}: picked a foreign embedding"
    assert find_embedding_obs_ids(t, "xenium", "scgpt", roots=root) is None
    c = prepare_reference_features(t, "visiumhd", "xenium", "pca", roots=root)
    print(t, "OK Fx", c["Fx"].shape, "n_ref", len(c["obs_r"]), hashlib.md5(np.ascontiguousarray(c["Fx"]).tobytes()).hexdigest()[:10])
assert find_embedding_obs_ids("cvlung", "visiumhd", "scgpt", roots=root) is not None, "cvlung must still find its own embedding"
print("cvlung own embedding still found")
