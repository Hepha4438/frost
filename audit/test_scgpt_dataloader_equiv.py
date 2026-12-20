"""Mac test: real scGPT-spatial cell_emb.get_batch_cell_embeddings + real DataCollator(sampling=True), stub model.
Mode `native`: DataLoader(num_workers=min(affinity, bs) = 4 (affinity faked as 4 cores like Kaggle), pin_memory=True) -> reference.
Mode `inproc`: same call after frost.scgpt_worker.emulate_dataloader_workers_inprocess() -> must be bit-identical (and a naive
num_workers=0 run is also printed: it is expected to DIFFER, which is why plain num_workers=0 is not used).
Usage: test_scgpt_dataloader_equiv.py <native|inproc|naive0> <out.npy>   (needs /tmp/sgs_t = scGPT-spatial repo with stubbed model/tokenizer)"""
import os, sys, time
mode, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, "/tmp/sgs_t"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.sched_getaffinity = lambda pid: range(4)   # macOS has none; Kaggle kernels have 4 vCPUs
import multiprocessing; multiprocessing.set_start_method("fork", force=True)   # Linux (Kaggle) default; macOS defaults to spawn
import numpy as np, pandas as pd, torch, scipy.sparse as sp, anndata as ad
if mode == "inproc":
    from frost.scgpt_worker import emulate_dataloader_workers_inprocess
    emulate_dataloader_workers_inprocess()
elif mode == "naive0":
    import torch.utils.data as tud
    _B = tud.DataLoader
    tud.DataLoader = lambda *a, **k: _B(*a, **{**k, "num_workers": 0, "pin_memory": False})
from scgpt_spatial.tasks.cell_emb import get_batch_cell_embeddings

rng = np.random.RandomState(1)
n, g = 700, 1800                                   # 700 cells, 1800 genes; every 3rd cell has > 1200 genes => collator samples randomly
X = np.zeros((n, g), np.float32)
for i in range(n):
    k = 1500 if i % 3 == 0 else 300
    j = rng.choice(g, k, replace=False)
    X[i, j] = rng.poisson(2.0, k) + 1
gene_ids = np.arange(5, 5 + g)
stats = "/tmp/_sgs_stats.csv"
pd.DataFrame({"mean": rng.uniform(0.5, 2, g)}, index=gene_ids).to_csv(stats)
vocab = {"<cls>": 1, "<pad>": 0}
cfg = {"pad_value": -2, "pad_token": "<pad>", "embsize": 8}


class Stub(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.p = torch.nn.Parameter(torch.zeros(1))
    def _encode(self, ids, expr, src_key_padding_mask=None, batch_labels=None):
        w = torch.arange(1, 9, dtype=torch.float32)
        v = (ids.float() * (1 + expr.float().abs()) * (~src_key_padding_mask)).sum(1, keepdim=True)   # depends on WHICH genes were sampled
        out = torch.zeros(ids.shape[0], ids.shape[1], 8)
        out[:, 0, :] = v * w + 1.0
        return out


a = ad.AnnData(X=X)
res = []
for s in range(3):                                  # K passes like the worker: seed(s) before each
    np.random.seed(s); torch.manual_seed(s)
    res.append(get_batch_cell_embeddings(a, stats, cell_embedding_mode="cls", model=Stub(), vocab=vocab, max_length=1200, batch_size=64,
                                         model_configs=cfg, gene_ids=gene_ids, use_batch_labels=False))
np.save(out, np.stack(res))
print(mode, "done", np.stack(res).shape, flush=True)
