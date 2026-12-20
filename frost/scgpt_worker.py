"""Isolated worker for masked-gene scGPT-spatial embeddings (see data_prep.compute_masked_scgpt_folds_isolated)."""
import faulthandler
import os
import pickle
import sys
import time

faulthandler.dump_traceback_later(int(os.environ.get("SCGPT_FH_S", "900")), repeat=True, file=sys.stderr)   # a hang prints every thread's stack every 15 min

def emulate_dataloader_workers_inprocess():
    """Make scGPT-spatial's `DataLoader(num_workers=N, pin_memory=True)` run in the main process (no fork, no pin thread) WITHOUT changing values.

    The 07a1 worker hung (35 min, until timeout) while the multi-worker DataLoader shut down after the last batch of a fold. scGPT's
    DataCollator(sampling=True) draws `torch.randperm` for cells with > max_length genes, so the batch values depend on which RNG stream
    collates each batch: with N workers, `_BaseDataLoaderIter` draws base_seed = torch.empty((), int64).random_() from the main RNG and
    worker w is seeded with base_seed + w, batch i being collated by worker i % N. Here one generator state per worker is seeded the same way
    and swapped in around every collate call, so the result is bit-identical to the N-worker run (verified in audit/test_scgpt_dataloader_equiv.py).
    Must run BEFORE scgpt_spatial.tasks.cell_emb is imported (it binds `DataLoader` at import time)."""
    import torch
    import torch.utils.data as tud

    _Base = tud.DataLoader

    class _InProcessLoader(_Base):
        def __init__(self, dataset, *args, **kwargs):
            self._emul_nw = int(kwargs.get("num_workers", 0) or 0)
            kwargs["num_workers"] = 0
            kwargs["pin_memory"] = False
            kwargs.pop("prefetch_factor", None)
            kwargs.pop("persistent_workers", None)
            super().__init__(dataset, *args, **kwargs)
            self._emul_collate = self.collate_fn

        def __iter__(self):
            nw = self._emul_nw
            if nw <= 0:
                return super().__iter__()
            base_seed = torch.empty((), dtype=torch.int64).random_().item()   # same draw as the multi-worker iterator makes
            states = []
            for w in range(nw):
                g = torch.Generator()
                g.manual_seed(base_seed + w)
                states.append(g.get_state())
            counter = [0]
            inner = self._emul_collate

            def collate(batch):
                w = counter[0] % nw
                counter[0] += 1
                cur = torch.get_rng_state()
                torch.set_rng_state(states[w])
                try:
                    return inner(batch)
                finally:
                    states[w] = torch.get_rng_state()
                    torch.set_rng_state(cur)

            self.collate_fn = collate
            try:
                yield from super().__iter__()
            finally:
                self.collate_fn = inner

    tud.DataLoader = _InProcessLoader


if __name__ == "__main__":
    emulate_dataloader_workers_inprocess()
    job = pickle.load(open(sys.argv[1], "rb"))
    # Kaggle's notebook log showed no stack dump from the 07a1 hang, so also write the periodic dumps to a file in out_dir (kept in the kernel output)
    _stack_fh = open(os.path.join(job["out_dir"], "_scgpt_worker_stacks.txt"), "a")
    faulthandler.dump_traceback_later(int(os.environ.get("SCGPT_FH_S", "900")), repeat=True, file=_stack_fh)
    from frost.data_prep import compute_masked_scgpt_folds

    t0 = time.time()
    res = compute_masked_scgpt_folds(
        job["tissue"], job["query_assay"], job["target_assay"], model_dir=job["model_dir"], out_dir=job["out_dir"],
        scgpt_repo_dir=job["scgpt_repo_dir"], folds_genes_upper=job["folds"],
        Xq_override=job["Xq"], obs_q_override=job["obs_q"], var_q_override=job["var_q"],
    )
    print(f"[scgpt_worker] {len(res)} folds done in {time.time() - t0:.0f}s", flush=True)
