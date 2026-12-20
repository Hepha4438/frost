"""Dataset acquisition from original public sources and standardized lite AnnData preparation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import requests
import scipy.sparse as sp

from frost.config import BENCHMARK_25_PAIRS, FROST_HYPERPARAMS, SOURCE_REGISTRY
from frost.io import (
    find_path,
    load_all_recoverable_classes,
    load_full_assay,
    load_full_obs_origin,
    load_lite_assay,
    make_checkerboard_split,
    to_coarse_labels,
)
from frost.representations import (
    compute_niche_count_sum,
    compute_niche_pca,
    compute_shared_gene_pca,
    shared_gene_cols,
)


def download_file(url: str, dest_path: str, timeout: int = 120, retries: int = 1, max_seconds: int = 3600) -> str:
    """Download `url` to `dest_path` (I/O only; fail fast).

    - `max_seconds` is a hard wall-clock cap for the WHOLE file (all attempts); exceeding it raises immediately.
    - At most `retries` extra attempt(s) (default 1), resuming with an HTTP Range request while budget remains.
    - Byte progress is printed every 30 s; the final size is checked against Content-Length.
    """
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return dest_path
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    tmp_path = dest_path + ".part"
    name = os.path.basename(dest_path)
    t_start = time.time()
    last_err: Optional[Exception] = None

    def _fail(msg: str) -> "RuntimeError":
        got = os.path.getsize(tmp_path) if os.path.exists(tmp_path) else 0
        return RuntimeError(f"Download failed: file={name} url={url} bytes_downloaded={got} elapsed={time.time() - t_start:.0f}s (cap {max_seconds}s): {msg}")

    for attempt in range(1, int(retries) + 2):
        have = os.path.getsize(tmp_path) if os.path.exists(tmp_path) else 0
        headers = {"User-Agent": "FROST-Release-Downloader/1.0"}
        if have > 0:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                if have > 0 and resp.status_code != 206:
                    have = 0  # server ignored Range -> restart this file from scratch
                total = int(resp.headers["Content-Length"]) + have if resp.headers.get("Content-Length") else None
                t_log = time.time()
                with open(tmp_path, "ab" if have > 0 else "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        have += len(chunk)
                        now = time.time()
                        if now - t_log >= 30:
                            t_log = now
                            print(f"[download {name}] attempt {attempt}: {have / 1e6:.0f}/{(total or 0) / 1e6:.0f} MB, {now - t_start:.0f}s", flush=True)
                        if now - t_start > max_seconds:
                            raise _fail("total time cap exceeded")
            if total is not None and have != total:
                raise IOError(f"size mismatch: got {have} bytes, Content-Length says {total}")
            os.replace(tmp_path, dest_path)
            print(f"[download {name}] done: {have / 1e6:.0f} MB in {time.time() - t_start:.0f}s", flush=True)
            return dest_path
        except RuntimeError as exc:
            if str(exc).startswith("Download failed:"):
                raise  # cap exceeded: stop immediately, no retry
            last_err = exc
        except Exception as exc:
            last_err = exc
        print(f"[download {name}] attempt {attempt} failed: {last_err!r}", flush=True)
        if time.time() - t_start > max_seconds:
            raise _fail(f"total time cap exceeded after error: {last_err!r}")
    raise _fail(f"{last_err!r}")


def fetch_zenodo_nsclc_lung13(raw_dir: str = "/tmp/frost_raw") -> str:
    """Download CosMx NSCLC dataset directly from Zenodo record 15487520 into temp space."""
    url = SOURCE_REGISTRY["nsclc"]["url"]
    zip_path = os.path.join(raw_dir, "cosmx_lung.zip")
    out_dir = os.path.join(raw_dir, "nsclc_zenodo")
    if not os.path.isdir(out_dir):
        download_file(url, zip_path, timeout=300)
        os.makedirs(out_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
        if os.path.exists(zip_path):
            os.remove(zip_path)
    return out_dir


def fetch_zenodo_wang_tma(raw_dir: str = "/tmp/frost_raw", extract_h5ad: bool = False) -> Dict[str, str]:
    """Download Wang et al. 2025 TMA h5ad.zip & Source_Data.zip from Zenodo 16848917."""
    info = SOURCE_REGISTRY["tma_wang"]
    tma_dir = os.path.join(raw_dir, "tma_zenodo_16848917")
    h5_zip = os.path.join(tma_dir, "h5ad.zip")
    h5_dir = os.path.join(tma_dir, "h5ad")
    src_dir = os.path.join(tma_dir, "source_data")

    if not os.path.exists(h5_zip) and not os.path.isdir(h5_dir):
        download_file(info["url_h5ad"], h5_zip, timeout=300)
    if extract_h5ad and not os.path.isdir(h5_dir):
        os.makedirs(h5_dir, exist_ok=True)
        with zipfile.ZipFile(h5_zip, "r") as zf:
            zf.extractall(h5_dir)
        if os.path.exists(h5_zip):
            os.remove(h5_zip)

    if not os.path.isdir(src_dir):
        z_src = os.path.join(tma_dir, "Source_Data.zip")
        download_file(info["url_source_data"], z_src, timeout=180)
        os.makedirs(src_dir, exist_ok=True)
        with zipfile.ZipFile(z_src, "r") as zf:
            zf.extractall(src_dir)
        if os.path.exists(z_src):
            os.remove(z_src)

    return {"h5ad_zip": h5_zip, "h5ad_dir": h5_dir, "source_data_dir": src_dir}


def fetch_cellxgene_h5ad(source_key: str, raw_dir: str) -> str:
    """Download public CC-BY-4.0 dataset directly from CELLxGENE or S3."""
    meta = SOURCE_REGISTRY[source_key]
    url = str(meta["url"])
    fname = os.path.basename(url.split("?")[0])
    dest = os.path.join(raw_dir, source_key, fname)
    return download_file(url, dest, timeout=600)


def fetch_scgpt_spatial_weights(models_dir: str) -> str:
    """Fetch Figshare scGPT-spatial V1 weights archive if not mounted under /kaggle/input."""
    existing = find_path(["best_model.pt"])
    if existing is not None:
        return os.path.dirname(existing)

    fig_doi = SOURCE_REGISTRY["scgpt_spatial_v1"]["figshare_doi"]
    article_id = fig_doi.split(".")[-1]
    api_url = f"https://api.figshare.com/v2/articles/{article_id}/files"
    resp = requests.get(api_url, timeout=60)
    resp.raise_for_status()
    out_dir = os.path.join(models_dir, "scgpt_spatial_v1")
    os.makedirs(out_dir, exist_ok=True)
    for entry in resp.json():
        fname = entry["name"]
        if fname.endswith(".zip"):
            zpath = os.path.join(out_dir, fname)
            download_file(entry["download_url"], zpath, timeout=300)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(out_dir)
        elif fname in ("best_model.pt", "vocab.json", "args.json", "all_dict_mean_std.csv") or fname.endswith(".json"):
            download_file(entry["download_url"], os.path.join(out_dir, fname), timeout=300)

    hit = find_path(["best_model.pt"], roots=[out_dir])
    return os.path.dirname(hit) if hit is not None else out_dir


def fetch_spatch_share_metadata(portal_url: str = "http://spatch.pku-genomics.org") -> Dict[str, Any]:
    """Query public SPATCH portal metadata for download links (respecting non-redistribution)."""
    resp = requests.get(portal_url, timeout=30)
    resp.raise_for_status()
    return {"portal_url": portal_url, "status_code": resp.status_code}


def subsample_and_save_lite(
    X: sp.csr_matrix,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    xy: np.ndarray,
    out_h5ad: str,
    n_max: int = 50000,
    seed: int = 0,
    obs_full_parquet: Optional[str] = None,
) -> ad.AnnData:
    """Subsample up to `n_max` cells reproducibly, record obs_full coordinates, and save lite AnnData."""
    os.makedirs(os.path.dirname(os.path.abspath(out_h5ad)), exist_ok=True)
    obs = obs.copy()
    obs["x"] = xy[:, 0].astype(np.float64)
    obs["y"] = xy[:, 1].astype(np.float64)
    if obs_full_parquet is not None:
        obs.to_parquet(obs_full_parquet)

    n = X.shape[0]
    if n > n_max:
        rng = np.random.RandomState(seed)
        keep = np.sort(rng.choice(n, size=n_max, replace=False))
        X = X[keep].tocsr()
        obs = obs.iloc[keep].copy()

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.obsm["spatial"] = obs[["x", "y"]].to_numpy(dtype=np.float64)
    adata.write_h5ad(out_h5ad)
    return adata


def _extract_raw_counts(adata: ad.AnnData) -> sp.csr_matrix:
    """Select integer count matrix from X, layers, or raw.X (matches prep_tma.py:13-21)."""
    def _is_int(M) -> bool:
        d = M.data if sp.issparse(M) else np.asarray(M).ravel()
        d = d[:200000]
        d = d[d != 0]
        return bool(len(d)) and bool(np.allclose(d, np.round(d))) and bool((d >= 0).all())

    if _is_int(adata.X):
        return sp.csr_matrix(adata.X)
    for k in adata.layers.keys():
        if _is_int(adata.layers[k]):
            return sp.csr_matrix(adata.layers[k])
    if adata.raw is not None and _is_int(adata.raw.X):
        return sp.csr_matrix(adata.raw.X)
    return sp.csr_matrix(adata.X)


def precompute_pair_niche_cache(
    tissue: str,
    query_assay: str,
    target_assay: str,
    out_dir: str,
    roots: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact full-tissue 50-PC joint niche features and save float16 cache (matches run17.get_pair_niche)."""
    Xq, obs_q, var_q, xy_q = load_lite_assay(tissue, query_assay, roots=roots)
    Xr, obs_r, var_r, xy_r = load_lite_assay(tissue, target_assay, roots=roots)

    full_q = load_full_assay(tissue, query_assay, roots=roots)
    full_r = load_full_assay(tissue, target_assay, roots=roots)
    if full_q is None or full_r is None:
        raise FileNotFoundError(f"Full tissue H5AD required for niche cache: {tissue} {query_assay} / {target_assay}")

    Xq_n, obsq_n, varq_n, xyq_n = full_q
    Xr_n, obsr_n, varr_n, xyr_n = full_r
    _, _, common = shared_gene_cols(var_r, var_q)

    def _build_side(Xf, obsf, varf, xyf, lite_ids):
        sf = varf["symbol"].str.upper()
        fmap = pd.Series(np.arange(len(sf)), index=sf.values)[~sf.duplicated().values]
        gcols = fmap.reindex(common)
        assert gcols.notna().all(), f"Missing {int(gcols.isna().sum())} shared genes in full h5ad"
        Xf_g = Xf[:, gcols.to_numpy(dtype=int)].tocsr()
        pos = pd.Index(obsf.index.astype(str)).get_indexer(lite_ids.astype(str))
        missing = int((pos < 0).sum())
        assert missing / max(len(lite_ids), 1) <= 0.01, f"Too many missing lite cells in full h5ad: {missing}"
        valid = np.where(pos >= 0)[0]
        return compute_niche_count_sum(
            Xf_g, xyf, pos[valid], k_niche=int(FROST_HYPERPARAMS["knn_k_niche"]),
            n_out=len(lite_ids), valid_out_rows=valid,
        )

    nr_cnt = _build_side(Xr_n, obsr_n, varr_n, xyr_n, obs_r.index)
    nq_cnt = _build_side(Xq_n, obsq_n, varq_n, xyq_n, obs_q.index)
    niche_q, niche_r = compute_niche_pca(
        nq_cnt, nr_cnt,
        n_hvg=int(FROST_HYPERPARAMS["niche_n_hvg"]),
        n_pcs=int(FROST_HYPERPARAMS["niche_n_pcs"]),
    )
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f"niche_{target_assay}_{query_assay}.npy"), niche_r.astype(np.float16))
    np.save(os.path.join(out_dir, f"niche_{query_assay}.npy"), niche_q.astype(np.float16))
    return niche_q.astype(np.float32), niche_r.astype(np.float32)


def prepare_pair_representations(
    tissue: str,
    query_assay: str,
    target_assay: str,
    rep: str,
    out_dir: str,
    roots: Optional[Sequence[str]] = None,
    need_niche: bool = True,
    niche_f16_roundtrip: bool = False,
) -> Dict[str, Any]:
    """Prepare or load aligned representations (PCA / scGPT-spatial), 50-PC joint niche features, and splits."""
    Xq, obs_q, var_q, xy_q = load_lite_assay(tissue, query_assay, roots=roots, reorder_to_emb=True)
    Xr, obs_r, var_r, xy_r = load_lite_assay(tissue, target_assay, roots=roots, reorder_to_emb=True)

    origin_q = load_full_obs_origin(tissue, query_assay, roots=roots)
    split_q = make_checkerboard_split(xy_q, tile_um=float(FROST_HYPERPARAMS["checkerboard_tile_um"]), origin=origin_q)

    rec_dict = load_all_recoverable_classes(tissue, roots=roots)
    lab_q_c = to_coarse_labels(obs_q["label"].to_numpy(dtype=str), tissue, recoverable_dict=rec_dict)
    lab_r_c = to_coarse_labels(obs_r["label"].to_numpy(dtype=str), tissue, recoverable_dict=rec_dict)

    # Compute pair representation
    if rep == "pca":
        Fs, Fx, n_shared = compute_shared_gene_pca(
            Xr, var_r, Xq, var_q,
            n_hvg=int(FROST_HYPERPARAMS["pca_n_hvg"]),
            n_pcs=int(FROST_HYPERPARAMS["pca_n_pcs"]),
        )
    else:
        from frost.io import load_precomputed_embedding

        Fs = load_precomputed_embedding(tissue, query_assay, rep, obs_q.index, roots=roots)
        Fx = load_precomputed_embedding(tissue, target_assay, rep, obs_r.index, roots=roots)
        if Fs is None or Fx is None:
            raise FileNotFoundError(f"Missing precomputed {rep} embeddings for {tissue}:{query_assay}->{target_assay}")
        n_shared = len(set(var_r["symbol"].str.upper()) & set(var_q["symbol"].str.upper()))

    niche_q: Optional[np.ndarray] = None
    niche_r: Optional[np.ndarray] = None
    if need_niche:
        # Check for precomputed full-tissue niche cache first (exact run17.get_pair_niche convention).
        # Always scope strictly to `niche_{tissue}/` so tissues sharing assay names never collide.
        nx_local = os.path.join(out_dir, f"niche_{tissue}", f"niche_{target_assay}_{query_assay}.npy")
        ns_local = os.path.join(out_dir, f"niche_{tissue}", f"niche_{query_assay}.npy")
        nx_p = nx_local if os.path.isfile(nx_local) else find_path([f"niche_{tissue}/niche_{target_assay}_{query_assay}.npy"], roots=roots)
        ns_p = ns_local if os.path.isfile(ns_local) else find_path([f"niche_{tissue}/niche_{query_assay}.npy"], roots=roots)
        if nx_p and ns_p:
            nr_tmp = np.load(nx_p).astype(np.float32)
            nq_tmp = np.load(ns_p).astype(np.float32)
            if len(nr_tmp) == len(obs_r) and len(nq_tmp) == len(obs_q):
                niche_r, niche_q = nr_tmp, nq_tmp

        if niche_q is None or niche_r is None:
            full_q = load_full_assay(tissue, query_assay, roots=roots)
            full_r = load_full_assay(tissue, target_assay, roots=roots)
            if full_q is not None and full_r is not None:
                Xq_n, obsq_n, varq_n, xyq_n = full_q
                Xr_n, obsr_n, varr_n, xyr_n = full_r
                pos_q = pd.Index(obsq_n.index.astype(str)).get_indexer(obs_q.index.astype(str))
                pos_r = pd.Index(obsr_n.index.astype(str)).get_indexer(obs_r.index.astype(str))
                if (pos_q < 0).any() or (pos_r < 0).any():
                    valid_q, valid_r = np.where(pos_q >= 0)[0], np.where(pos_r >= 0)[0]
                    assert (len(pos_q) - len(valid_q)) / len(pos_q) <= 0.01
                    assert (len(pos_r) - len(valid_r)) / len(pos_r) <= 0.01
                else:
                    valid_q, valid_r = np.arange(len(pos_q)), np.arange(len(pos_r))
                _, _, common = shared_gene_cols(var_r, var_q)
                sf_r = varr_n["symbol"].str.upper()
                sf_q = varq_n["symbol"].str.upper()
                mr = pd.Series(np.arange(len(sf_r)), index=sf_r.values)[~sf_r.duplicated().values]
                mq = pd.Series(np.arange(len(sf_q)), index=sf_q.values)[~sf_q.duplicated().values]
                nr_cnt = compute_niche_count_sum(
                    Xr_n[:, mr.loc[common].to_numpy()].tocsr(), xyr_n, pos_r[valid_r],
                    k_niche=int(FROST_HYPERPARAMS["knn_k_niche"]), n_out=len(obs_r), valid_out_rows=valid_r,
                )
                nq_cnt = compute_niche_count_sum(
                    Xq_n[:, mq.loc[common].to_numpy()].tocsr(), xyq_n, pos_q[valid_q],
                    k_niche=int(FROST_HYPERPARAMS["knn_k_niche"]), n_out=len(obs_q), valid_out_rows=valid_q,
                )
            else:
                ir, iq, _ = shared_gene_cols(var_r, var_q)
                nr_cnt = compute_niche_count_sum(Xr[:, ir].tocsr(), xy_r, np.arange(len(xy_r)), k_niche=int(FROST_HYPERPARAMS["knn_k_niche"]))
                nq_cnt = compute_niche_count_sum(Xq[:, iq].tocsr(), xy_q, np.arange(len(xy_q)), k_niche=int(FROST_HYPERPARAMS["knn_k_niche"]))

            niche_q, niche_r = compute_niche_pca(
                nq_cnt, nr_cnt,
                n_hvg=int(FROST_HYPERPARAMS["niche_n_hvg"]),
                n_pcs=int(FROST_HYPERPARAMS["niche_n_pcs"]),
            )
            niche_cache_dir = os.path.join(out_dir, f"niche_{tissue}")
            os.makedirs(niche_cache_dir, exist_ok=True)
            nr_f16 = niche_r.astype(np.float16)
            nq_f16 = niche_q.astype(np.float16)
            np.save(os.path.join(niche_cache_dir, f"niche_{target_assay}_{query_assay}.npy"), nr_f16)
            np.save(os.path.join(niche_cache_dir, f"niche_{query_assay}.npy"), nq_f16)
            if niche_f16_roundtrip:
                niche_r = nr_f16.astype(np.float32)
                niche_q = nq_f16.astype(np.float32)

    os.makedirs(out_dir, exist_ok=True)
    return {
        "tissue": tissue,
        "query_assay": query_assay,
        "target_assay": target_assay,
        "rep": rep,
        "Fs": Fs,
        "Fx": Fx,
        "niche_q": niche_q,
        "niche_r": niche_r,
        "obs_q": obs_q,
        "obs_r": obs_r,
        "lab_q_c": lab_q_c,
        "lab_r_c": lab_r_c,
        "rec_dict": rec_dict,
        "xy_q": xy_q,
        "xy_r": xy_r,
        "split_q": split_q,
        "n_shared_genes": n_shared,
    }


def audit_source_redistribution() -> pd.DataFrame:
    """Summarize public availability and redistribution status of all benchmark sources."""
    rows: List[Dict[str, Any]] = []
    for key, info in SOURCE_REGISTRY.items():
        pairs_using = [p.paper_name for p in BENCHMARK_25_PAIRS if p.source_key == key]
        rows.append({
            "source_key": key,
            "citation": info["citation"],
            "license": info["license"],
            "redistributable": bool(info["redistributable"]),
            "origin_type": info["origin_type"],
            "n_benchmark_pairs": len(pairs_using),
            "pairs": "; ".join(pairs_using),
        })
    return pd.DataFrame(rows)


# ==============================================================================
# Original-source downloaders & standardized subsampling (SPATCH, NSCLC, TMA)
# ==============================================================================
SPATCH_ALIYUN_SHARES: Dict[str, Dict[str, str]] = {
    "coad": {
        "xenium5k": "Pdrp2CtWvxT",
        "cosmx6k": "3YUkMGpF6kp",
        "visiumhd_ffpe": "YTVzKjBmESy",
        "stereoseq": "h3tacUixPxw",
        "visiumhd_ff": "WDWdnhMTTNN",
    },
    "ov": {
        "xenium5k": "XeMJgCqLaqc",
        "cosmx6k": "Xe1gKRW4Nur",
        "visiumhd_ffpe": "x47NTPCjRpr",
        "stereoseq": "oRZtPzej3DC",
        "visiumhd_ff": "EJBrqSVxdBt",
    },
    "hcc": {
        "xenium5k": "oBV3wjiWuDS",
        "cosmx6k": "X8gUjpywjFs",
        "visiumhd_ffpe": "hr8v9tydBQB",
        "stereoseq": "VemEcTBYvbg",
        "visiumhd_ff": "Jgnk3r4UPPg",
    },
}


def stratified_subsample_indices(
    labels: np.ndarray,
    n_max: int = 50000,
    min_per_type: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """Stratified cell subsampling with minimum per-class floor matching paper prep scripts."""
    n_total = len(labels)
    if n_total <= n_max:
        return np.arange(n_total, dtype=np.int64)

    rng = np.random.RandomState(seed)
    lab = pd.Series(labels).astype(str).to_numpy()
    types, sizes = np.unique(lab, return_counts=True)
    floor = np.minimum(sizes, min_per_type)
    if int(floor.sum()) >= n_max:
        floor = np.minimum(sizes, n_max // len(types))
    rest = sizes - floor
    extra = np.floor((n_max - int(floor.sum())) * rest / max(int(rest.sum()), 1)).astype(int)
    chunks = [rng.choice(np.flatnonzero(lab == t), size=int(k), replace=False) for t, k in zip(types, floor + extra) if k > 0]
    return np.sort(np.concatenate(chunks)).astype(np.int64)


def resolve_aliyun_share(share_id: str) -> List[Dict[str, Any]]:
    """Resolve anonymous public Aliyun Drive share metadata for SPATCH datasets (no user token required)."""
    api = "https://bj21400.api.aliyunfile.com"
    headers = {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (compatible; spatch-downloader/1.0)"}

    tok_resp = requests.post(f"{api}/v2/share_link/get_share_token", json={"share_id": share_id, "ignoreError": True}, headers=headers, timeout=60)
    tok_resp.raise_for_status()
    tok_data = tok_resp.json()
    if "share_token" not in tok_data:
        raise RuntimeError(f"Could not obtain public Aliyun share_token for {share_id}: {tok_data}")

    ls_headers = {**headers, "x-share-token": tok_data["share_token"]}
    ls_resp = requests.post(
        f"{api}/v2/file/list",
        json={
            "limit": 100,
            "marker": "",
            "share_id": share_id,
            "parent_file_id": "root",
            "fields": "user_name,dir_size,url,content_type,upload_id,crc64_hash,revision_id,description",
            "url_expire_sec": 7200,
        },
        headers=ls_headers,
        timeout=60,
    )
    ls_resp.raise_for_status()
    return [
        {"name": item["name"], "size": int(item.get("size", 0)), "url": item.get("download_url") or item.get("url")}
        for item in ls_resp.json().get("items", [])
    ]


def prepare_spatch_from_origin(
    tissue: str,
    assays: Sequence[str],
    work_dir: str,
    n_sub: int = 50000,
    min_per_type: int = 200,
    seed: int = 0,
    cleanup_zips: bool = True,
    save_full: bool = True,
    full_root: Optional[str] = None,
) -> str:
    """Download raw SPATCH transcriptome H5ADs from public portal shares and build lite AnnData files."""
    if tissue not in SPATCH_ALIYUN_SHARES:
        raise ValueError(f"Unknown SPATCH tissue {tissue!r}; expected coad, ov, or hcc.")

    lite_dir = os.path.join(work_dir, f"spatch_{tissue}_lite")
    full_base = full_root if full_root is not None else (work_dir if save_full else "/tmp/frost_raw")
    full_dir = os.path.join(full_base, f"spatch_{tissue}")
    raw_dir = os.path.join("/tmp/frost_raw", f"spatch_{tissue}")
    os.makedirs(lite_dir, exist_ok=True)
    os.makedirs(full_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    for assay in assays:
        out_sub = os.path.join(lite_dir, f"{assay}_sub.h5ad")
        out_full = os.path.join(full_dir, f"{assay}_tx", "transcriptome", "adata.h5ad")
        if os.path.exists(out_sub) and (not save_full or os.path.exists(out_full)):
            continue

        share_id = SPATCH_ALIYUN_SHARES[tissue][assay]
        items = resolve_aliyun_share(share_id)
        assay_raw = os.path.join(raw_dir, f"{assay}_tx")
        os.makedirs(assay_raw, exist_ok=True)
        for it in items:
            dest = os.path.join(assay_raw, it["name"])
            download_file(it["url"], dest, timeout=600)
            if dest.endswith(".zip"):
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(assay_raw)
                if cleanup_zips:
                    os.remove(dest)

        # Locate extracted adata.h5ad
        src_h5 = find_path(["adata.h5ad"], roots=[assay_raw])
        if src_h5 is None:
            raise FileNotFoundError(f"No adata.h5ad found after extracting SPATCH {tissue}/{assay}")

        os.makedirs(os.path.dirname(out_full), exist_ok=True)
        if os.path.abspath(src_h5) != os.path.abspath(out_full):
            shutil.move(src_h5, out_full)

        a = ad.read_h5ad(out_full)
        if "x" not in a.obs.columns and "spatial" in a.obsm:
            xy = np.asarray(a.obsm["spatial"], dtype=np.float64)[:, :2]
            a.obs["x"] = xy[:, 0]
            a.obs["y"] = xy[:, 1]
        else:
            xy = a.obs[["x", "y"]].to_numpy(dtype=np.float64)

        obs_full_path = os.path.join(lite_dir, f"{assay}_obs_full.parquet")
        a.obs.to_parquet(obs_full_path)

        # Exact inspect_lite_tissue.py protocol: stratified subsample on ALL a.n_obs BEFORE high_quality filtering.
        # run04.load_assay (load_lite_assay) filters high_quality == 1 when reading *_sub.h5ad.
        X_cnt = _extract_raw_counts(a)
        lbl_col = "annotation" if "annotation" in a.obs.columns else "cell_type"
        pick_idx = stratified_subsample_indices(a.obs[lbl_col].to_numpy(), n_max=n_sub, min_per_type=min_per_type, seed=seed)
        sub = ad.AnnData(X=X_cnt[pick_idx].astype(np.float32), obs=a.obs.iloc[pick_idx].copy(), var=a.var.copy())
        sub.obsm["spatial"] = xy[pick_idx]
        sub.write_h5ad(out_sub, compression="gzip")

        if not save_full and full_root is None:
            shutil.rmtree(assay_raw, ignore_errors=True)
            if os.path.exists(out_full):
                os.remove(out_full)

    if not save_full and full_root is None:
        shutil.rmtree(raw_dir, ignore_errors=True)
        shutil.rmtree(full_dir, ignore_errors=True)

    # recoverable_classes.json (run04b section C logic; same file the original 04b/26c/27c kernels fed to the evaluation)
    from .recoverable import write_recoverable_json
    write_recoverable_json(tissue, lite_dir, roots=[work_dir])
    return lite_dir


def _install_scgpt_runtime_shims() -> None:
    """Register minimal stubs for unused scgpt-spatial optional imports and legacy numpy/scipy aliases."""
    import importlib
    import sys
    from types import ModuleType

    # Legacy numpy/scipy attributes referenced inside scgpt_spatial/tasks/cell_emb.py
    for _np_attr, _py_ty in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, _np_attr):
            setattr(np, _np_attr, _py_ty)
    if not hasattr(sp.spmatrix, "A"):
        sp.spmatrix.A = property(lambda self: self.toarray())

    # flash_attn stub (unused when use_fast_transformer=False)
    if "flash_attn" not in sys.modules:
        try:
            importlib.import_module("flash_attn")
        except ImportError:
            fa = ModuleType("flash_attn")
            for sub_name, attrs in [
                ("flash_attn.flash_attention", {"FlashMHA": object, "FlashAttention": object}),
                ("flash_attn.flash_attn_interface", {"flash_attn_unpadded_qkvpacked_func": lambda *a, **k: None}),
                ("flash_attn.bert_padding", {"unpad_input": lambda *a, **k: None, "pad_input": lambda *a, **k: None}),
                ("flash_attn.modules", {}),
                ("flash_attn.modules.mha", {"FlashCrossAttention": object}),
            ]:
                mod = ModuleType(sub_name)
                for k, v in attrs.items():
                    setattr(mod, k, v)
                sys.modules[sub_name] = mod
            fa.flash_attention = sys.modules["flash_attn.flash_attention"]
            fa.flash_attn_interface = sys.modules["flash_attn.flash_attn_interface"]
            fa.bert_padding = sys.modules["flash_attn.bert_padding"]
            fa.modules = sys.modules["flash_attn.modules"]
            sys.modules["flash_attn"] = fa

    # scib stub (unused by cell embedding inference)
    if "scib" not in sys.modules:
        try:
            importlib.import_module("scib")
        except ImportError:
            sys.modules["scib"] = ModuleType("scib")

    # Minimal pure-Python torchtext.vocab shim if native torchtext binary fails on newer PyTorch
    need_tt_shim = False
    try:
        import torchtext.vocab as _ttv  # noqa: F401
    except Exception:
        need_tt_shim = True

    if need_tt_shim:
        class _Vocab:
            def __init__(self, stoi_or_inner=None):
                if isinstance(stoi_or_inner, dict):
                    self._stoi = dict(stoi_or_inner)
                elif hasattr(stoi_or_inner, "_stoi"):
                    self._stoi = dict(stoi_or_inner._stoi)
                else:
                    self._stoi = {}
                self.vocab = self
                self._default_index = None

            def __len__(self):
                return len(self._stoi)

            def __contains__(self, token):
                return token in self._stoi

            def __getitem__(self, token):
                if token in self._stoi:
                    return self._stoi[token]
                if self._default_index is not None:
                    return self._default_index
                raise RuntimeError(f"Token {token!r} not in vocab")

            def __call__(self, tokens):
                return [self[t] for t in tokens]

            def append_token(self, token):
                if token not in self._stoi:
                    self._stoi[token] = len(self._stoi)

            def insert_token(self, token, index):
                items = [k for k in self._stoi if k != token]
                items.insert(index, token)
                self._stoi = {k: i for i, k in enumerate(items)}

            def set_default_index(self, index):
                self._default_index = index

            def get_stoi(self):
                return dict(self._stoi)

            def get_itos(self):
                itos = [None] * len(self._stoi)
                for k, i in self._stoi.items():
                    itos[i] = k
                return itos

            def lookup_indices(self, tokens):
                return [self[t] for t in tokens]

        def _vocab_fn(ordered_dict, min_freq=1, specials=None, special_first=True):
            keys = list(ordered_dict.keys())
            if specials:
                keys = (list(specials) + [k for k in keys if k not in specials]) if special_first else ([k for k in keys if k not in specials] + list(specials))
            return _Vocab({k: i for i, k in enumerate(keys)})

        tt = ModuleType("torchtext")
        tt_v = ModuleType("torchtext.vocab")
        tt_v.Vocab = _Vocab
        tt_v.vocab = _vocab_fn
        tt.vocab = tt_v
        sys.modules["torchtext"] = tt
        sys.modules["torchtext.vocab"] = tt_v


def compute_scgpt_embeddings_for_assay(
    h5ad_path: str,
    model_dir: str,
    out_npy: str,
    out_obs_csv: str,
    scgpt_repo_dir: str = "/kaggle/working/scGPT-spatial",
    batch_size: int = 64,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Compute CLS embeddings using scGPT-spatial V1 weights matching 03a/76d protocol (K=5 if >5% >1200 genes)."""
    import sys
    import torch

    if not os.path.isdir(scgpt_repo_dir):
        subprocess.run(["git", "clone", SOURCE_REGISTRY["scgpt_spatial_v1"]["repo_url"], scgpt_repo_dir], check=True, timeout=900)
        subprocess.run(["git", "-C", scgpt_repo_dir, "checkout", "-q", SOURCE_REGISTRY["scgpt_spatial_v1"]["commit"]], check=True, timeout=300)
    if scgpt_repo_dir not in sys.path:
        sys.path.insert(0, scgpt_repo_dir)

    _install_scgpt_runtime_shims()
    from scgpt_spatial.model import TransformerModel
    from scgpt_spatial.tasks.cell_emb import get_batch_cell_embeddings
    from scgpt_spatial.tokenizer import GeneVocab
    from scgpt_spatial.tasks.cell_emb import load_pretrained

    vocab = GeneVocab.from_file(os.path.join(model_dir, "vocab.json"))
    for tok in ("<pad>", "<cls>", "<eoc>"):
        if tok not in vocab:
            vocab.append_token(tok)
    vocab.set_default_index(vocab["<pad>"])
    cfg = json.load(open(os.path.join(model_dir, "args.json")))

    model = TransformerModel(
        ntoken=len(vocab),
        d_model=cfg["embsize"],
        nhead=cfg["nheads"],
        d_hid=cfg["d_hid"],
        nlayers=cfg["nlayers"],
        nlayers_cls=cfg["n_layers_cls"],
        n_cls=1,
        vocab=vocab,
        dropout=cfg["dropout"],
        pad_token=cfg["pad_token"],
        pad_value=cfg["pad_value"],
        do_mvc=True,
        do_dab=False,
        use_generative_training=False,
        use_batch_labels=False,
        explicit_zero_prob=False,
        use_fast_transformer=False,
        fast_transformer_backend="flash",
        pre_norm=False,
        use_MVC_impute=True,
        use_moe_dec=True,
    )
    ckpt = torch.load(os.path.join(model_dir, "best_model.pt"), map_location="cpu")
    model.use_fast_transformer = False
    load_pretrained(model, ckpt, verbose=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    adata = ad.read_h5ad(h5ad_path)
    # Match 03a_embed_scgpt_spatial.ipynb read_lite: filter high_quality == 1 and use var.index as symbol
    if "high_quality" in adata.obs.columns:
        hq_mask = adata.obs["high_quality"].astype(int).to_numpy() == 1
        adata = adata[hq_mask].copy()
    syms = adata.var_names.astype(str).str.upper().to_numpy()
    keep = np.array([g in vocab for g in syms], dtype=bool)
    keep_idx = np.where(keep)[0]
    Xk = adata.X[:, keep_idx].tocsr().astype(np.float32) if sp.issparse(adata.X) else np.asarray(adata.X[:, keep_idx], dtype=np.float32)
    sym_k = syms[keep]
    gene_ids = np.array(vocab(list(sym_k)), dtype=int)

    a_sub = ad.AnnData(X=Xk, obs=pd.DataFrame(index=adata.obs_names.astype(str)), var=pd.DataFrame(index=sym_k))
    ng = np.asarray((Xk > 0).sum(axis=1)).ravel()
    K = 5 if float((ng > 1200).mean()) > 0.05 else 1
    os.environ["SGS_FP16"] = "1"
    stats_csv = os.path.join(model_dir, "all_dict_mean_std.csv")

    def _unit(E: np.ndarray) -> np.ndarray:
        X64 = np.asarray(E, dtype=np.float64)
        return X64 / np.clip(np.linalg.norm(X64, axis=1, keepdims=True), 1e-12, None)

    seeds = []
    for s in range(K):
        np.random.seed(s)
        torch.manual_seed(s)
        seeds.append(
            get_batch_cell_embeddings(
                a_sub,
                stats_csv,
                cell_embedding_mode="cls",
                model=model,
                vocab=vocab,
                max_length=1200,
                batch_size=batch_size,
                model_configs=cfg,
                gene_ids=gene_ids,
                use_batch_labels=False,
            )
        )
    emb = _unit(np.mean([_unit(E) for E in seeds], axis=0)) if K > 1 else np.asarray(seeds[0], dtype=np.float32)
    emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)

    os.makedirs(os.path.dirname(os.path.abspath(out_npy)), exist_ok=True)
    np.save(out_npy, emb)
    obs_df = adata.obs.copy()
    obs_df.index = adata.obs_names.astype(str)
    obs_df["n_genes_vocab"] = ng
    obs_df.to_csv(out_obs_csv)
    return emb, obs_df


NSCLC_10_COARSE: Dict[str, str] = {
    "fibroblast": "fibroblast",
    "neutrophil": "neutrophil",
    "plasmablast": "plasmablast",
    "endothelial": "endothelial",
    "epithelial": "epithelial",
    "B-cell": "B-cell",
    "mast": "mast",
    "T CD4 naive": "NK/T cell",
    "T CD4 memory": "NK/T cell",
    "T CD8 naive": "NK/T cell",
    "T CD8 memory": "NK/T cell",
    "Treg": "NK/T cell",
    "NK": "NK/T cell",
    "macrophage": "myeloid",
    "monocyte": "myeloid",
    "mDC": "myeloid",
    "pDC": "myeloid",
}


def _unique_gene_names(names: np.ndarray) -> np.ndarray:
    s = pd.Series(names, dtype=str)
    d = s.groupby(s).cumcount()
    return s.where(d == 0, s + "-" + d.astype(str)).to_numpy()


def _nn_median_spacing(xy: np.ndarray, n: int = 5000) -> float:
    from sklearn.neighbors import NearestNeighbors

    pts = np.asarray(xy, dtype=float)
    rng = np.random.RandomState(0)
    q = pts[rng.choice(len(pts), min(n, len(pts)), replace=False)]
    d, _ = NearestNeighbors(n_neighbors=2).fit(pts).kneighbors(q)
    return float(np.median(d[:, 1]))


def prepare_nsclc_from_zenodo(
    work_dir: str,
    n_sub: int = 50000,
    n_ref_lite: int = 100000,
    min_per_type: int = 200,
    px_um: float = 0.18,
    min_counts: int = 20,
    gap_um: float = 5000.0,
) -> str:
    """Download Zenodo 15487520 NSCLC CosMx archive and assemble Lung13 query + pooled nsclc_ref."""
    import glob
    import re
    import scipy.io

    lite_dir = os.path.join(work_dir, "scen1_nsclc_lite")
    full_dir = os.path.join(work_dir, "scen1_nsclc")
    if os.path.exists(os.path.join(lite_dir, "lung13_sub.h5ad")) and os.path.exists(os.path.join(lite_dir, "nsclc_ref_sub.h5ad")):
        return lite_dir

    raw_root = fetch_zenodo_nsclc_lung13("/tmp/frost_raw")
    neg_re = re.compile(r"^(NegPrb|Negative|SystemControl|FalseCode|Blank)", re.I)

    def _merge_nsclc_labels(fine_arr: np.ndarray) -> np.ndarray:
        out = []
        for v in fine_arr:
            s = str(v)
            if s in ("", "nan", "NA", "None"):
                out.append("nan")
            elif re.match(r"^tumor\b", s):
                out.append("tumor")
            elif s in NSCLC_10_COARSE:
                out.append(NSCLC_10_COARSE[s])
            else:
                out.append("nan")
        return np.array(out, dtype=object)

    def _read_tab(path: str, valid_sizes: set[int]) -> Tuple[pd.DataFrame, bool]:
        raw = pd.read_csv(path, sep="\t", header=None, dtype=str, keep_default_na=False)
        if len(raw) in valid_sizes:
            raw.columns = [f"c{i}" for i in range(raw.shape[1])]
            return raw, False
        df = raw.iloc[1:].reset_index(drop=True)
        df.columns = [str(c) for c in raw.iloc[0]]
        return df, True

    sections: Dict[str, Tuple[ad.AnnData, ad.AnnData, pd.DataFrame]] = {}
    qc_dirs = sorted(glob.glob(os.path.join(raw_root, "**", "qc"), recursive=True))
    for qc in qc_dirs:
        sec_dir = os.path.dirname(qc)
        sec_name = os.path.basename(sec_dir)
        key = re.sub(r"[^a-z0-9]+", "_", sec_name.lower()).strip("_")

        M = sp.csr_matrix(scipy.io.mmread(os.path.join(qc, "counts.mtx")))
        r, c = M.shape
        feat, _ = _read_tab(os.path.join(qc, "features.tsv"), {r, c})
        if len(feat) == r and len(feat) != c:
            M = M.T.tocsr()
        n_obs, _ = M.shape
        obs_t, ho = _read_tab(os.path.join(qc, "observations.tsv"), {n_obs})
        crd_t, _ = _read_tab(os.path.join(qc, "coordinates.tsv"), {n_obs})
        ids = obs_t[obs_t.columns[0]].astype(str).to_numpy() if (ho or obs_t.shape[1] > 1) else np.arange(n_obs).astype(str)

        lab_path = os.path.join(sec_dir, "labels.tsv")
        fine = np.full(n_obs, "nan", dtype=object)
        if os.path.exists(lab_path):
            raw_l = pd.read_csv(lab_path, sep="\t", header=None, dtype=str, keep_default_na=False)
            df_l = raw_l.iloc[1:].reset_index(drop=True)
            df_l.columns = [str(c) for c in raw_l.iloc[0]]
            kcol = df_l.columns[0]
            if pd.Index(df_l[kcol]).isin(pd.Index(ids)).mean() > 0.5:
                aligned = df_l.set_index(kcol).reindex(ids).fillna("nan")
                lcol = "cell_type" if "cell_type" in aligned.columns else aligned.columns[0]
                fine = aligned[lcol].astype(str).to_numpy()

        gcol = next((col for col in feat.columns if not (feat[col].astype(str).str.startswith("ENSG").mean() > 0.5)), feat.columns[0])
        genes = feat[gcol].astype(str).to_numpy()
        keep_g = ~pd.Series(genes).str.match(neg_re).to_numpy()
        Xg = M[:, keep_g].tocsr().astype(np.float32)

        num_cols = [col for col in crd_t.columns if pd.to_numeric(crd_t[col], errors="coerce").notna().mean() > 0.99]
        xy = crd_t[num_cols[-2:]].apply(pd.to_numeric).to_numpy(float)
        nn = _nn_median_spacing(xy)
        fac = px_um if nn > 30 else (1000.0 if nn < 1 else 1.0)
        xy = xy * fac

        labs = _merge_nsclc_labels(fine)
        tc = np.asarray(Xg.sum(1)).ravel()
        hq = ((tc >= min_counts) & (~pd.Series(labs).isin(["nan", "NA", "None", ""]).to_numpy())).astype(int)
        obs = pd.DataFrame(
            {
                "x": xy[:, 0],
                "y": xy[:, 1],
                "annotation": labs.astype(str),
                "annotation_fine": fine.astype(str),
                "high_quality": hq,
                "patient": re.sub(r"_?rep\d+$", "", sec_name, flags=re.I),
                "section": sec_name,
                "total_counts": tc,
                "n_genes": np.asarray((Xg > 0).sum(1)).ravel(),
            },
            index=pd.Index(key + "_" + _unique_gene_names(ids)),
        )
        var = pd.DataFrame(index=_unique_gene_names(genes[keep_g]))
        a_full = ad.AnnData(X=Xg, obs=obs, var=var)
        a_full.obsm["spatial"] = xy
        hq_idx = np.flatnonzero(hq == 1)
        pick = stratified_subsample_indices(obs["annotation"].iloc[hq_idx].to_numpy(), n_max=n_sub, min_per_type=min_per_type, seed=0)
        sections[key] = (a_full, a_full[hq_idx[pick]].copy(), obs)

    os.makedirs(lite_dir, exist_ok=True)
    os.makedirs(full_dir, exist_ok=True)

    def _save_combo(name: str, a_full: ad.AnnData, a_lite: ad.AnnData, pq: pd.DataFrame) -> None:
        tdir = os.path.join(full_dir, f"{name}_tx", "transcriptome")
        os.makedirs(tdir, exist_ok=True)
        a_full.write_h5ad(os.path.join(tdir, "adata.h5ad"), compression="gzip")
        a_lite.write_h5ad(os.path.join(lite_dir, f"{name}_sub.h5ad"), compression="gzip")
        pq.to_parquet(os.path.join(lite_dir, f"{name}_obs_full.parquet"))

    # Query: lung13
    if "lung13" in sections:
        _save_combo("lung13", *sections["lung13"])

    # Pooled multi-slice reference: Lung5 (x3), Lung6, Lung9 (x2), Lung12
    ref_keys = [k for k in ("lung5_rep1", "lung5_rep2", "lung5_rep3", "lung6", "lung9_rep1", "lung9_rep2", "lung12") if k in sections]
    rs = np.random.RandomState(0)
    fulls, lites, pqs = [], [], []
    offset_x = 0.0
    tot_lite = sum(sections[k][1].n_obs for k in ref_keys)
    for k in ref_keys:
        af, al, pq = sections[k]
        af, al, pq = af.copy(), al.copy(), pq.copy()
        xf = af.obs["x"].to_numpy()
        yf = af.obs["y"].to_numpy()
        dx, dy = offset_x - float(xf.min()), -float(yf.min())
        offset_x = float(xf.max()) + dx + gap_um
        for obj in (af, al):
            obj.obs["x"] = obj.obs["x"].to_numpy() + dx
            obj.obs["y"] = obj.obs["y"].to_numpy() + dy
            obj.obsm["spatial"] = obj.obs[["x", "y"]].to_numpy(float)
            obj.obs["lat_goc"] = k
        pq["x"] = pq["x"].to_numpy() + dx
        pq["y"] = pq["y"].to_numpy() + dy
        pq["lat_goc"] = k
        if n_ref_lite and tot_lite > n_ref_lite:
            m = int(round(n_ref_lite * al.n_obs / tot_lite))
            if m < al.n_obs:
                al = al[np.sort(rs.choice(al.n_obs, m, replace=False))].copy()
        fulls.append(af)
        lites.append(al)
        pqs.append(pq)

    if fulls:
        _save_combo("nsclc_ref", ad.concat(fulls, join="inner", merge="same"), ad.concat(lites, join="inner", merge="same"), pd.concat(pqs))

    # Write recoverable_classes.json (>=50 high-quality cells per class)
    rec = {}
    for name in ("lung13", "nsclc_ref"):
        p_sub = os.path.join(lite_dir, f"{name}_sub.h5ad")
        if os.path.exists(p_sub):
            sub = ad.read_h5ad(p_sub, backed="r")
            vc = sub.obs.loc[sub.obs["high_quality"].astype(int) == 1, "annotation"].astype(str).value_counts()
            rec[name] = sorted(c for c, cnt in vc.items() if cnt >= 50)
    json.dump(rec, open(os.path.join(lite_dir, "recoverable_classes.json"), "w"), indent=1)
    return lite_dir


HPCA_COARSE_MAP: Dict[str, str] = {
    "B_cell": "B",
    "Pre-B_cell_CD34-": "B",
    "Pro-B_cell_CD34+": "B",
    "NK_cell": "T/NK",
    "T_cells": "T/NK",
    "Endothelial_cells": "endothelial",
    "Epithelial_cells": "epithelial",
    "Hepatocytes": "epithelial",
    "Keratinocytes": "epithelial",
    "DC": "myeloid",
    "Macrophage": "myeloid",
    "Monocyte": "myeloid",
    "Myelocyte": "myeloid",
    "Neutrophils": "myeloid",
    "Pro-Myelocyte": "myeloid",
    "Chondrocytes": "stromal",
    "Fibroblasts": "stromal",
    "MSC": "stromal",
    "Osteoblasts": "stromal",
    "Smooth_muscle_cells": "stromal",
    "Tissue_stem_cells": "stromal",
}

TMA_TISSUE_ALIAS: Dict[str, str] = {
    "lymph node": "ln",
    "ovc": "ov",
    "blc": "bladder",
    "brc": "brc",
}


def run_singler_hpca_chunked(X: sp.csr_matrix, gene_names: np.ndarray, chunk_size: int = 100000) -> np.ndarray:
    """Annotate cells using BiocPy SingleR + HPCA (2024-02-26, matches prep_scen2b.py:81-95), fallback to R SingleR."""
    n_cells = X.shape[0]
    fine_out = np.empty(n_cells, dtype=object)
    try:
        import celldex
        import singler

        ref = celldex.fetch_reference("hpca", "2024-02-26", realize_assays=True)
        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            Xl = sp.csr_matrix(X[start:end], dtype=np.float32)
            lib = np.asarray(Xl.sum(1)).ravel()
            lib[lib == 0] = 1
            Xl = sp.diags(1e4 / lib) @ Xl
            Xl.data = np.log1p(Xl.data)
            Xc = sp.csc_matrix(Xl.T, dtype=np.float64)
            Xc.sum_duplicates()
            Xc.sort_indices()
            res = singler.annotate_single(
                test_data=Xc, test_features=list(gene_names),
                ref_data=ref, ref_labels="label.main", num_threads=4,
            )
            lab = res.column("best") if hasattr(res, "column") else res["best"]
            fine_out[start:end] = np.asarray(list(lab), dtype=object)
        return fine_out
    except ImportError:
        pass

    import tempfile

    # Install SingleR/celldex once if missing in the runtime R library
    r_check = subprocess.run(
        ["Rscript", "-e", 'if (!requireNamespace("SingleR", quietly=TRUE) || !requireNamespace("celldex", quietly=TRUE)) { install.packages("BiocManager", repos="https://cloud.r-project.org"); BiocManager::install(c("SingleR","celldex"), update=FALSE, ask=FALSE) }'],
        capture_output=True,
        text=True,
    )
    if r_check.returncode != 0:
        raise RuntimeError(f"R SingleR/celldex setup failed: {r_check.stderr[-400:]}")

    from scipy.io import mmwrite

    n_cells = X.shape[0]
    fine_out = np.empty(n_cells, dtype=object)
    with tempfile.TemporaryDirectory() as td:
        genes_p = os.path.join(td, "genes.txt")
        with open(genes_p, "w") as fg:
            for g in gene_names:
                fg.write(f"{g}\n")

        r_script = os.path.join(td, "run_singler.R")
        with open(r_script, "w") as fr:
            fr.write(
                'suppressPackageStartupMessages({library(Matrix); library(SingleR); library(celldex)})\n'
                'args <- commandArgs(trailingOnly=TRUE)\n'
                'ref <- celldex::HumanPrimaryCellAtlasData()\n'
                'genes <- readLines(args[1])\n'
                'M <- as(Matrix::readMM(args[2]), "dgCMatrix")\n'
                'rownames(M) <- genes\n'
                'lib <- Matrix::colSums(M); lib[lib == 0] <- 1\n'
                'M <- Matrix::t(Matrix::t(M) / lib) * 1e4\n'
                'M@x <- log1p(M@x)\n'
                'pred <- SingleR::SingleR(test=M, ref=ref, labels=ref$label.main)\n'
                'writeLines(as.character(pred$labels), args[3])\n'
            )

        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            mtx_p = os.path.join(td, "chunk.mtx")
            out_p = os.path.join(td, "labels.txt")
            mmwrite(mtx_p, X[start:end].T.tocsc())
            res = subprocess.run(["Rscript", r_script, genes_p, mtx_p, out_p], capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"SingleR chunk {start}:{end} failed: {res.stderr[-400:]}")
            lines = [ln.strip() for ln in open(out_p)]
            fine_out[start:end] = lines
    return fine_out


def prepare_tma_from_zenodo(
    work_dir: str,
    groups: Sequence[str] = ("nTMA", "tTMA1_merscope", "tTMA2"),
    bo_filter: Optional[Sequence[str]] = None,
    bo_exclude: Optional[Sequence[str]] = None,
    save_full: bool = True,
    n_sub: int = 50000,
    min_per_type: int = 200,
    min_cells: int = 2000,
) -> Dict[str, str]:
    """Download Wang et al. 2025 TMA h5ad.zip from Zenodo 16848917 and build standardized TMA pairs."""
    import gc
    import re
    import shutil

    paths = fetch_zenodo_wang_tma("/tmp/frost_raw", extract_h5ad=False)
    h5_zip = paths["h5ad_zip"]
    tmp_ex = "/tmp/frost_raw/tma_extract"
    os.makedirs(tmp_ex, exist_ok=True)
    neg_re = re.compile(r"^(NegPrb|Negative|SystemControl|FalseCode|Blank|NegControl|Unassigned|antisense|BLANK|DeprecatedCodeword)", re.I)

    def _read_member(zf: zipfile.ZipFile, fname: str) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zf.extract(fname, tmp_ex)
        p_h5 = os.path.join(tmp_ex, fname)
        adata = ad.read_h5ad(p_h5)
        X = _extract_raw_counts(adata).astype(np.float32)
        g = adata.var_names.astype(str).to_numpy()
        keep = ~pd.Series(g).str.match(neg_re).to_numpy()
        cols = {c.lower(): c for c in adata.obs.columns}
        for xk, yk in (("x_centroid", "y_centroid"), ("center_x", "center_y"), ("x", "y")):
            if xk in cols and yk in cols:
                xy = adata.obs[[cols[xk], cols[yk]]].to_numpy(dtype=np.float64)
                break
        else:
            xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]
        nn = _nn_median_spacing(xy[np.isfinite(xy).all(1)])
        fac = 1000.0 if nn < 1 else (0.18 if nn > 40 else 1.0)
        tt = np.array([TMA_TISSUE_ALIAS.get(str(v).strip().lower(), str(v).strip().lower()) for v in adata.obs["tissue_type"]])
        core = adata.obs["core"].astype(str).to_numpy()
        del adata
        os.remove(p_h5)
        gc.collect()
        return X[:, keep], _unique_gene_names(g[keep]), xy * fac, tt, core

    group_specs = {
        "nTMA": ("cvtma", "2023_xenium_panhuman_nTMA.h5ad", "2023_cosmx_multitissue_nTMA.h5ad", "cosmx"),
        "tTMA1_merscope": ("cvt1", "2023_xenium_panhuman_tTMA1.h5ad", "2023_merscope_breast_tTMA1.h5ad", "merscope"),
        "tTMA1_cosmx": ("cvt1", "2023_xenium_panhuman_tTMA1.h5ad", "2023_cosmx_multitissue_tTMA1.h5ad", "cosmx"),
        "tTMA2": ("cvt2", "2024_xenium_breast_tTMA2.h5ad", "2024_cosmx_multitissue_tTMA2.h5ad", "cosmx"),
    }

    built: Dict[str, str] = {}
    allow_set = {x.lower() for x in bo_filter} if bo_filter is not None else None
    excl_set = {x.lower() for x in bo_exclude} if bo_exclude is not None else set()
    with zipfile.ZipFile(h5_zip, "r") as zf:
        for gname in groups:
            pfx, ref_fn, qry_fn, qry_name = group_specs[gname]
            data = {
                "xenium": _read_member(zf, ref_fn),
                qry_name: _read_member(zf, qry_fn),
            }
            vx = pd.Series(data["xenium"][3]).value_counts()
            vq = pd.Series(data[qry_name][3]).value_counts()
            mos = sorted(m for m in (set(vx.index) & set(vq.index)) if m != "marker" and vx[m] >= min_cells and vq[m] >= min_cells)

            for m in mos:
                slug = re.sub(r"[^a-z0-9]", "", m)
                bo = f"{pfx}{slug}"
                if allow_set is not None and not any(k in bo for k in allow_set):
                    continue
                if any(k in bo for k in excl_set):
                    continue

                lite_dir = os.path.join(work_dir, f"scen1_{bo}_lite")
                full_dir = os.path.join(work_dir, f"scen1_{bo}")
                os.makedirs(lite_dir, exist_ok=True)
                rec = {}
                for asy in ("xenium", qry_name):
                    X_all, gnames, xy_all, tt_all, core_all = data[asy]
                    sel = np.flatnonzero(tt_all == m)
                    Xs = X_all[sel]
                    ok = np.flatnonzero(np.asarray(Xs.sum(1)).ravel() >= 20)
                    fine = run_singler_hpca_chunked(Xs[ok], gnames)
                    coarse = pd.Series(fine).map(HPCA_COARSE_MAP).fillna("other").to_numpy()
                    Xo = sp.csr_matrix(Xs[ok], dtype=np.float32)
                    obs = pd.DataFrame(
                        {
                            "x": xy_all[sel[ok], 0],
                            "y": xy_all[sel[ok], 1],
                            "annotation": coarse.astype(str),
                            "annotation_fine": fine.astype(str),
                            "high_quality": (coarse != "other").astype(int),
                            "patient": f"tma_{m}",
                            "section": core_all[sel[ok]].astype(str),
                            "core": core_all[sel[ok]].astype(str),
                            "total_counts": np.asarray(Xo.sum(1)).ravel(),
                            "n_genes": np.asarray((Xo > 0).sum(1)).ravel(),
                        },
                        index=pd.Index([f"{asy}_{sel[i]}" for i in ok]),
                    )
                    var = pd.DataFrame(index=pd.Index(gnames))
                    a_full = ad.AnnData(X=Xo, obs=obs, var=var)
                    a_full.obsm["spatial"] = obs[["x", "y"]].to_numpy(float)
                    if save_full:
                        tdir = os.path.join(full_dir, f"{asy}_tx", "transcriptome")
                        os.makedirs(tdir, exist_ok=True)
                        a_full.write_h5ad(os.path.join(tdir, "adata.h5ad"), compression="gzip")
                    obs.to_parquet(os.path.join(lite_dir, f"{asy}_obs_full.parquet"))

                    hq = np.flatnonzero(obs["high_quality"].to_numpy() == 1)
                    idx = hq[stratified_subsample_indices(obs["annotation"].iloc[hq].to_numpy(), n_max=n_sub, min_per_type=min_per_type, seed=0)]
                    a_full[idx].copy().write_h5ad(os.path.join(lite_dir, f"{asy}_sub.h5ad"), compression="gzip")
                    vc = obs.iloc[idx]["annotation"].value_counts()
                    rec[asy] = sorted(str(c) for c, cnt in vc.items() if cnt >= 50)
                rec_path = os.path.join(lite_dir, "recoverable_classes.json")
                if os.path.exists(rec_path):
                    prev_rec = json.load(open(rec_path))
                    prev_rec.update(rec)
                    rec = prev_rec
                json.dump(rec, open(rec_path, "w"), indent=1)
                built[bo] = lite_dir
            del data
            gc.collect()
    shutil.rmtree("/tmp/frost_raw", ignore_errors=True)
    return built


def prepare_reference_features(
    tissue: str,
    query_assay: str,
    target_assay: str,
    rep: str,
    roots: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Lightweight loader returning reference (Fx, xy_r, obs_r) for gate fitting."""
    Xr, obs_r, var_r, xy_r = load_lite_assay(tissue, target_assay, roots=roots, reorder_to_emb=True)
    if rep == "pca":
        Xq, _, var_q, _ = load_lite_assay(tissue, query_assay, roots=roots, reorder_to_emb=True)
        _, Fx, _ = compute_shared_gene_pca(Xr, var_r, Xq, var_q, n_hvg=2000, n_pcs=50)
    else:
        from frost.io import load_precomputed_embedding

        Fx = load_precomputed_embedding(tissue, target_assay, rep, obs_r.index, roots=roots)
        if Fx is None:
            raise FileNotFoundError(f"Missing {rep} embedding for {tissue}:{target_assay}")
    return {"Fx": Fx, "obs_r": obs_r, "xy_r": xy_r}


def compute_masked_scgpt_folds(
    tissue: str,
    query_assay: str,
    target_assay: str,
    model_dir: str,
    out_dir: str,
    n_folds: int = 5,
    scgpt_repo_dir: str = "/kaggle/working/scGPT-spatial",
    roots: Optional[Sequence[str]] = None,
    folds_genes_upper: Optional[Sequence[Sequence[str]]] = None,
    Xq_override: Optional[sp.csr_matrix] = None,
    obs_q_override: Optional[pd.DataFrame] = None,
    var_q_override: Optional[pd.DataFrame] = None,
) -> Dict[int, np.ndarray]:
    """Compute zero-leakage query scGPT-spatial embeddings with each fold's genes dropped prior to tokenization."""
    if Xq_override is not None and obs_q_override is not None and var_q_override is not None:
        Xq, obs_q, var_q = Xq_override, obs_q_override, var_q_override
    else:
        Xq, obs_q, var_q, _ = load_lite_assay(tissue, query_assay, roots=roots, reorder_to_emb=True)

    sym_q = var_q["symbol"].astype(str).str.upper().to_numpy()
    if folds_genes_upper is not None:
        masked_lists = [set(g.upper() for g in fl) for fl in folds_genes_upper]
    else:
        _, _, var_r, _ = load_lite_assay(tissue, target_assay, roots=roots, reorder_to_emb=True)
        sym_r = set(var_r["symbol"].astype(str).str.upper().to_numpy())
        common = np.array(sorted(set(sym_q) & sym_r))
        folds = np.array_split(np.random.RandomState(0).permutation(len(common)), n_folds)
        masked_lists = [set(common[fold_idx]) for fold_idx in folds]

    os.makedirs(out_dir, exist_ok=True)
    result: Dict[int, np.ndarray] = {}
    for fi, masked in enumerate(masked_lists):
        out_fp = os.path.join(out_dir, f"{tissue}_{query_assay}_fs_scgpt_fold{fi}.npy")
        if os.path.exists(out_fp):
            arr = np.load(out_fp).astype(np.float32)
            if len(arr) == len(obs_q):
                result[fi] = arr
                continue
        keep_cols = np.array([g not in masked for g in sym_q], dtype=bool)
        tmp_h5 = os.path.join(out_dir, f"_tmp_{tissue}_{query_assay}_f{fi}.h5ad")
        tmp_csv = os.path.join(out_dir, f"_tmp_{tissue}_{query_assay}_f{fi}.csv")
        ad.AnnData(X=Xq[:, keep_cols], obs=obs_q, var=var_q.iloc[keep_cols]).write_h5ad(tmp_h5)
        emb, _ = compute_scgpt_embeddings_for_assay(tmp_h5, model_dir, out_fp, tmp_csv, scgpt_repo_dir=scgpt_repo_dir)
        os.remove(tmp_h5)
        os.remove(tmp_csv)
        result[fi] = emb.astype(np.float32)
    return result


def compute_masked_scgpt_folds_isolated(
    tissue: str,
    query_assay: str,
    target_assay: str,
    model_dir: str,
    out_dir: str,
    folds_genes_upper: Sequence[Sequence[str]],
    Xq: sp.csr_matrix,
    obs_q: pd.DataFrame,
    var_q: pd.DataFrame,
    scgpt_repo_dir: str = "/kaggle/working/scGPT-spatial",
    timeout_s: int = 100 * 60,
) -> Dict[int, np.ndarray]:
    """Masked-gene scGPT embeddings in a FRESH python process (as the original `scgpt_mask_worker.py` in an isolated venv).

    07a1/07a4 hung (7 h, no error) right after the in-process scGPT passes (DataLoader forks + CUDA state in the USHER process).
    Here the scGPT/CUDA state dies with the worker; if all fold caches already exist they are reused without any subprocess;
    `timeout_s` turns a hang into one retry, then an error; the worker dumps all thread stacks every 15 min (faulthandler).
    """
    import pickle
    import subprocess
    import sys

    n_folds = len(folds_genes_upper)
    fps = [os.path.join(out_dir, f"{tissue}_{query_assay}_fs_scgpt_fold{fi}.npy") for fi in range(n_folds)]
    os.makedirs(out_dir, exist_ok=True)
    # Reuse fold caches of an earlier (stopped) run of the same shard attached as kernel source (verified bit-equal to the original worker output).
    import glob
    import shutil
    for fi, fp in enumerate(fps):
        if not os.path.exists(fp):
            prior = sorted(glob.glob(f"/kaggle/input/**/masked_scgpt_cache/{os.path.basename(fp)}", recursive=True))
            if prior and len(np.load(prior[0], mmap_mode="r")) == len(obs_q):
                shutil.copy(prior[0], fp)
                print(f"[scGPT-masked] reused prior cache {prior[0]}", flush=True)
    if not all(os.path.exists(fp) and len(np.load(fp, mmap_mode="r")) == len(obs_q) for fp in fps):
        job = os.path.join(out_dir, f"_job_{tissue}_{query_assay}_{os.getpid()}.pkl")
        with open(job, "wb") as f:
            pickle.dump({"tissue": tissue, "query_assay": query_assay, "target_assay": target_assay, "model_dir": model_dir,
                         "out_dir": out_dir, "folds": [list(g) for g in folds_genes_upper], "Xq": sp.csr_matrix(Xq),
                         "obs_q": obs_q, "var_q": var_q, "scgpt_repo_dir": scgpt_repo_dir}, f, protocol=4)
        pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1", PYTHONPATH=pkg_parent + os.pathsep + os.environ.get("PYTHONPATH", ""))
        print(f"[scGPT-masked] {tissue}:{query_assay} {n_folds} folds in isolated process (timeout {timeout_s}s)", flush=True)
        import collections
        import threading
        cmd = [sys.executable, "-m", "frost.scgpt_worker", job]
        for attempt in (1, 2):   # one retry after a timeout OR a non-zero exit (negative = killed by signal); folds already on disk are reused
            tail = collections.deque(maxlen=60)
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace")

            def _pump(p=proc, t=tail):
                for line in p.stdout:
                    t.append(line.rstrip("\n"))
                    print(line, end="", flush=True)

            th = threading.Thread(target=_pump, daemon=True)
            th.start()
            reason = None
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                rc, reason = None, f"timed out after {timeout_s}s"
            th.join(timeout=30)
            if rc == 0:
                break
            if reason is None:
                reason = f"exit code {rc}" + (f" (killed by signal {-rc})" if rc < 0 else "")
            done = [fi for fi, fp in enumerate(fps) if os.path.exists(fp)]
            print(f"[scGPT-masked] {tissue}:{query_assay} worker failed: {reason} (attempt {attempt}/2); folds on disk: {done}; last worker output:\n  "
                  + "\n  ".join(list(tail)[-25:]), flush=True)
            if attempt == 2:
                if rc is None:
                    raise subprocess.TimeoutExpired(cmd, timeout_s)
                raise subprocess.CalledProcessError(rc, cmd, output="\n".join(tail))
            print(f"[scGPT-masked] {tissue}:{query_assay} retrying once, reusing folds {done}", flush=True)
        os.remove(job)
    return {fi: np.load(fp).astype(np.float32) for fi, fp in enumerate(fps)}
