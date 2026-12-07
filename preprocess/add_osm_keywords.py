#!/usr/bin/env python3
"""Add OSM polygon labels to the precomputed keyword-EOS store.

Training with ``use_masks=True`` + ``precomputed_text=True`` looks every region
keyword up in ``keyword_eos/keywords.json`` (``KeywordEmbeddings.row`` raises
``KeyError`` for unknown entries, and the region template is the identity
``"{}"``), so the OSM labels produced by ``prepare_osm_regions.py`` must be part
of the store before training starts.

This script:
  1. reads every ``<region>.cache.pkl`` in the region cache and collects the
     label strings,
  2. loads the existing ``keyword_eos/`` store (sorted keywords.json + aligned
     keywords.npy),
  3. embeds only the *new* labels with the same Qwen3-Embedding EOS convention
     as ``precompute_keyword.py`` (raw last-layer hidden state at the EOS token,
     bfloat16 inference, float16 storage),
  4. merges, re-sorts, remaps the old rows and writes the new store atomically,
     after backing up the original files.

Usage::

    python preprocess/add_osm_keywords.py \
        --cache /data/susanket/vlm/osm/region_cache \
        --store /data/susanket/vlm/datav2/keyword_eos
    python preprocess/add_osm_keywords.py --device cpu
"""
from __future__ import annotations

import argparse
import bisect
import json
import logging
import os
import pickle
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_CACHE = "/data/susanket/vlm/osm/region_cache"
DEFAULT_STORE = "/data/susanket/vlm/datav2/keyword_eos"


def collect_osm_labels(cache_dir: Path) -> list[str]:
    labels: set[str] = set()
    n_files = 0
    for p in sorted(cache_dir.glob("*.cache.pkl")):
        with open(p, "rb") as f:
            d = pickle.load(f)
        labels.update(d.get("labels", []))
        n_files += 1
    logging.info("%d cache file(s) -> %d unique OSM labels", n_files, len(labels))
    return sorted(labels)


def choose_device(requested):
    if requested:
        return requested
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
        free = []
        for i in range(torch.cuda.device_count()):
            try:
                free.append((torch.cuda.mem_get_info(i)[0], i))
            except Exception:
                pass
        if free:
            return f"cuda:{max(free)[1]}"
    except Exception:
        pass
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=DEFAULT_CACHE,
                    help="Directory of <region>.cache.pkl files.")
    ap.add_argument("--store", default=DEFAULT_STORE, help="keyword_eos/ directory.")
    ap.add_argument("--model_name", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--model_dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--max_tokens", type=int, default=65_536)
    ap.add_argument("--max_bs", type=int, default=512)
    ap.add_argument("--device", default=None, help="e.g. cuda:1 or cpu (default: auto).")
    ap.add_argument("--no-backup", action="store_true",
                    help="Do not copy the original store files before overwriting.")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cache_dir, store = Path(a.cache), Path(a.store)
    kws_path, npy_path = store / "keywords.json", store / "keywords.npy"

    osm_labels = set(collect_osm_labels(cache_dir))

    with open(kws_path, encoding="utf-8") as f:
        existing: list[str] = json.load(f)
    assert len(existing) == len(set(existing)), "existing keywords.json has duplicates"
    old_set = set(existing)
    new_labels = sorted(osm_labels - old_set)
    logging.info("existing=%d, osm labels=%d, new to embed=%d",
                 len(existing), len(osm_labels), len(new_labels))
    if not new_labels:
        logging.info("nothing to do")
        return

    old_m = np.load(npy_path, mmap_mode="r")
    hidden = old_m.shape[1]

    try:
        from .precompute_eos import Embedder
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from precompute_eos import Embedder

    device = choose_device(a.device)
    logging.info("embedding %d new label(s) on %s", len(new_labels), device)
    emb = Embedder(a.model_name, device, a.model_dtype, a.attn,
                   a.max_length, a.max_tokens, a.max_bs, normalize=False)
    t0 = time.time()
    vec = emb.embed(emb.tokenize(new_labels), emb.plan_batches(emb.tokenize(new_labels)))
    logging.info("embedded in %.1fs; sample norm=%.3f", time.time() - t0,
                 float(np.linalg.norm(vec[0])))

    # merge + re-sort + remap old rows into the new order
    merged = sorted(old_set | set(new_labels))
    pos = {k: i for i, k in enumerate(merged)}
    new_m = np.empty((len(merged), hidden), dtype=old_m.dtype)
    for j, k in enumerate(existing):
        new_m[pos[k]] = np.asarray(old_m[j], dtype=old_m.dtype)
    for i, k in enumerate(new_labels):
        new_m[pos[k]] = np.asarray(vec[i], dtype=old_m.dtype)

    if not a.no_backup:
        bak = store / f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        bak.mkdir(parents=True, exist_ok=True)
        for p in (kws_path, npy_path, store / "metadata.json"):
            if p.exists():
                shutil.copy2(p, bak / p.name)
        logging.info("backed up original store -> %s", bak)

    def atomic_npy(path: Path, arr: np.ndarray):
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, arr)
        os.replace(tmp, path)

    def atomic_json(path: Path, obj):
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)

    atomic_npy(npy_path, new_m)
    atomic_json(kws_path, merged)

    meta = {}
    mp = store / "metadata.json"
    if mp.exists():
        meta = json.load(open(mp, encoding="utf-8"))
    meta.update({
        "model_name": a.model_name,
        "hidden_dim": int(hidden),
        "storage_dtype": str(np.dtype(old_m.dtype).name),
        "normalize": False,
        "count": len(merged),
        "osm_labels_added": len(new_labels),
        "osm_cache_dir": str(cache_dir),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })
    atomic_json(mp, meta)
    logging.info("wrote %d keywords (was %d) -> %s", len(merged), len(existing), store)


if __name__ == "__main__":
    main()
