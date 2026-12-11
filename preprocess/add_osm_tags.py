#!/usr/bin/env python3
"""Add the cleaned OSM region tags (datav2/osm/mask-*.csv) to the keyword-EOS store.

The OSM masks in ``datav2/osm/`` carry cleaned region tags (e.g. ``soccer pitch``,
``swimming pool``). Training's region objective looks every region tag up in
``keyword_eos/keywords.json`` (``KeywordEmbeddings.matrix`` raises ``KeyError`` for
unknown entries), so these tags must be in the store before training uses OSM masks.

Most are already present (shared with the SAM keywords / earlier OSM labels), but the
compound / underscore ones are not. This script:
  1. reads every ``datav2/osm/mask-*.csv`` and collects the distinct cleaned tags,
  2. loads the existing ``keyword_eos/`` store (sorted keywords.json + aligned keywords.npy),
  3. embeds only the *new* tags with the same Qwen3-Embedding EOS convention as
     ``precompute_keyword.py`` / ``add_osm_keywords.py`` (raw last-layer hidden state at
     the EOS token, bfloat16 inference, float16 storage),
  4. merges, re-sorts, remaps the old rows and writes the new store atomically, after
     backing up the original files.

Usage::
    python preprocess/add_osm_tags.py --osm /data/susanket/vlm/datav2/osm \
        --store /data/susanket/vlm/datav2/keyword_eos --device cuda:1
    python preprocess/add_osm_tags.py --dry-run          # just report the missing set
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_OSM = "/data/susanket/vlm/datav2/osm"
DEFAULT_STORE = "/data/susanket/vlm/datav2/keyword_eos"


def collect_osm_tags(osm_dir: Path) -> list[str]:
    """Distinct cleaned region tags across all ``mask-*.csv`` in the OSM dir."""
    tags: set[str] = set()
    n_rows = 0
    for f in sorted(osm_dir.glob("mask-*.csv")):
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                raw = (row.get("key_elements") or "").strip()
                if raw in ("", "[]"):
                    continue
                for t in ast.literal_eval(raw):
                    tags.add(str(t))
                n_rows += 1
    logging.info("%d non-empty CSV row(s) -> %d distinct cleaned OSM tags", n_rows, len(tags))
    return sorted(tags)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osm", default=DEFAULT_OSM, help="datav2/osm dir with mask-*.csv")
    ap.add_argument("--store", default=DEFAULT_STORE, help="keyword_eos/ directory")
    ap.add_argument("--model_name", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--model_dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--max_bs", type=int, default=512)
    ap.add_argument("--device", default="cuda:1", help="e.g. cuda:1 (NOT the LLM-server GPU) or cpu")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="report the missing set; embed/write nothing")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    store = Path(a.store)
    kws_path, npy_path = store / "keywords.json", store / "keywords.npy"

    osm_tags = collect_osm_tags(Path(a.osm))

    with open(kws_path, encoding="utf-8") as f:
        existing: list[str] = json.load(f)
    assert len(existing) == len(set(existing)), "keywords.json has duplicates"
    old_set = set(existing)
    new_tags = [t for t in osm_tags if t not in old_set]
    logging.info("store=%d  osm_tags=%d  NEW to embed=%d",
                 len(existing), len(osm_tags), len(new_tags))
    if not new_tags:
        logging.info("all OSM tags already in the store; nothing to do")
        return
    logging.info("sample new tags: %s", new_tags[:10])
    if a.dry_run:
        logging.info("DRY RUN: would embed %d tags. No files touched.", len(new_tags))
        return

    old_m = np.load(npy_path, mmap_mode="r")
    hidden = old_m.shape[1]

    # same Embedder + convention as add_osm_keywords.py / precompute_keyword.py
    try:
        from .precompute_eos import Embedder
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from precompute_eos import Embedder

    logging.info("embedding %d new tag(s) on %s", len(new_tags), a.device)
    emb = Embedder(a.model_name, a.device, a.model_dtype, a.attn,
                   a.max_length, 65536, a.max_bs, normalize=False)
    t0 = time.time()
    ids = emb.tokenize(new_tags)
    vec = emb.embed(ids, emb.plan_batches(ids))
    logging.info("embedded %d tag(s) in %.1fs; sample norm=%.3f",
                 len(new_tags), time.time() - t0, float(np.linalg.norm(vec[0])))

    # merge + re-sort + remap old rows into the new order
    merged = sorted(old_set | set(new_tags))
    pos = {k: i for i, k in enumerate(merged)}
    new_m = np.empty((len(merged), hidden), dtype=old_m.dtype)
    for j, k in enumerate(existing):
        new_m[pos[k]] = np.asarray(old_m[j], dtype=old_m.dtype)
    for i, k in enumerate(new_tags):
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
        "osm_datav2_tags_added": len(new_tags),
        "osm_datav2_src": str(Path(a.osm)),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })
    atomic_json(mp, meta)
    logging.info("wrote %d keywords (was %d) -> %s", len(merged), len(existing), store)


if __name__ == "__main__":
    main()
