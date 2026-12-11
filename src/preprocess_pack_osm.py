#!/usr/bin/env python
"""Pack datav2 OSM region masks (osm/) into a large sequential array.

Companion to ``preprocess_pack.py`` (which packs the SAM masks + caption embeddings into
``packed/``). The OSM masks in ``osm/mask-xx/<stem>.npy`` are ``(K, 256, 256)`` bool and the
matching cleaned tags are in ``osm/mask-xx.csv`` (row ``key_elements[i]`` == mask row ``i``).
Each per-image npy read is a random small-file open (the same I/O bottleneck that made
training slow), so this one-time pass reads every OSM mask once and writes the pre-downsampled
coverage into a few large arrays.

Output (``<data_dir>/packed_osm/``), in the SAME deterministic record order as
``DataV2Index.records``:

  osm_cov.npy   (T, grid, grid) fp16   pre-downsampled OSM coverage, concatenated over records
  osm_kw.npy    (T,) int32             keyword_eos index of the cleaned OSM tag per mask row
  osm_off.npy   (R+1,) int32           record i's OSM rows = [osm_off[i]:osm_off[i+1]]
  meta.json     {R, T, grid, ...}

Every cleaned OSM tag is already in ``keyword_eos`` (added by ``preprocess/add_osm_tags.py``),
so the training collator needs no change to resolve the region objective's text side.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import DataV2Index  # noqa: E402  (reuse its exact record order + accessors)


def _downsample(mask: np.ndarray, grid: int) -> np.ndarray:
    """(K, H, W) bool -> (K, grid, grid) float32 coverage fraction per patch cell."""
    K, H, W = mask.shape
    sy, sx = H // grid, W // grid
    m = mask[:, :sy * grid, :sx * grid].reshape(K, grid, sy, grid, sx).astype(np.float32)
    return m.mean(axis=(2, 4))


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack datav2 OSM region masks into packed_osm/.")
    ap.add_argument("--dir", default="/data/susanket/vlm/datav2", help="datav2 root (contains osm/)")
    ap.add_argument("--threads", type=int, default=16, help="parallel I/O workers")
    a = ap.parse_args()
    data_dir = Path(a.dir)
    osm_dir = data_dir / "osm"
    out = data_dir / "packed_osm"
    out.mkdir(parents=True, exist_ok=True)
    grid, max_regions = 16, 8
    nthreads = a.threads

    t0 = time.time()
    print("[pack_osm] building index ...", flush=True)
    idx = DataV2Index(data_dir, str(data_dir / "image-l"), mask_subdir="masks",
                      grid=grid, max_regions=max_regions, verbose=False)
    R = len(idx.records)
    print(f"[pack_osm] index ready in {time.time() - t0:.0f}s  R={R}", flush=True)

    # keyword/tag string -> keyword_eos index (O(1) lookup)
    kw2idx = {kw: i for i, kw in enumerate(idx.kw.keywords)}

    # ---- stem -> (shard_dir, [cleaned tags]) from the OSM CSVs (no npy I/O) ----
    print("[pack_osm] reading OSM CSVs (stem -> tags) ...", flush=True)
    osm_map: dict[str, tuple[Path, list[str]]] = {}
    for f in sorted(osm_dir.glob("mask-*.csv")):
        shard = osm_dir / f.name.replace(".csv", "")
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                raw = (row.get("key_elements") or "").strip()
                if raw in ("", "[]"):
                    continue
                osm_map[row["file_name"]] = (shard, [str(t) for t in ast.literal_eval(raw)])
    print(f"[pack_osm] {len(osm_map)} image(s) have OSM regions", flush=True)

    # ---- deterministic per-record cap (same convention as the SAM path); returns kept INDICES ----
    def kept_indices(tags: list[str], stem: str) -> list[int]:
        n = len(tags)
        if n <= max_regions:
            return list(range(n))
        seed = int.from_bytes(hashlib.md5(stem.encode()).digest()[:8], "little")
        return sorted(random.Random(seed).sample(range(n), max_regions))

    # ---- OSM offsets (no I/O) ----
    osm_off = np.zeros((R + 1,), np.int32)
    acc = 0
    for i, rec in enumerate(idx.records):
        if rec.stem in osm_map:
            acc += min(len(osm_map[rec.stem][1]), max_regions)
        osm_off[i + 1] = acc
    T = int(osm_off[-1])
    print(f"[pack_osm] T (total packed OSM rows) = {T}", flush=True)

    # ---- allocate outputs ----
    osm_cov = np.zeros((T, grid, grid), np.float16)
    osm_kw = np.full((T,), -1, np.int32)

    # ---- parallel pack (I/O-bound; np.load releases the GIL) ----
    def pack_one(i: int) -> None:
        rec = idx.records[i]
        ent = osm_map.get(rec.stem)
        if ent is None:
            return
        shard, tags = ent
        keep = kept_indices(tags, rec.stem)          # aligned indices into tags AND mask rows
        m = np.asarray(np.load(shard / f"{rec.stem}.npy", mmap_mode="r")[keep])  # (K', 256, 256) bool
        cov = _downsample(m, grid)                    # (K', grid, grid) coverage
        o0 = int(osm_off[i])
        for k, ii in enumerate(keep):
            osm_cov[o0 + k] = cov[k].astype(np.float16)
            osm_kw[o0 + k] = int(kw2idx.get(tags[ii], -1))

    def pack_safe(i: int):
        try:
            pack_one(i)
            return None
        except Exception as e:
            return f"{i}: {e}"

    t1 = time.time()
    done = 0
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=nthreads) as ex:
        for err in ex.map(pack_safe, range(R), chunksize=2000):
            if err is not None:
                errors.append(err)
            done += 1
            if done % 500_000 == 0:
                el = time.time() - t1
                print(f"[pack_osm] {done}/{R}  {done / el:.0f} rec/s  elapsed {el / 60:.1f}m", flush=True)
    print(f"[pack_osm] packed {R} records in {(time.time() - t1) / 60:.1f} min ({len(errors)} errors)",
          flush=True)
    if errors:
        print("[pack_osm] first errors:", errors[:5], flush=True)

    # ---- write outputs ----
    print("[pack_osm] writing arrays ...", flush=True)
    np.save(out / "osm_cov.npy", osm_cov)
    np.save(out / "osm_kw.npy", osm_kw)
    np.save(out / "osm_off.npy", osm_off)
    n_bad = int((osm_kw < 0).sum())
    meta = dict(R=R, T=T, grid=grid, max_regions=max_regions,
                n_images_with_osm=int(sum(1 for r in idx.records if r.stem in osm_map)),
                n_unresolved_tags=n_bad,
                created=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[pack_osm] DONE in {time.time() - t0:.0f}s -> {out}  (unresolved tags={n_bad})", flush=True)
    for name in ["osm_cov.npy", "osm_kw.npy", "osm_off.npy", "meta.json"]:
        p = out / name
        print(f"  {name:16s} {p.stat().st_size / 1e9:8.2f} GB", flush=True)


if __name__ == "__main__":
    main()
