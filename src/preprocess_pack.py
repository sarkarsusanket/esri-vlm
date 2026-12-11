#!/usr/bin/env python
"""Pack datav2 per-image caption + mask files into large sequential arrays.

Root cause of slow training: each sample needs ~5 separate random small-file reads
(dino + summary + dense + cf + mask). On the shared SAN the per-file open/close (metadata)
is the bottleneck. This one-time pass reads every file once and writes them into a few
large arrays so training becomes fast mmap row/slice reads.

Output (``<data_dir>/packed/``), all in the SAME deterministic record order as
``DataV2Index.records`` (caption shard order x sorted stem):

  emb.npy       (R, 3, in_dim) fp16   [summary, dense, cf]  (zeros where missing)
  flags.npy     (R, 2) uint8          [has_dense, has_cf]
  mask_cov.npy  (T, grid, grid) fp16  pre-downsampled coverage, concatenated over records
  mask_kw.npy   (T,) int32            keyword_eos index per mask row
  mask_off.npy  (R+1,) int32          record i's mask rows = [mask_off[i]:mask_off[i+1]]
  meta.json     {R, T, grid, in_dim, ...}

The DINOv2 features stay in the existing ``image-l/`` shards (already fast random row reads).
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import DataV2Index  # noqa: E402  (reuse its exact record order + accessors)


def main() -> None:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data/susanket/vlm/datav2")
    image_l = data_dir / "image-l"
    out = data_dir / "packed"
    out.mkdir(parents=True, exist_ok=True)
    grid, max_regions, in_dim = 16, 8, 1024
    nthreads = int(sys.argv[2]) if len(sys.argv) > 2 else 20

    t0 = time.time()
    print(f"[pack] building index ...", flush=True)
    idx = DataV2Index(data_dir, str(image_l), mask_subdir="masks",
                      grid=grid, max_regions=max_regions, verbose=True)
    R = len(idx.records)
    print(f"[pack] index ready in {time.time() - t0:.0f}s  R={R}", flush=True)

    # keyword string -> keyword_eos index (O(1) lookup, faster than per-row bisect)
    kw2idx = {kw: i for i, kw in enumerate(idx.kw.keywords)}

    # ---- mask offsets need no I/O: derived from the usable mask count per record ----
    mask_off = np.zeros((R + 1,), np.int32)
    acc = 0
    for i, rec in enumerate(idx.records):
        if rec.mask:
            acc += min(len(rec.mask), max_regions)
        mask_off[i + 1] = acc
    T = int(mask_off[-1])
    print(f"[pack] T (total packed mask rows) = {T}", flush=True)

    # ---- allocate outputs ----
    emb = np.zeros((R, 3, in_dim), np.float16)
    flags = np.zeros((R, 2), np.uint8)
    mask_cov = np.zeros((T, grid, grid), np.float16)
    mask_kw = np.full((T,), -1, np.int32)

    # ---- parallel pack (I/O-bound; np.load releases the GIL) ----
    def pack_one(i: int) -> None:
        rec = idx.records[i]
        # summary (required for the global objective)
        s = idx._emb(rec, "summary")
        if s is None:
            raise ValueError(f"{rec.stem}: missing summary embedding")
        emb[i, 0] = s
        if rec.has_dense:
            d = idx._emb(rec, "dense_caption")
            if d is not None:
                emb[i, 1] = d
                flags[i, 0] = 1
        if rec.has_cf:
            c = idx._emb(rec, "cf_dense_caption")
            if c is not None:
                emb[i, 2] = c
                flags[i, 1] = 1
        if rec.mask:
            kws, cov = idx.mask_cov(rec)  # already max_regions-capped + downsampled
            o0 = int(mask_off[i])
            n = min(len(kws), int(mask_off[i + 1]) - o0)
            for k in range(n):
                mask_cov[o0 + k] = cov[k].astype(np.float16)
                mask_kw[o0 + k] = kw2idx.get(kws[k], -1)

    def pack_safe(i: int):
        try:
            pack_one(i)
            return None
        except Exception as e:  # record the failure; keep going
            return f"{i}: {e}"

    t1 = time.time()
    done = 0
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=nthreads) as ex:
        for err in ex.map(pack_safe, range(R), chunksize=2000):  # lazy, bounded memory
            if err is not None:
                errors.append(err)
            done += 1
            if done % 200_000 == 0:
                el = time.time() - t1
                print(f"[pack] {done}/{R}  {done / el:.0f} rec/s  elapsed {el / 60:.1f}m", flush=True)
    print(f"[pack] packed {R} records in {(time.time() - t1) / 60:.1f} min "
          f"({len(errors)} errors)", flush=True)
    if errors:
        print("[pack] first errors:", errors[:5], flush=True)

    # ---- write outputs ----
    print("[pack] writing arrays ...", flush=True)
    np.save(out / "emb.npy", emb)
    np.save(out / "flags.npy", flags)
    np.save(out / "mask_cov.npy", mask_cov)
    np.save(out / "mask_kw.npy", mask_kw)
    np.save(out / "mask_off.npy", mask_off)
    meta = dict(R=R, T=T, grid=grid, in_dim=in_dim, max_regions=max_regions,
                n_masked=int(sum(1 for r in idx.records if r.mask)),
                n_dense=int(flags[:, 0].sum()), n_cf=int(flags[:, 1].sum()),
                created=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[pack] DONE in {time.time() - t0:.0f}s -> {out}", flush=True)
    for name in ["emb.npy", "flags.npy", "mask_cov.npy", "mask_kw.npy", "mask_off.npy", "meta.json"]:
        p = out / name
        print(f"  {name:16s} {p.stat().st_size / 1e9:8.2f} GB", flush=True)


if __name__ == "__main__":
    main()
