#!/usr/bin/env python3
"""Merge the per-GPU manifest fragments and verify the DINOv2-L shard store.

- Merges manifest_gpu0.json + manifest_gpu1.json into one manifest (file_name -> [shard, offset]).
- Verifies the shard files exist, count the total images, and spot-checks a few embeddings
  (shape (257,1024), fp16, finite, non-degenerate norm).

Usage: python merge_verify_dino_l.py --out_dir ... --manifests a.json b.json --merged manifest.json
"""
from __future__ import annotations
import os, json, argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="/data/susanket/vlm/datav2/image-l")
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--merged", default=None)
    ap.add_argument("--shard_size", type=int, default=100_000)
    a = ap.parse_args()
    a.merged = a.merged or f"{a.out_dir}/manifest.json"

    merged: dict[str, list[int]] = {}
    for mf in a.manifests:
        with open(mf) as fh:
            frag = json.load(fh)
        merged.update(frag)
        print(f"[merge] {os.path.basename(mf)}: {len(frag)} entries")
    with open(a.merged, "w") as fh:
        json.dump(merged, fh)
    print(f"[merge] merged manifest -> {a.merged}  ({len(merged)} entries, "
          f"{os.path.getsize(a.merged)/1e6:.0f} MB)")

    # ---- verify shards ----
    shards = sorted(f for f in os.listdir(a.out_dir) if f.startswith("shard_") and f.endswith(".npy"))
    print(f"[verify] {len(shards)} shard files")
    total = 0
    for sh in shards:
        p = f"{a.out_dir}/{sh}"
        arr = np.load(p, mmap_mode="r")
        total += arr.shape[0]
        print(f"  {sh}: {arr.shape} {arr.dtype}  {os.path.getsize(p)/1e9:.2f} GB")
        del arr
    print(f"[verify] TOTAL images in shards: {total:,}")

    # ---- spot-check a few embeddings via the manifest ----
    import random
    random.seed(0)
    sample = random.sample(list(merged.items()), 5)
    for name, (shard, off) in sample:
        arr = np.load(f"{a.out_dir}/shard_{shard:04d}.npy", mmap_mode="r")
        emb = np.asarray(arr[off])
        finite = bool(np.isfinite(emb).all())
        norm = float(np.linalg.norm(emb.reshape(-1).astype(np.float32)))
        print(f"  sample {name}: shard={shard} off={off} shape={emb.shape} "
              f"finite={finite} norm={norm:.1f}")

    ok = (total == len(merged))
    print(f"[verify] {'OK' if ok else 'MISMATCH'}: shards have {total:,} images, manifest has {len(merged):,} entries")


if __name__ == "__main__":
    main()
