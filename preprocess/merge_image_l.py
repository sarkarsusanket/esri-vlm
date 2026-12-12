#!/usr/bin/env python3
"""Merge per-GPU image shard stores into the canonical image-l/ store.

Each parallel precompute process wrote its own <dir>/shard_XXXX.npy + manifest.json
(blocks are disjoint, so name sets are disjoint). This script:
  * renumbers the source shards to continue the target's shard id sequence (mv, no copy)
  * remaps the source manifest entries to the new shard ids
  * atomically writes the merged <target>/manifest.json
  * validates that every manifest entry resolves to an in-range row of an existing shard

Usage:
    python merge_image_l.py \
        --target /data/ssarkar/vlm/datav0/image-l \
        --sources /data/ssarkar/vlm/datav0/image-l-gpu2 /data/ssarkar/vlm/datav0/image-l-gpu4 \
                  /data/ssarkar/vlm/datav0/image-l-gpu7
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path


def load_manifest(d: Path) -> dict[str, list[int]]:
    manifest: dict[str, list[int]] = {}
    main = d / "manifest.json"
    if main.is_file():
        with open(main, encoding="utf-8") as f:
            manifest.update(json.load(f))
    for frag in sorted(d.glob("manifest.*.jsonl")):
        with open(frag, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    k, v = next(iter(json.loads(line).items()))
                    manifest[k] = v
    return manifest


def shard_rows(d: Path, sid: int) -> int:
    p = d / f"shard_{sid:04d}.npy"
    with open(p, "rb") as f:
        f.seek(6)
        ver = f.read(1)
        hlen = int.from_bytes(f.read(2 if ver == b"\x01" else 4), "big")
        raw = f.read(hlen).decode("latin1")
        # npy header = python dict literal + padding (nul or spaces); parse just the dict
        header = ast.literal_eval(raw[raw.index("{"):raw.rindex("}") + 1])
    return int(header["shape"][0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--delete", action="store_true", help="remove source dirs after a clean merge")
    a = ap.parse_args()

    target = Path(a.target)
    manifest = load_manifest(target)
    existing_shards = sorted(int(p.stem.split("_")[1]) for p in target.glob("shard_*.npy"))
    next_id = (max(existing_shards) + 1) if existing_shards else 0
    print(f"[merge] target: {len(manifest):,} entries, shards 0..{max(existing_shards) if existing_shards else -1}, "
          f"next id {next_id}")

    for src in a.sources:
        src = Path(src)
        if not (src / "manifest.json").is_file() and not list(src.glob("manifest.*.jsonl")):
            print(f"[merge] {src.name}: no manifest, skipping")
            continue
        sm = load_manifest(src)
        sids = sorted(int(p.stem.split("_")[1]) for p in src.glob("shard_*.npy"))
        if not sids or not sm:
            print(f"[merge] {src.name}: empty, skipping")
            continue
        old_to_new = {}
        for sid in sids:
            old_to_new[sid] = next_id
            os.replace(src / f"shard_{sid:04d}.npy", target / f"shard_{next_id:04d}.npy")
            next_id += 1
        remapped = {k: [old_to_new[v[0]], v[1]] for k, v in sm.items()}
        overlap = set(remapped) & set(manifest)
        if overlap:
            raise SystemExit(f"[merge] {src.name}: {len(overlap)} names overlap the target manifest "
                             f"(e.g. {sorted(overlap)[:3]}) — aborting, nothing merged for this source")
        manifest.update(remapped)
        # drop the source's per-block fragments (they are now in manifest.json)
        for frag in src.glob("manifest.*.jsonl"):
            frag.unlink()
        print(f"[merge] {src.name}: +{len(remapped):,} entries, shards {sids[0]}..{sids[-1]} -> "
              f"{old_to_new[sids[0]]}..{old_to_new[sids[-1]]}")

    # ---- validate every entry resolves in-range
    rows_by_shard: dict[int, int] = {}
    bad = 0
    for k, (sid, off) in manifest.items():
        if sid not in rows_by_shard:
            rows_by_shard[sid] = shard_rows(target, sid)
        if off >= rows_by_shard[sid]:
            bad += 1
            if bad <= 3:
                print(f"[merge] BAD entry {k}: {sid}/{off} >= {rows_by_shard[sid]} rows")
    if bad:
        raise SystemExit(f"[merge] {bad} bad entries — manifest NOT written")

    tmp = target / "manifest.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    os.replace(tmp, target / "manifest.json")
    print(f"[merge] DONE: {len(manifest):,} entries in {target/'manifest.json'}, "
          f"shards 0..{max(rows_by_shard) if rows_by_shard else -1}")

    if a.delete:
        for src in a.sources:
            src = Path(src)
            if src.is_dir():
                leftovers = list(src.iterdir())
                if leftovers:
                    print(f"[merge] {src.name}: NOT deleted, leftovers: "
                          f"{[p.name for p in leftovers][:5]}")
                else:
                    src.rmdir()
                    print(f"[merge] removed {src}")


if __name__ == "__main__":
    main()
