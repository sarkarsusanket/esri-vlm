#!/usr/bin/env python3
"""Merge per-GPU feature shard stores into one canonical store (layout-agnostic).

Works for any store of the form:
    <dir>/shard_XXXX.npy     (N, D) rows
    <dir>/manifest.json      {name: [shard_id, ...]}   (first element is the shard id; the rest
                                                       - e.g. [offset] or [start, length] - is kept)
    <dir>/manifest.*.jsonl   optional per-block fragments (unioned into the manifest)

The script:
  * renumbers the source shards to continue the target's shard id sequence (mv, no copy)
  * remaps each source manifest entry's first element to the new shard id
  * validates that every entry resolves inside its shard (start + length <= rows where present)
  * atomically writes the merged manifest.json

Usage:
    python merge_store.py --target DIR --sources DIR1 DIR2 DIR3 [--delete]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path


def load_manifest(d: Path) -> dict:
    manifest: dict = {}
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
    existing = sorted(int(p.stem.split("_")[1]) for p in target.glob("shard_*.npy"))
    next_id = (max(existing) + 1) if existing else 0
    print(f"[merge] target: {len(manifest):,} entries, shards 0..{max(existing) if existing else -1}, "
          f"next id {next_id}")

    for src in a.sources:
        src = Path(src)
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
        remapped = {k: [old_to_new[v[0]]] + list(v[1:]) for k, v in sm.items()}
        overlap = set(remapped) & set(manifest)
        if overlap:
            raise SystemExit(f"[merge] {src.name}: {len(overlap)} names overlap the target manifest "
                             f"(e.g. {sorted(overlap)[:3]}) - aborting, nothing merged for this source")
        manifest.update(remapped)
        for frag in src.glob("manifest.*.jsonl"):
            frag.unlink()
        print(f"[merge] {src.name}: +{len(remapped):,} entries, shards {sids[0]}..{sids[-1]} -> "
              f"{old_to_new[sids[0]]}..{old_to_new[sids[-1]]}")

    # ---- validate every entry resolves in-range (handles 2- or 3-element values)
    rows_cache: dict[int, int] = {}
    bad = 0
    for k, v in manifest.items():
        sid, start = int(v[0]), int(v[1])
        length = int(v[2]) if len(v) > 2 else 1
        if sid not in rows_cache:
            rows_cache[sid] = shard_rows(target, sid)
        if start + length > rows_cache[sid]:
            bad += 1
            if bad <= 3:
                print(f"[merge] BAD entry {k}: {v} vs {rows_cache[sid]} rows in shard {sid}")
    if bad:
        raise SystemExit(f"[merge] {bad} bad entries - manifest NOT written")

    tmp = target / "manifest.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    os.replace(tmp, target / "manifest.json")
    print(f"[merge] DONE: {len(manifest):,} entries in {target / 'manifest.json'}, "
          f"shards 0..{max(rows_cache) if rows_cache else -1}, total shard rows "
          f"{sum(rows_cache.values()):,}")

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
