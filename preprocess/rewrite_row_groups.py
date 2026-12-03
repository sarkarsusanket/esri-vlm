"""Rewrite image-xx.parquet files with small row groups for fast random access.

The original layout has ~3.7k-15k rows per row group (54-217 MB each). ShardIndex reads
one image row at a time and re-reads a whole row group on every cache miss, so the
dataloader spends most of its time pulling 100+ MB chunks for a single ~15 KB image.
That is the dominant cost of the LAION (live pixels) runs.

This script re-writes every image-*.parquet with --row-group rows/group (default 256,
~3-5 MB per group) while preserving the global row order, schema and compression, so
ShardIndex row indices stay valid. It streams row group by row group, so it works on
shards of any size.

Usage:
    # report only (no writes)
    python preprocess/rewrite_row_groups.py /data/susanket/vlm/images3 --check

    # rewrite one shard to a new location (safe test)
    python preprocess/rewrite_row_groups.py /data/susanket/vlm/images3 --shards 00 --out-dir /tmp/rg

    # rewrite in place (original kept as image-xx.parquet.bak unless --no-backup)
    python preprocess/rewrite_row_groups.py /data/susanket/vlm/images3 --row-group 256

    # run several in parallel, one process per shard (or shard range)
    python preprocess/rewrite_row_groups.py /data/susanket/vlm/images3 --shards 00 01 02 03
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq


def describe(pf: pq.ParquetFile) -> str:
    sizes = [pf.metadata.row_group(i).total_byte_size for i in range(pf.num_row_groups)]
    rows = [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)]
    if not sizes:
        return "empty"
    return (f"{pf.num_row_groups} groups, {sum(rows):,} rows | "
            f"group size {min(rows):,}-{max(rows):,} rows, "
            f"{min(sizes)/1e6:.0f}-{max(sizes)/1e6:.0f} MB "
            f"(mean {sum(sizes)/len(sizes)/1e6:.0f} MB)")


def rewrite(src: Path, dst: Path, row_group: int, backup: bool) -> None:
    pf = pq.ParquetFile(src)
    n = pf.num_row_groups
    compression = pf.metadata.row_group(0).column(0).compression
    t0 = time.perf_counter()
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with pq.ParquetWriter(tmp, pf.schema_arrow, compression=compression) as w:
        for rg in range(n):
            table = pf.read_row_group(rg)          # one 54-217 MB chunk at a time
            for start in range(0, table.num_rows, row_group):
                w.write_table(table.slice(start, row_group))
    if backup and src.exists() and dst == src:
        shutil.move(str(src), str(src) + ".bak")
    tmp.replace(dst)
    dt = time.perf_counter() - t0
    total = sum(pf.metadata.row_group(i).num_rows for i in range(n))
    print(f"{src.name}: {n} old groups ({total:,} rows) -> {describe(pq.ParquetFile(dst))} "
          f"in {dt:.0f}s ({src.stat().st_size/1e9:.1f} GB at {src.stat().st_size/dt/1e9:.1f} GB/s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--row-group", type=int, default=256,
                    help="rows per new row group (default 256, ~3-5 MB)")
    ap.add_argument("--shards", nargs="*", default=None, help="shard ids to process (default: all)")
    ap.add_argument("--kinds", nargs="*", default=["image"],
                    choices=["image", "caption"],
                    help="which parquet files to process: image-*.parquet and/or caption-*.parquet")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write to this directory instead of in place (test mode)")
    ap.add_argument("--no-backup", action="store_true",
                    help="in-place mode: delete the original instead of keeping <file>.bak")
    ap.add_argument("--check", action="store_true", help="only report current row-group layout")
    args = ap.parse_args()

    files = []
    for kind in args.kinds:
        files += sorted(args.data_dir.glob(f"{kind}-*.parquet"))
    if not files:
        sys.exit(f"no {'/'.join(args.kinds)}-*.parquet in {args.data_dir}")
    if args.shards:
        keep = set()
        for kind in args.kinds:
            keep |= {f"{kind}-{s.zfill(2)}.parquet" for s in args.shards} | {f"{kind}-{s}.parquet" for s in args.shards}
        files = [f for f in files if f.name in keep]
        if not files:
            sys.exit(f"no {'/'.join(args.kinds)}-*.parquet matching shards {args.shards} in {args.data_dir}")

    for f in files:
        pf = pq.ParquetFile(f)
        print(f"{f.name}: {describe(pf)}")
        if args.check:
            continue
        dst = (args.out_dir / f.name) if args.out_dir else f
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        rewrite(f, dst, args.row_group, backup=not args.no_backup)


if __name__ == "__main__":
    main()
