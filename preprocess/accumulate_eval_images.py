#!/usr/bin/env python3
"""Accumulate every image under /data/ssarkar/vlm/eval/ into one datav1-style shard.

Sources:
  eval/image-class/<DS>/<class>/<image>.{tif,jpg,png}   label = <class> folder name
  eval/image-cap/{RSICD,RSITMD,UCM}.parquet             label = the caption column

Writes: <out_root>/image-14.parquet with the EXACT datav1 image schema:
  group_id, is_multi_group, zoom, release_id, year, tile_lat, tile_lon,
  file_name, image_bytes, cloud_pct, entropy

Non-tile metadata is set to sentinel values (zoom/release_id/year = -1,
tile_lat/tile_lon = 0.0, group_id = file_name, is_multi_group = False).
cloud_pct and entropy ARE computed with the same functions as the fetch scripts.

file_name convention (globally unique, filesystem safe):
  class datasets : <DS>_<class>_<stem>          e.g. CLRS_airport_airport_100_Level3_3.23m
  caption datasets: <DS>_<stem>                 e.g. RSICD_airport_348
"""
from __future__ import annotations

import argparse
import io
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

EVAL_ROOT = Path("/data/ssarkar/vlm/eval")
OUT_ROOT = Path("/data/ssarkar/vlm/datav1")
SHARD_ID = "14"

CLASS_DATASETS = ["CLRS", "NWPU_images", "Optimal31", "RSC11", "RSICB128", "RSSCN7", "WHU-RS19"]
CAP_DATASETS = ["RSICD", "RSITMD", "UCM"]
IMG_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize(s: str) -> str:
    return _SAFE.sub("_", s).strip("_")


# ---------------------------------------------------------------------------
# Cloud cover / entropy (identical to the fetch-images scripts)
# ---------------------------------------------------------------------------
def compute_image_entropy(img: Image.Image) -> float:
    try:
        gray_img = img.convert("L")
        histogram = gray_img.histogram()
        total_pixels = sum(histogram)
        entropy = 0.0
        for count in histogram:
            if count > 0:
                p = count / total_pixels
                entropy -= p * math.log2(p)
        return entropy
    except Exception:
        return 0.0


def compute_cloud_cover(img: Image.Image, brightness_thresh=200, sat_thresh=35) -> float:
    try:
        rgb = np.array(img.convert("RGB"), dtype=np.float32)
        R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        luminance = (R + G + B) / 3.0
        max_c = np.maximum(R, np.maximum(G, B))
        min_c = np.minimum(R, np.minimum(G, B))
        saturation = np.where(max_c == 0, 0, (max_c - min_c) / max_c) * 255.0
        cloud_mask = (luminance >= brightness_thresh) & (saturation <= sat_thresh)
        return float((np.sum(cloud_mask) / cloud_mask.size) * 100.0)
    except Exception:
        return 100.0


def analyze(raw: bytes) -> tuple[float, float]:
    """Returns (cloud_pct, entropy); both 0.0 on failure."""
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
        return compute_cloud_cover(img), compute_image_entropy(img)
    except Exception:
        return 0.0, 0.0


# ---------------------------------------------------------------------------
# Row collection
# ---------------------------------------------------------------------------
def iter_class_rows() -> list[dict]:
    rows = []
    for ds in CLASS_DATASETS:
        ds_dir = EVAL_ROOT / "image-class" / ds
        if not ds_dir.is_dir():
            print(f"WARNING: missing {ds_dir}")
            continue
        for cls_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            label = sanitize(cls_dir.name)
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
                    continue
                file_name = f"{ds}_{label}_{sanitize(Path(f.name).stem)}"
                rows.append({
                    "file_name": file_name,
                    "image_bytes": f.read_bytes(),
                    "label": label,
                    "source": f"{ds}/{label}",
                    "ext": f.suffix.lower(),
                })
    return rows


def iter_cap_rows() -> list[dict]:
    import pyarrow.parquet as _pq
    rows = []
    for ds in CAP_DATASETS:
        p = EVAL_ROOT / "image-cap" / f"{ds}.parquet"
        if not p.exists():
            print(f"WARNING: missing {p}")
            continue
        t = _pq.read_table(str(p), columns=["filename", "caption", "image"]).to_pandas()
        for fn, cap, img in zip(t["filename"], t["caption"], t["image"]):
            stem = Path(str(fn)).name  # strip any directory prefix
            stem = Path(stem).stem
            file_name = f"{ds}_{sanitize(stem)}"
            b = img["bytes"] if isinstance(img, dict) else img
            rows.append({
                "file_name": file_name,
                "image_bytes": bytes(b),
                "label": None,
                "caption": str(cap or ""),
                "source": ds,
                "ext": Path(str(fn)).suffix.lower() or ".img",
            })
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
SCHEMA = pa.schema([
    ("group_id", pa.string()),
    ("is_multi_group", pa.bool_()),
    ("zoom", pa.int32()),
    ("release_id", pa.int32()),
    ("year", pa.int32()),
    ("tile_lat", pa.float64()),
    ("tile_lon", pa.float64()),
    ("file_name", pa.string()),
    ("image_bytes", pa.binary()),
    ("cloud_pct", pa.float32()),
    ("entropy", pa.float32()),
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--shard-id", default=SHARD_ID)
    ap.add_argument("--workers", type=int, default=16, help="Threads for cloud/entropy analysis")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / f"image-{args.shard_id}.parquet"
    if out_path.exists():
        print(f"{out_path} already exists - deleting and rebuilding")
        out_path.unlink()

    print("Collecting class-dataset rows...")
    t0 = time.time()
    rows = iter_class_rows()
    print(f"  {len(rows):,} class images in {time.time()-t0:.0f}s")

    print("Collecting caption-dataset rows...")
    t0 = time.time()
    rows += iter_cap_rows()
    print(f"  {len(rows)-0:,} total rows in {time.time()-t0:.0f}s")

    # Disambiguate file_name collisions (e.g. "lakeshore(868).jpg" vs "lakeshore(868).tif"
    # both sanitize to the same stem): append the source extension, then a counter if needed.
    from collections import Counter
    counts = Counter(r["file_name"] for r in rows)
    seen_extra: dict[str, int] = {}
    for r in rows:
        base = r["file_name"]
        if counts[base] > 1:
            ext = r.get("ext", "img").lstrip(".")
            cand = f"{base}_{ext}"
            seen_extra[cand] = seen_extra.get(cand, 0) + 1
            if seen_extra[cand] > 1:
                cand = f"{cand}_{seen_extra[cand]}"
            print(f"  collision {base!r} -> {cand!r}")
            r["file_name"] = cand
    names = [r["file_name"] for r in rows]
    dups = len(names) - len(set(names))
    if dups:
        raise SystemExit(f"file_name collision: {dups} duplicates")
    print(f"Total: {len(rows):,} unique images")

    print(f"Computing cloud cover + entropy ({args.workers} threads)...")
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(lambda r: analyze(r["image_bytes"]), rows))
    for r, (cloud, ent) in zip(rows, results):
        r["cloud_pct"] = cloud
        r["entropy"] = ent
    print(f"  done in {time.time()-t0:.0f}s")

    table = pa.table({
        "group_id": [r["file_name"] for r in rows],
        "is_multi_group": [False] * len(rows),
        "zoom": [-1] * len(rows),
        "release_id": [-1] * len(rows),
        "year": [-1] * len(rows),
        "tile_lat": [0.0] * len(rows),
        "tile_lon": [0.0] * len(rows),
        "file_name": names,
        "image_bytes": [r["image_bytes"] for r in rows],
        "cloud_pct": pa.array([r["cloud_pct"] for r in rows], pa.float32()),
        "entropy": pa.array([r["entropy"] for r in rows], pa.float32()),
    }, schema=SCHEMA)

    pq.write_table(table, out_path, row_group_size=100_000)
    print(f"Wrote {out_path} ({len(rows):,} rows, {out_path.stat().st_size/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
