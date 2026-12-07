"""
Prepare the image-segmentation evaluation datasets under BENCHMARK_ROOT/image-seg/.

Sources (downloaded into image-seg/downloads/):
  1. OVEarth-Bench   (earth-insights/OVEarth-Bench)
       images.zip + ground_truth.json  ->  OVEarth-Bench.parquet
  2. TerraMesh-Masks (ibm-esa-geospatial/TerraMesh-Masks, val split)
       val/BINARY_MASK/*.tar (masks)  +  ibm-esa-geospatial/TerraMesh val/S2RGB/*.tar (images)
                                             ->  TerraMesh-Masks.parquet

Parquet schema (same binary convention as the image-cap datasets):
  image    : binary  JPEG bytes, RGB, resized to <= MAX_SIDE
  mask     : binary  PNG bytes, single-channel binary, same H/W as image
  caption  : str     text prompt (category phrase / referring / reasoning query)
  negative : bool    True => target is NOT present; the model should not segment
  task     : str     open_vocabulary | referring | reasoning | terramesh
  category : str     canonical class name ("" for negative queries)
  query_id : str     source query id

Usage:
    python eval/prepare_seg_data.py
    python eval/prepare_seg_data.py --only ovezarth|terramesh
"""
import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

BENCHMARK_ROOT = Path(rf"/data/susanket/vlm/eval")
SEG_ROOT = BENCHMARK_ROOT / "image-seg"
DL_ROOT = SEG_ROOT / "downloads"

# store OVEarth images/masks at this max side (covers any CLIP input up to 728px,
# i.e. every DINOv2-compatible resolution)
OVEARTH_MAX_SIDE = 768
# drop nearly-empty masks (same heuristic as the TerraMesh-Masks loader)
MIN_FG_PIXELS = 40


# ==========================================
# OVEarth-Bench
# ==========================================

def _to_jpeg_bytes(img: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _to_mask_bytes(mask: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray((mask > 0).astype(np.uint8) * 255).save(buf, format="PNG")
    return buf.getvalue()


def prepare_ovearth(max_side: int = OVEARTH_MAX_SIDE) -> pd.DataFrame:
    from pycocotools import mask as cocomask

    gt_path = DL_ROOT / "ground_truth.json"
    if not gt_path.exists():
        raise FileNotFoundError(
            f"{gt_path} not found; download it from "
            "https://huggingface.co/datasets/earth-insights/OVEarth-Bench first")

    with open(gt_path) as f:
        gt = json.load(f)

    annotations = {a["id"]: a for a in gt["annotations"]}
    tasks = gt["tasks"]

    # group task queries by annotation id
    ov_pos = {}   # ann_id -> [phrase, ...]
    ov_neg = {}   # ann_id -> [phrase, ...]
    for t in tasks["open_vocabulary"]:
        if t["type"] == "positive":
            ov_pos.setdefault(t["ann_id"], []).append(t)
        else:
            ov_neg.setdefault(t["ann_id"], []).append(t)
    ref = {}
    for t in tasks["referring"]:
        ref.setdefault(t["ann_id"], []).append(t)
    rea = {}
    for t in tasks["reasoning"]:
        rea.setdefault(t["ann_id"], []).append(t)

    rows = []
    t0 = time.time()
    ann_ids = list(annotations)
    for n, ann_id in enumerate(ann_ids):
        ann = annotations[ann_id]
        img_path = SEG_ROOT / "OVEarth-Bench" / ann["image_path"]
        if not img_path.exists():
            raise FileNotFoundError(f"missing image for annotation {ann_id}: {img_path}")

        image = Image.open(img_path).convert("RGB")
        W, H = image.size
        scale = max_side / max(W, H)
        if scale < 1.0:
            image = image.resize((int(round(W * scale)), int(round(H * scale))),
                                 Image.BICUBIC)

        # decode the COCO RLE mask and resize with the exact same geometry
        m = cocomask.decode(ann["segmentation"]) > 0
        mw, mh = m.shape[1], m.shape[0]
        mimg = Image.fromarray(m.astype(np.uint8) * 255)
        if scale < 1.0:
            mimg = mimg.resize((int(round(mw * scale)), int(round(mh * scale))), Image.NEAREST)
        img_bytes = _to_jpeg_bytes(image)
        mask_bytes = _to_mask_bytes(np.asarray(mimg) > 127)
        category = ann["category_name"]

        for t in ov_pos.get(ann_id, []):
            rows.append((img_bytes, mask_bytes, t["phrase"], False,
                         "open_vocabulary", category, t["query_id"]))
        for t in ov_neg.get(ann_id, []):
            # negative query: no target present -> empty ground-truth mask
            rows.append((img_bytes, _to_mask_bytes(np.zeros_like(np.asarray(mimg) > 127)),
                         t["phrase"], True, "open_vocabulary", "", t["query_id"]))
        for t in ref.get(ann_id, []):
            rows.append((img_bytes, mask_bytes, t["query"], False,
                         "referring", category, t["query_id"]))
        for t in rea.get(ann_id, []):
            rows.append((img_bytes, mask_bytes, t["query"], False,
                         "reasoning", category, t["query_id"]))

        if n % 100 == 0:
            print(f"  OVEarth: {n}/{len(ann_ids)} annotations, {len(rows)} rows "
                  f"({time.time()-t0:.0f}s)", end="\r", flush=True)
    print()
    return pd.DataFrame(rows, columns=[
        "image", "mask", "caption", "negative", "task", "category", "query_id"])


# ==========================================
# TerraMesh-Masks (val BINARY_MASK + TerraMesh val S2RGB)
# ==========================================

def _load_s2rgb_image(zip_bytes: bytes) -> np.ndarray:
    import fsspec
    import zarr

    mapper = fsspec.filesystem(
        "zip", fo=io.BytesIO(zip_bytes), block_size=None).get_mapper("")
    root = zarr.open_group(mapper, mode="r", zarr_format=2)
    bands = root["bands"][...]
    arr = bands[0] if bands.ndim == 4 else bands
    arr = arr.transpose(1, 2, 0)
    # int16 reflectance scaled to uint8 (data range is already 0..~255)
    return np.clip(arr, 0, 255).astype(np.uint8)


def prepare_terramesh(min_fg: int = MIN_FG_PIXELS, max_shards: int = None) -> pd.DataFrame:
    import tarfile

    mask_dir = DL_ROOT / "tm_masks"
    s2rgb_dir = DL_ROOT / "tm_s2rgb"
    mask_tars = sorted(mask_dir.glob("majortom_shard_*.tar"))
    if max_shards is not None:
        mask_tars = mask_tars[:max_shards]
    if not mask_tars:
        raise FileNotFoundError(
            f"no BINARY_MASK shards found in {mask_dir}; download the val split of "
            "ibm-esa-geospatial/TerraMesh-Masks and ibm-esa-geospatial/TerraMesh first")

    rows = []
    for tar_path in mask_tars:
        with tarfile.open(tar_path) as tf:
            keys = [m.name[:-4] for m in tf.getmembers() if m.name.endswith(".npy")]
            for key in keys:
                try:
                    masks = np.load(io.BytesIO(tf.extractfile(key + ".npy").read()),
                                    allow_pickle=False)
                    caps = json.load(io.BytesIO(tf.extractfile(key + ".json").read()))
                except Exception as e:
                    print(f"  skipping {key}: {e}")
                    continue
                if masks.ndim != 3 or masks.shape[0] == 0:
                    continue
                H, W = masks.shape[1], masks.shape[2]

                s2rgb_tar = s2rgb_dir / (tar_path.stem + ".tar")
                with tarfile.open(s2rgb_tar) as tf2:
                    zinfo = tf2.getmember(key + ".zarr.zip")
                    img = _load_s2rgb_image(tf2.extractfile(zinfo).read())

                if img.shape[:2] != (H, W):
                    img = np.asarray(Image.fromarray(img).resize((W, H)))
                img_bytes = _to_jpeg_bytes(Image.fromarray(img))

                for i, entry in enumerate(caps):
                    mask = masks[i].astype(bool)
                    if mask.sum() < min_fg:
                        continue
                    info = entry.get("mask_info", {})
                    rows.append((
                        img_bytes,
                        _to_mask_bytes(mask),
                        info.get("class_label", ""),
                        False,
                        "terramesh",
                        info.get("class_label", ""),
                        info.get("mask_uid", key),
                    ))
        print(f"  TerraMesh: {tar_path.name} -> {len(rows)} rows total")
    return pd.DataFrame(rows, columns=[
        "image", "mask", "caption", "negative", "task", "category", "query_id"])


# ==========================================
# Main
# ==========================================

def _write_parquet(df: pd.DataFrame, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(
        df,
        schema=pa.schema([
            ("image", pa.binary()),
            ("mask", pa.binary()),
            ("caption", pa.string()),
            ("negative", pa.bool_()),
            ("task", pa.string()),
            ("category", pa.string()),
            ("query_id", pa.string()),
        ]))
    pq.write_table(table, str(out_path), compression="zstd")
    size_mb = out_path.stat().st_size / 1e6
    print(f"  wrote {out_path} ({len(df)} rows, {size_mb:.0f} MB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["ovearth", "terramesh", "both"], default="both")
    parser.add_argument("--max_terramesh_shards", type=int, default=None)
    args = parser.parse_args()

    SEG_ROOT.mkdir(parents=True, exist_ok=True)

    if args.only in ("ovearth", "both"):
        print("[OVEarth-Bench] building parquet ...")
        df = prepare_ovearth()
        _write_parquet(df, SEG_ROOT / "OVEarth-Bench.parquet")

    if args.only in ("terramesh", "both"):
        print("[TerraMesh-Masks] building parquet ...")
        df = prepare_terramesh(max_shards=args.max_terramesh_shards)
        _write_parquet(df, SEG_ROOT / "TerraMesh-Masks.parquet")


if __name__ == "__main__":
    main()
