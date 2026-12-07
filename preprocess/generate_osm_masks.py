#!/usr/bin/env python3
"""Generate OSM polygon masks + labels for every image of a datav2 shard.

For each image (one Web-Mercator tile at zoom 17/18, 256x256 px) this finds the OSM
polygons whose outline touches the tile, rasterises them into per-category boolean
masks and writes the same layout as ``masks/`` so the training pipeline can consume
them unchanged (``ShardIndex(..., mask_subdir="osm")``)::

    <data-dir>/osm/mask-XX.csv        file_name,key_elements   (key_elements = label list,
                                                          same order as the mask channels)
    <data-dir>/osm/mask-XX/<name>.npy (K, H, W) bool, K == len(labels)

Labels are specific OSM categories (key=value), e.g. ``leisure=pitch:sport=baseball``,
``landuse=farmland``, ``building=house``, ``water`` - see ``prepare_osm_regions.py``.
Tiles with no polygons get an empty label row (``[]``), matching the SAM masks
convention.

Only rows of a given image ``year`` are processed (default 2026 = the latest imagery).
No image bytes are read at all - the tile geometry comes from the file_name
``<release>_<zoom>_<x>_<y>`` and the OSM comes from the prebuilt region caches
(``prepare_osm_regions.py``).

Usage::

    python preprocess/generate_osm_masks.py
    python preprocess/generate_osm_masks.py --shards 01 --limit 200 --procs 8
    python preprocess/generate_osm_masks.py --year 2026 --mask-size 256
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from multiprocessing import get_context

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from shapely.geometry import box as shapely_box

DEFAULT_DATA_DIR = "/data/susanket/vlm/datav2"
DEFAULT_CACHE = "/data/susanket/vlm/osm/region_cache"
CHUNK = 1024


# --------------------------------------------------------------------------- geo
def tile_fields(file_name):
    """file_name '<release>_<zoom>_<x>_<y>' -> (x, y, zoom)."""
    _, z, x, y = (int(v) for v in file_name.split("_"))
    return x, y, z


def tile_bbox(x, y, z):
    lon_w = x * 360 / 2**z - 180
    lon_e = (x + 1) * 360 / 2**z - 180

    def lat(yv):
        n = math.pi * (1 - 2 * yv / 2**z)
        return math.degrees(math.atan(math.sinh(n)))

    lat_n = lat(y)
    lat_s = lat(y + 1)
    return lon_w, min(lat_n, lat_s), lon_e, max(lat_n, lat_s)


def load_region_boxes(geojson):
    feats = json.load(open(geojson))["features"]
    out = []
    for i, f in enumerate(feats):
        rid = f["properties"].get("id") or f"reg{i:02d}"
        c = f["geometry"]["coordinates"][0]
        lons = [p[0] for p in c]
        lats = [p[1] for p in c]
        out.append((rid, min(lons), min(lats), max(lons), max(lats)))
    return out


def region_for(lon, lat, boxes):
    for rid, x0, y0, x1, y1 in boxes:
        if x0 <= lon <= x1 and y0 <= lat <= y1:
            return rid
    return None


# ------------------------------------------------------------------------ scanning
def scan_shard(image_path, year, boxes):
    """Rows of the shard with the wanted year -> {region: [(file_name, x, y, z), ...]}."""
    pf = pq.ParquetFile(image_path)
    cols = pf.schema_arrow.names
    if "file_name" not in cols or "year" not in cols:
        return {}
    per_region = {}
    n_total = n_year = n_in = 0
    for rb in pf.iter_batches(batch_size=65536, columns=["file_name", "year"]):
        names = rb.column(0).to_pylist()
        years = rb.column(1).to_pylist()
        n_total += len(names)
        for name, yr in zip(names, years):
            if yr != year:
                continue
            n_year += 1
            try:
                x, y, z = tile_fields(str(name))
            except ValueError:
                continue
            lon = (x + 0.5) * 360 / 2**z - 180

            def latc(yv):
                n = math.pi * (1 - 2 * (yv + 0.5) / 2**z)
                return math.degrees(math.atan(math.sinh(n)))
            lat = latc(y)
            rid = region_for(lon, lat, boxes)
            if rid is None:
                per_region.setdefault(None, []).append((str(name), x, y, z))
            else:
                per_region.setdefault(rid, []).append((str(name), x, y, z))
                n_in += 1
    print(f"  {os.path.basename(image_path)}: {n_total} rows, {n_year} year-{year}, "
          f"{n_in} inside a sampling region", flush=True)
    return per_region


# ---------------------------------------------------------------------- rendering
def rasterize(geoms_sel, codes, labels, bbox, size):
    """Rasterise the selected polygons into (K, size, size) bool + ordered labels.

    geoms_sel: list of shapely polygons (already tile-relevant), codes/labels aligned.
    Order of the output channels = descending pixel count, ties by label.
    """
    lon_w, lat_s, lon_e, lat_n = bbox
    R = 6378137.0

    def merc_x(lon):
        return R * math.radians(lon)

    def merc_y(lat):
        return R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

    # precompute the linear maps: pixel = (merc - edge) * scale
    mw_w, mw_e = merc_x(lon_w), merc_x(lon_e)
    mn_n, mn_s = merc_y(lat_n), merc_y(lat_s)
    sx = size / (mw_e - mw_w)
    sy = size / (mn_n - mn_s)

    def px(lon, lat):
        return (merc_x(lon) - mw_w) * sx, (mn_n - merc_y(lat)) * sy

    img = Image.new("I", (size, size), 0)
    dr = ImageDraw.Draw(img)

    def ring_lists(geom):
        """[exterior_coords, *hole_coords] for a Polygon or MultiPolygon."""
        if geom.geom_type == "Polygon":
            out = [list(geom.exterior.coords)]
            out.extend(list(r.coords) for r in geom.interiors)
            return out
        out = []
        for g in geom.geoms:
            out.append(list(g.exterior.coords))
            out.extend(list(r.coords) for r in g.interiors)
        return out

    order = sorted(range(len(geoms_sel)), key=lambda i: -geoms_sel[i].area)
    for i in order:
        code = int(codes[i]) + 1
        rs = ring_lists(geoms_sel[i])
        dr.polygon([(px(a, b)) for a, b in rs[0]], fill=code)
        for h in rs[1:]:
            dr.polygon([(px(a, b)) for a, b in h], fill=0)

    ids = np.asarray(img, dtype=np.int32)
    present = sorted(set(int(v) for v in np.unique(ids)) - {0})
    if not present:
        return None, []
    counts = {c: int((ids == c).sum()) for c in present}
    present.sort(key=lambda c: (-counts[c], labels[c - 1]))
    masks = np.stack([(ids == c).astype(bool) for c in present])  # (K, H, W)
    out_labels = [labels[c - 1] for c in present]
    return masks, out_labels


# --------------------------------------------------------------------------- worker
class RegionCache:
    """Memo of loaded region payloads. RAM here is ~1 TB, so load each region
    once and keep it (evicting a 150 MB-2 GB pickle costs seconds per hit)."""

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.data = {}

    def get(self, rid):
        if rid in self.data:
            return self.data[rid]
        path = os.path.join(self.cache_dir, f"{rid}.cache.pkl")
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.data[rid] = payload
        return payload


def worker(rank, tasks, args, done):
    import gc
    cache = RegionCache(args.cache)
    out_root = args.out_dir
    os.makedirs(out_root, exist_ok=True)
    log_fh = open(os.path.join(out_root, f"worker-{rank}.log"), "a")

    def log(msg):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    try:
        _worker_loop(rank, tasks, args, done, cache, log)
    finally:
        log_fh.close()


def _worker_loop(rank, tasks, args, done, cache, log):
    import gc
    out_root = args.out_dir

    for task in tasks:
        shard, rid, tiles = task
        mask_dir = os.path.join(out_root, f"mask-{shard}")
        os.makedirs(mask_dir, exist_ok=True)
        part_csv = os.path.join(out_root, f"mask-{shard}.csv.part{rank}")

        if rid is None:
            # outside every sampling region: nothing to mask, but record the row so the
            # shard is complete and resume skips it
            with open(part_csv, "a", newline="") as f:
                w = csv.writer(f)
                for fn, *_ in tiles:
                    if fn not in done:
                        w.writerow([fn, "[]"])
                        done.add(fn)
            continue

        payload = cache.get(rid)
        if payload is None:
            # cache missing: SKIP these tiles (no row written) so a later run, once the
            # cache exists, still processes them. Writing "[]" here would mark them done
            # forever with an empty mask.
            log(f"[w{rank}] no cache for region {rid}; skipping {len(tiles)} tile(s)")
            continue

        tree, codes, labels = payload["tree"], payload["codes"], payload["labels"]
        with open(part_csv, "a", newline="") as f:
            w = csv.writer(f)
            for t0 in range(0, len(tiles), 256):
                for fn, x, y, z in tiles[t0:t0 + 256]:
                    if fn in done:
                        continue
                    bbox = tile_bbox(x, y, z)
                    idx = tree.query(shapely_box(*bbox))
                    if len(idx) == 0:
                        w.writerow([fn, "[]"])
                        done.add(fn)
                        continue
                    geoms_sel = [payload["geoms"][i] for i in idx]
                    codes_sel = codes[idx]
                    masks, out_labels = rasterize(geoms_sel, codes_sel, labels, bbox,
                                                  args.mask_size)
                    if masks is None:
                        w.writerow([fn, "[]"])
                    else:
                        stem = os.path.splitext(fn)[0]
                        tmp = os.path.join(mask_dir, f".{stem}.npy.tmp{rank}")
                        with open(tmp, "wb") as f:
                            np.save(f, masks)   # file handle: np.save won't append .npy
                        os.replace(tmp, os.path.join(mask_dir, f"{stem}.npy"))
                        w.writerow([fn, repr(out_labels)])
                    done.add(fn)
        gc.collect()
    log(f"[w{rank}] finished {len(tasks)} task(s)")


def merge_parts(out_root, shard):
    base = os.path.join(out_root, f"mask-{shard}.csv")
    parts = sorted(
        os.path.join(out_root, name)
        for name in os.listdir(out_root)
        if name.startswith(f"mask-{shard}.csv.part")
        and os.path.isfile(os.path.join(out_root, name)))
    rows = {}
    if os.path.exists(base):
        with open(base, newline="") as f:
            for r in csv.reader(f):
                if r and r[0] != "file_name":
                    rows[r[0]] = r
    for p in parts:
        with open(p, newline="") as f:
            for r in csv.reader(f):
                if r and r[0] != "file_name":
                    rows[r[0]] = r
    tmp = base + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "key_elements"])
        for k in sorted(rows):
            w.writerow([k, rows[k][1] if len(rows[k]) > 1 else "[]"])
    os.replace(tmp, base)
    for p in parts:
        os.remove(p)
    return len(rows)


def load_done(out_root, shards):
    done = set()
    for shard in shards:
        for fname in os.listdir(out_root) if os.path.isdir(out_root) else []:
            if fname.startswith(f"mask-{shard}.csv"):
                with open(os.path.join(out_root, fname), newline="") as f:
                    for r in csv.reader(f):
                        if r and r[0] != "file_name":
                            done.add(r[0])
    return done


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--geojson",
                    default=os.path.join(DEFAULT_DATA_DIR, "datav2_sampling_poly.geojson"))
    ap.add_argument("--out-dir", default=None, help="default: <data-dir>/osm")
    ap.add_argument("--shards", default=None, help="comma list, e.g. 01,02 (default: all)")
    ap.add_argument("--year", type=int, default=2026,
                    help="only rows with this image year (default: 2026 = latest)")
    ap.add_argument("--mask-size", type=int, default=256)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="cap tiles per shard (0 = off)")
    a = ap.parse_args()

    out_root = os.path.abspath(a.out_dir or os.path.join(a.data_dir, "osm"))
    a.out_dir = out_root
    os.makedirs(out_root, exist_ok=True)

    import glob
    image_paths = sorted(glob.glob(os.path.join(a.data_dir, "image-*.parquet")))
    if a.shards:
        want = {s.strip() for s in a.shards.split(",")}
        image_paths = [p for p in image_paths
                       if os.path.basename(p)[len("image-"):-len(".parquet")] in want]
    if not image_paths:
        raise SystemExit(f"no image-*.parquet found in {a.data_dir}")

    boxes = load_region_boxes(a.geojson)
    shards = []
    all_tasks = []
    for path in image_paths:
        shard = os.path.basename(path)[len("image-"):-len(".parquet")]
        shards.append(shard)
        print(f"scanning {shard} ...", flush=True)
        per_region = scan_shard(path, a.year, boxes)
        if a.limit:
            capped, left = {}, a.limit
            for rid, tiles in per_region.items():
                if left <= 0:
                    break
                capped[rid] = tiles[:left]
                left -= len(tiles)
            per_region = capped
        for rid, tiles in per_region.items():
            if not tiles:
                continue
            for i in range(0, len(tiles), CHUNK):
                all_tasks.append((shard, rid, tiles[i:i + CHUNK]))
        del per_region

    if not all_tasks:
        print("no tiles to process", flush=True)
        return

    done = load_done(out_root, shards)
    n_tasks = len(all_tasks)
    n_tiles = sum(len(t[2]) for t in all_tasks)
    print(f"{n_tiles} tiles in {n_tasks} tasks; {len(done)} already done; "
          f"{a.procs} workers", flush=True)

    ctx = get_context("spawn")
    procs = []
    # contiguous blocks (tasks are grouped by region) so each worker reuses its
    # loaded region caches instead of re-loading pickles every task
    chunk = math.ceil(n_tasks / a.procs)
    for rank in range(a.procs):
        mine = all_tasks[rank * chunk:(rank + 1) * chunk]
        if not mine:
            continue
        p = ctx.Process(target=worker, args=(rank, mine, a, done))
        procs.append(p)
    t0 = time.time()
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    for p in procs:
        if p.exitcode != 0:
            raise SystemExit(f"worker exited {p.exitcode}; see {out_root}/worker-*.log")

    summary = {"year": a.year, "tiles": n_tiles, "shards": {}}
    for shard in shards:
        n = merge_parts(out_root, shard)
        n_npy = len([f for f in os.listdir(os.path.join(out_root, f"mask-{shard}"))
                     if f.endswith(".npy")]) if os.path.isdir(os.path.join(out_root, f"mask-{shard}")) else 0
        summary["shards"][shard] = {"rows": n, "masks": n_npy}
    summary["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(out_root, "summary.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
