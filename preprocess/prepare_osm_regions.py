#!/usr/bin/env python3
"""Build per-region OSM polygon caches for the datav2 tile-mask pipeline.

For every sampling region (``datav2_sampling_poly.geojson``) this script:
  1. extracts the region box from the cleaned, sorted OSM PBF (``osmium extract``),
  2. assembles closed ways and multipolygon/massline relations into polygons
     (geometric closure: first/last node *location* equal - OSM buildings are often
     closed with two distinct node ids at the same spot, so id-equality is NOT enough),
  3. labels every polygon with a specific ``key=value`` category
     (e.g. ``leisure=pitch:sport=baseball``, ``landuse=farmland``, ``building=house``,
     ``water``), skipping untagged and tiny (<16 m^2 bbox) polygons,
  4. writes one self-contained cache file per region::

       <cache>/<region>.cache.pkl   {geoms, codes, labels, tree, bbox}
       <cache>/<region>.stats.json  {n_polygons, label counts, ...}

The cache is what ``generate_osm_masks.py`` loads: ``tree.query(tile_bbox)`` -> indices,
``codes[idx]`` -> label code, ``labels[code]`` -> label string.

Usage::

    python preprocess/prepare_osm_regions.py \
        --osm /data/susanket/vlm/osm/osm_datav2_clean.pbf \
        --geojson /data/susanket/vlm/datav2/datav2_sampling_poly.geojson \
        --cache /data/susanket/vlm/osm/region_cache
    python preprocess/prepare_osm_regions.py ... --regions ca_los_angeles_urban,eu_paris_urban
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time
from collections import Counter

import osmium
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon

# --------------------------------------------------------------------------- labels
PRIORITY = ("building", "building:part", "leisure", "aeroway", "amenity", "landuse",
            "landcover", "natural", "water", "waterway", "historic", "man_made", "place",
            "tourism", "shop", "office", "religion", "health", "military", "craft",
            "industrial", "highway", "railway", "barrier", "playground", "allotments",
            "cemetery", "emergency", "power")
_TRUTHY = ("yes", "1", "true")
# keys allowed in the fallback when nothing in PRIORITY matched (area-meaningful only;
# name/addr:*/operator/check_date/area/type/... are metadata and must not become labels)
FALLBACK_OK = {"barrier", "playground", "allotments", "cemetery", "emergency", "power",
               "industrial", "craft", "historic", "building:part"}


def _fmt(key, value, tags):
    if value in _TRUTHY:
        return key
    if key == "leisure" and tags.get("sport"):
        return f"{key}={value}:sport={str(tags['sport']).strip()}"
    return f"{key}={value}"


def make_label(tags: dict):
    """Specific key=value label for a polygon, e.g. leisure=pitch:sport=baseball.

    The first tag in PRIORITY wins, so a baseball field is ``leisure=pitch`` (plus its
    sport) rather than a vague bucket. Returns None when the polygon carries no
    area-meaningful tag at all.
    """
    for k in PRIORITY:
        v = tags.get(k)
        if v is None or str(v).strip() == "":
            continue
        if k == "building:part":
            return "building" if str(v).strip() in _TRUTHY else f"building={str(v).strip()}"
        return _fmt(k, str(v).strip(), tags)
    for k in sorted(tags):
        if k not in FALLBACK_OK:
            continue
        v = str(tags[k]).strip()
        if v == "":
            continue
        return _fmt(k, v, tags)
    return None


# ------------------------------------------------------------------------ geometry
def tile_bbox(x, y, z):
    lon_w = x * 360 / 2**z - 180
    lon_e = (x + 1) * 360 / 2**z - 180

    def lat(yv):
        n = math.pi * (1 - 2 * yv / 2**z)
        return math.degrees(math.atan(math.sinh(n)))

    lat_n = lat(y)
    lat_s = lat(y + 1)
    return (lon_w, min(lat_n, lat_s), lon_e, max(lat_n, lat_s))


class Collect(osmium.SimpleHandler):
    """One pass over a region extract: nodes, ways (refs+tags), relations (members+tags)."""

    def __init__(self):
        super().__init__()
        self.nodes = {}
        self.ways = {}
        self.relations = {}

    def node(self, o):
        self.nodes[o.id] = (o.location.lon, o.location.lat)

    def way(self, o):
        self.ways[o.id] = ([n.ref for n in o.nodes], dict(o.tags))

    def relation(self, o):
        self.relations[o.id] = ([(m.type, m.ref, m.role) for m in o.members], dict(o.tags))


def assemble(c: Collect, min_bbox_m2: float = 16.0):
    """Return list of (shapely polygon, tags). Relations first, then standalone closed ways."""
    nodes, ways, relations = c.nodes, c.ways, c.relations

    def ring(wid):
        return [nodes[n] for n in ways[wid][0]]

    def is_closed(wid):
        ids = ways[wid][0]
        if len(ids) < 4:
            return False
        return nodes.get(ids[0]) is not None and nodes[ids[0]] == nodes.get(ids[-1])

    def big_enough(geom):
        b = geom.bounds
        dlon, dlat = b[2] - b[0], b[3] - b[1]
        lat = (b[1] + b[3]) / 2
        w_m = dlon * 111320.0 * math.cos(math.radians(lat))
        h_m = dlat * 110574.0
        return w_m * h_m >= min_bbox_m2

    out = []
    used = set()

    for rid, (members, rtags) in relations.items():
        if rtags.get("type") not in ("multipolygon", "massline"):
            continue
        outers = [w for t, w, role in members
                  if t == "way" and role == "outer" and w in ways and is_closed(w)]
        inners = [w for t, w, role in members
                  if t == "way" and role == "inner" and w in ways and is_closed(w)]
        if not outers:
            continue
        main = max(outers, key=lambda w: abs(_signed_area(ring(w))))
        holes = [ring(w) for w in inners]
        poly = Polygon(ring(main), holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or not big_enough(poly):
            continue
        tags = {k: v for k, v in rtags.items() if k != "type"}
        if not tags:
            tags = dict(ways[main][1])
        used.update(outers)
        used.update(inners)
        out.append((poly, tags))

    for wid, (ids, wtags) in ways.items():
        if wid in used or not is_closed(wid):
            continue
        poly = Polygon(ring(wid))
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or not big_enough(poly):
            continue
        out.append((poly, wtags))

    return out


def _signed_area(ring):
    a = 0.0
    for i in range(len(ring) - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        a += x1 * y2 - x2 * y1
    return a * 0.5


# --------------------------------------------------------------------------- regions
def load_regions(geojson_path):
    feats = json.load(open(geojson_path))["features"]
    regions = []
    for i, f in enumerate(feats):
        rid = f["properties"].get("id") or f"reg{i:02d}"
        c = f["geometry"]["coordinates"][0]
        lons = [p[0] for p in c]
        lats = [p[1] for p in c]
        regions.append((rid, (min(lons), min(lats), max(lons), max(lats))))
    return regions


def region_of(lon, lat, regions):
    for rid, (x0, y0, x1, y1) in regions:
        if x0 <= lon <= x1 and y0 <= lat <= y1:
            return rid
    return None


# ----------------------------------------------------------------------------- main
def build_region(rid, bbox, boxes_dir, cache_dir):
    box_pbf = os.path.join(boxes_dir, f"{rid}.pbf")
    cache_path = os.path.join(cache_dir, f"{rid}.cache.pkl")
    stats_path = os.path.join(cache_dir, f"{rid}.stats.json")
    if os.path.exists(cache_path) and os.path.exists(stats_path):
        print(f"[{rid}] cache exists, skipping", flush=True)
        return None

    t0 = time.time()
    if not (os.path.exists(box_pbf) and os.path.getsize(box_pbf) > 200):
        print(f"[{rid}] extracting box {bbox} ...", flush=True)
        subprocess.run(["osmium", "extract", "--bbox", ",".join(str(v) for v in bbox),
                        BOX_SOURCE, "-o", box_pbf, "-O"], check=True)

    h = Collect()
    h.apply_file(box_pbf)
    polys = assemble(h)

    label_counts = Counter()
    geoms, codes = [], []
    code_of = {}         # label -> code
    labels = []          # code -> label
    for poly, tags in polys:
        lab = make_label(tags)
        if lab is None:
            continue
        code = code_of.get(lab)
        if code is None:
            code = len(labels)
            code_of[lab] = code
            labels.append(lab)
        geoms.append(poly)
        codes.append(code)
        label_counts[lab] += 1

    del h, polys
    import numpy as np
    if not geoms:
        # write an EMPTY cache so generate_osm_masks.py can still emit (correct) empty
        # rows for this region instead of skipping it forever
        print(f"[{rid}] NO labeled polygons (region may be unmapped)", flush=True)
    tree = STRtree(geoms)
    payload = {"geoms": geoms, "codes": np.asarray(codes, dtype=np.int32),
               "labels": labels, "tree": tree, "bbox": bbox}
    tmp = cache_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    os.replace(tmp, cache_path)

    stats = {"n_polygons": len(geoms), "n_labels": len(labels),
             "top_labels": label_counts.most_common(25), "cache_mb": os.path.getsize(cache_path) // 1e6}
    json.dump(stats, open(stats_path, "w"), indent=1)
    print(f"[{rid}] {len(geoms)} polys, {len(labels)} labels, "
          f"{os.path.getsize(cache_path)//1e6} MB, {time.time()-t0:.0f}s "
          f"top: {label_counts.most_common(5)}", flush=True)
    return stats


BOX_SOURCE = None


def main():
    global BOX_SOURCE
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osm", default="/data/susanket/vlm/osm/osm_datav2_clean.pbf")
    ap.add_argument("--geojson", default="/data/susanket/vlm/datav2/datav2_sampling_poly.geojson")
    ap.add_argument("--cache", default="/data/susanket/vlm/osm/region_cache")
    ap.add_argument("--boxes", default=None,
                    help="Directory of pre-extracted region boxes (default: <cache>/boxes).")
    ap.add_argument("--regions", default=None, help="Comma list of region ids (default: all).")
    a = ap.parse_args()

    os.makedirs(a.cache, exist_ok=True)
    boxes_dir = a.boxes or os.path.join(a.cache, "boxes")
    os.makedirs(boxes_dir, exist_ok=True)
    # keep extracted boxes next to the cache for the next run
    for p in sorted(__import__("glob").glob("/tmp/opencode/boxes/*.pbf")):
        dst = os.path.join(boxes_dir, os.path.basename(p))
        if not os.path.exists(dst):
            __import__("shutil").copy2(p, dst)

    BOX_SOURCE = a.osm
    regions = load_regions(a.geojson)
    if a.regions:
        want = {r.strip() for r in a.regions.split(",") if r.strip()}
        regions = [r for r in regions if r[0] in want]
    print(f"{len(regions)} regions", flush=True)
    for rid, bbox in regions:
        build_region(rid, bbox, boxes_dir, a.cache)
    print("All region caches ready ->", a.cache, flush=True)


if __name__ == "__main__":
    main()
