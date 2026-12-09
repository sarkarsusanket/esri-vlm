"""Stage 0: build candidate before/after change pairs from the datav2 corpus.

Key: the corpus only STORES tiles that survived the cloud/entropy filter, so we must
pair only years whose tiles actually exist. Steps:
  1) read the set of available file_names (from image-*.parquet, file_name column only).
  2) read map.parquet; a valid pair = same (zoom,x,y) with >=2 AVAILABLE distinct years.
  3) one pair per location (largest available span, min->max year).
  4) randomly sample --n locations (seeded).

Output:
  OUT/available_tiles.txt   (one file_name per line)
  OUT/candidate_pairs.jsonl
    {pair_id, group_id, zoom, x, y, before_year, after_year, before_file, after_file, lat, lon}
"""
import argparse, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import CORPUS, OUT
import pyarrow.parquet as pq
import collections

def available_tiles():
    p = OUT / "available_tiles.txt"
    if p.exists():
        return set(p.read_text().split())
    avail = set()
    for pf_path in sorted(CORPUS.glob("image-0*.parquet")):
        pf = pq.ParquetFile(str(pf_path))
        for rb in pf.iter_batches(batch_size=500000, columns=["file_name"]):
            avail.update(rb.column("file_name").to_pylist())
    p.write_text("\n".join(sorted(avail)))
    print(f"available tiles: {len(avail):,} -> {p}", flush=True)
    return avail

def build(n, seed, id_offset=0, exclude_groups=None):
    if exclude_groups is None:
        exclude_groups = set()
    avail = available_tiles()
    f = pq.ParquetFile(str(CORPUS / "map.parquet"))
    g = f.read(columns=["group_id", "year", "file_name", "zoom", "centroid_lat", "centroid_lon"])
    gid = g["group_id"].to_pylist(); yr = g["year"].to_pylist(); fn = g["file_name"].to_pylist()
    z = g["zoom"].to_pylist(); lat = g["centroid_lat"].to_pylist(); lon = g["centroid_lon"].to_pylist()

    loc = collections.defaultdict(lambda: collections.defaultdict(dict))
    meta = {}
    for i in range(len(gid)):
        if gid[i] in exclude_groups:
            continue
        if fn[i] not in avail:
            continue
        p = fn[i].split("_")
        loc[gid[i]][(z[i], p[2], p[3])][yr[i]] = fn[i]
        meta[gid[i]] = (lat[i], lon[i])

    cands = []
    for gid_, tiles in loc.items():
        best = None
        for key, years in tiles.items():
            if len(years) < 2:
                continue
            ys = sorted(years)
            span = ys[-1] - ys[0]
            if best is None or span > best[0]:
                best = (span, key, ys)
        if best is None:
            continue
        (zz, x, y), ys = best[1], best[2]
        cands.append({
            "group_id": gid_, "zoom": int(zz), "x": x, "y": y,
            "before_year": ys[0], "after_year": ys[-1],
            "before_file": loc[gid_][(zz, x, y)][ys[0]],
            "after_file": loc[gid_][(zz, x, y)][ys[-1]],
            "lat": meta[gid_][0], "lon": meta[gid_][1],
        })

    random.seed(seed)
    random.shuffle(cands)
    cands = cands[:n]
    for i, c in enumerate(cands):
        c["pair_id"] = f"p{i + id_offset:09d}"
    outp = OUT / "candidate_pairs.jsonl"
    with open(outp, "w") as fh:
        for c in cands:
            fh.write(json.dumps(c) + "\n")
    print(f"locations with >=2 available years: {len(loc):,}  (excluded {len(exclude_groups):,} groups)  "
          f"sampled pairs: {len(cands):,} -> {outp}", flush=True)
    return outp

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--id_offset", type=int, default=0)
    ap.add_argument("--exclude_file", type=str, default=None, help="file of group_ids (one/line) to exclude")
    a = ap.parse_args()
    excl = set()
    if a.exclude_file:
        with open(a.exclude_file) as fh:
            excl = set(l.strip() for l in fh if l.strip())
    build(a.n, a.seed, a.id_offset, excl)
