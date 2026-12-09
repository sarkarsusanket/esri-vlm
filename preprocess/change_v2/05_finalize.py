"""Stage 5: quality-filter, de-duplicate, enforce diversity, split, and save the v2 set.

Pipeline:
  join candidate_pairs + detected(changed) + captioned  ->  rows
  objective filter: caption length / forbidden phrases / mean |before-after| pixel diff
  exact de-dupe on normalized caption (global)
  near de-dupe via MinHash LSH (trigram Jaccard >= thresh)  [O(n) expected]
  region assignment (point-in-polygon over the 29 datav2 sampling polygons)
  diversity cap per (ctype, coarse-location, region) bucket
  optional global size cap (stratified subsample)
  stratified train/val/test split by (ctype, coarse, region)
  save FINAL/{train,val,test}.jsonl + stats.json

Row schema:
  {id, before, after, caption, type, direction, ctype_4b, location, coarse,
   region_id, region, before_year, after_year, lat, lon, pixdiff}
  (type + direction are derived from the reliable 9B caption; ctype_4b is the raw 4B label)
"""
import argparse, json, re, sys
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, IMG, FINAL, CORPUS

FORBIDDEN = ("no change", "no observable", "cannot determine", "unable to", "image quality",
             "resolution", "cannot see", "no difference", "identical", "insufficient",
             "both images show no", "i cannot", "not possible to")

def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).strip()

def trigrams(s: str) -> set:
    s = norm(s)
    return {s[i:i + 3] for i in range(max(0, len(s) - 2))} if len(s) >= 3 else {s}

def _h32(s: str) -> int:
    import zlib
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF

P32 = 2147483647  # 2^31 - 1 Mersenne prime
_N_PERM = 32
# deterministic permutation constants (a, b) in [1, P32)
_perm = []
_s = 0x12345678
for _i in range(_N_PERM):
    _s = (_s * 1103515245 + 12345) & 0xFFFFFFFF
    a = (_s % (P32 - 2)) + 1
    _s = (_s * 1103515245 + 12345) & 0xFFFFFFFF
    b = (_s % P32)
    _perm.append((a, b))


def lsh_dedupe(rows, thresh=0.5):
    """Fast near-dedupe: vectorized MinHash (32 perms) + greedy LSH banding + Jaccard verify.
    Keeps the first (shuffled) row of each near-duplicate cluster."""
    n = len(rows)
    if n == 0:
        return rows, 0
    # 1) trigram sets + unique trigram table
    trs_of = [trigrams(r["caption"]) for r in rows]
    T = list({t for tr in trs_of for t in tr})
    t_idx = {t: i for i, t in enumerate(T)}
    Nt = len(T)
    # 2) index matrix (n x maxlen) padded with -1
    maxlen = max((len(tr) for tr in trs_of), default=0)
    IDX = np.full((n, maxlen), -1, dtype=np.int64)
    for i, tr in enumerate(trs_of):
        if tr:
            IDX[i, :len(tr)] = [t_idx[t] for t in tr]
    # 3) hash table for unique trigrams
    import zlib
    H = np.fromiter((_h32(t) for t in T), dtype=np.uint64, count=Nt)
    safe_IDX = np.where(IDX >= 0, IDX, 0)
    minhash = np.empty((n, _N_PERM), dtype=np.uint64)
    for p, (a, b) in enumerate(_perm):
        M = (np.uint64(a) * H + np.uint64(b)) % np.uint64(P32)   # (Nt,)
        vals = M[safe_IDX]                                          # (n, maxlen)
        vals = np.where(IDX >= 0, vals, np.uint64(P32))
        minhash[:, p] = vals.min(axis=1)
    # 4) greedy LSH banding: band key = 2 consecutive perms
    NB = _N_PERM // 2
    is_dup = np.zeros(n, dtype=bool)
    for b in range(NB):
        k1 = minhash[:, b * 2].astype(np.int64)
        k2 = minhash[:, b * 2 + 1].astype(np.int64)
        # group row indices by (k1, k2)
        groups = {}
        for i in range(n):
            key = (k1[i], k2[i])
            groups.setdefault(key, []).append(i)
        for grp in groups.values():
            if len(grp) < 2:
                continue
            ref = grp[0]
            if is_dup[ref]:
                continue
            rset = trs_of[ref]
            for r in grp[1:]:
                if is_dup[r]:
                    continue
                s = trs_of[r]
                inter = len(rset & s)
                union = len(rset | s)
                if union and inter / union >= thresh:
                    is_dup[r] = True
    kept = [r for r, d in zip(rows, is_dup) if not d]
    return kept, int(is_dup.sum())

def coarse_location(loc: str) -> str:
    t = (loc or "").lower()
    v = "mid"
    h = "center"
    if re.search(r"\b(top|upper|north|topmost|northern)\b", t): v = "top"
    if re.search(r"\b(bottom|lower|south|southern)\b", t): v = "bottom"
    if re.search(r"\b(left|west|western)\b", t): h = "left"
    if re.search(r"\b(right|east|eastern)\b", t): h = "right"
    return f"{v}-{h}"

# location phrases (first mention in the caption = primary change location)
_LOC_PAT = re.compile(
    r"\b((?:top|upper|bottom|lower|mid|middle|center|centre|left|right)"
    r"(?:\s*[- ]\s*(?:top|upper|bottom|lower|left|right))?)")

def extract_location(caption: str) -> str:
    """First location phrase mentioned in the caption (primary change location)."""
    m = _LOC_PAT.search((caption or "").lower())
    return m.group(1).replace("-", " ").strip() if m else ""

# ---- clean type + direction derived from the reliable 9B caption ----
_TYPE_KEYWORDS = [
    ("mining",      r"\b(mine|mines|mining|quarry|quarries|excavat\w+|pit)\b"),
    ("water",       r"\b(water|lake|lakes|pond|ponds|reservoir|river|rivers|canal|canals|marsh|wetland|bay|stream|water body)\b"),
    ("parking",     r"\b(parking|car park|carpark|lots? of cars|paved lot)\b"),
    ("road",        r"\b(road|roads|highway|highways|path|paths|track|tracks|street|streets|lane|lanes|bridge|bridges|route)\b"),
    ("building",    r"\b(building|buildings|house|houses|home|homes|structure|structures|residential|apartment|apartments|warehouse|warehouses|factory|factories|shed|sheds|bungalow)\b"),
    ("vegetation",  r"\b(tree|trees|forest|forests|vegetation|canopy|orchard|orchards|grove|groves|plantation|plantations|shrub|shrubs|woods)\b"),
    ("field",       r"\b(field|fields|crop|crops|farm|farms|farmland|agriculture|agricultural|pasture|pastures|till\w+|cultivat\w+)\b"),
]
# verb-first direction cues (whole words only, so "clearing" != "cleared",
# "building" != "built"). Earliest match in the caption wins.
_DIR_KEYWORDS = [
    ("removed",   r"\b(removed|absent|demolished|disappeared|gone|cleared|destroyed|torn down|pulled down|cut down)\b"),
    ("added",     r"\b(added|appeared|constructed|built|planted|established|introduced|developed|expanded)\b"),
    ("converted", r"\b(replaced|changed|converted|transformed|switched|became|turned into|redeveloped)\b"),
]

def parse_type_direction(caption: str):
    """Derive a clean primary change TYPE + DIRECTION from the grounded 9B caption.
    Returns (type, direction) — the FIRST (earliest-mentioned) match wins.
    Direction is verb-first; "new" is only a last-resort fallback."""
    low = (caption or "").lower()
    type_ = "other"
    best = None
    for t, pat in _TYPE_KEYWORDS:
        m = re.search(pat, low)
        if m and (best is None or m.start() < best[1]):
            best = (t, m.start())
    if best:
        type_ = best[0]
    direction = "changed"
    best = None
    for d, pat in _DIR_KEYWORDS:
        m = re.search(pat, low)
        if m and (best is None or m.start() < best[1]):
            best = (d, m.start())
    if best:
        direction = best[0]
    elif re.search(r"\bnew\b", low):
        direction = "added"
    return type_, direction

def load_regions():
    from shapely.geometry import shape
    gj = json.load(open(CORPUS / "datav2_sampling_poly.geojson"))
    regs = []
    for i, f in enumerate(gj.get("features", [])):
        try:
            p = f["properties"] or {}
            rid = p.get("id") or f"unlabeled_{i:02d}"
            region = p.get("region") or "unlabeled"
            setting = p.get("setting") or ""
            place = p.get("place") or ""
            regs.append((rid, region, setting, place, shape(f["geometry"])))
        except Exception:
            pass
    return regs

def assign_regions(rows, regs):
    from shapely.geometry import Point
    cache = {}
    for r in rows:
        key = (round(r["lat"], 4), round(r["lon"], 4))
        if key in cache:
            r["region_id"], r["region"] = cache[key]
            continue
        pt = Point(r["lon"], r["lat"])
        rid, reg = "outside", "outside"
        for id_, region, setting, place, geom in regs:
            if geom.contains(pt) or geom.distance(pt) < 0.005:
                rid = id_
                reg = f"{setting}:{place}".strip(":") or region
                break
        r["region_id"] = rid
        r["region"] = reg
        cache[key] = (rid, reg)

def pixdiff(pid: str) -> float:
    try:
        b = Image.open(IMG / f"{pid}_before.png").convert("L").resize((64, 64))
        a = Image.open(IMG / f"{pid}_after.png").convert("L").resize((64, 64))
        d = np.abs(np.asarray(b, dtype=np.int16) - np.asarray(a, dtype=np.int16))
        return float(d.mean())
    except Exception:
        return -1.0

def main(bucket_cap=200, near_thresh=0.5, min_pixdiff=3.0, global_cap=0,
         val_frac=0.1, test_frac=0.1, seed=7):
    import random
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(OUT / "candidate_pairs.jsonl")}
    det = {}
    for l in open(OUT / "detected.jsonl"):
        r = json.loads(l)
        if r.get("changed"):
            det[r["pair_id"]] = r
    caps = {}
    for l in open(OUT / "captioned.jsonl"):
        r = json.loads(l)
        caps[r["pair_id"]] = r
    print(f"changed pairs: {len(det):,}  captioned: {len(caps):,}", flush=True)

    rows = []
    for pid in det:
        if pid not in pairs or pid not in caps: continue
        p, d, c = pairs[pid], det[pid], caps[pid]
        cap = c["caption"].strip()
        if not (20 <= len(cap) <= 700): continue
        low = cap.lower()
        if any(f in low for f in FORBIDDEN): continue
        ctype4b = (d.get("ctype") or "other").lower().strip()[:40]
        type_, direction = parse_type_direction(cap)
        # location derived from the reliable 9B caption (first mention = primary);
        # fall back to the 4B location hint if the caption has no location phrase
        loc = extract_location(cap) or (d.get("location") or "").lower().strip()[:80]
        rows.append({
            "id": pid,
            "before": str(IMG / f"{pid}_before.png"),
            "after": str(IMG / f"{pid}_after.png"),
            "caption": cap,
            "type": type_,
            "direction": direction,
            "ctype_4b": ctype4b,
            "location": loc,
            "coarse": coarse_location(loc),
            "before_year": p["before_year"], "after_year": p["after_year"],
            "lat": p["lat"], "lon": p["lon"],
        })
    print(f"joined rows: {len(rows):,}", flush=True)

    # objective change-visibility filter
    with ThreadPoolExecutor(32) as pool:
        diffs = list(pool.map(lambda r: pixdiff(r["id"]), rows))
    for r, d in zip(rows, diffs): r["pixdiff"] = round(d, 2)
    kept = [r for r in rows if r["pixdiff"] >= min_pixdiff]
    print(f"after pixdiff>={min_pixdiff}: {len(kept):,} (dropped {len(rows)-len(kept):,}) "
          f"median={np.median([r['pixdiff'] for r in kept]):.1f}", flush=True)
    rows = kept

    # exact dedupe (global)
    seen = set()
    rows = [r for r in rows if (n := norm(r["caption"])) not in seen and not seen.add(n)]
    print(f"after exact dedupe: {len(rows):,}", flush=True)

    random.seed(seed)
    random.shuffle(rows)

    # near dedupe (MinHash LSH)
    rows, ndrop = lsh_dedupe(rows, near_thresh)
    print(f"after near dedupe (Jaccard>={near_thresh}): {len(rows):,} (dropped {ndrop:,})", flush=True)

    # region assignment
    regs = load_regions()
    assign_regions(rows, regs)
    rdist = defaultdict(int)
    for r in rows: rdist[r["region_id"]] += 1
    print(f"regions assigned: {len(rdist)}  (top: {sorted(rdist.items(), key=lambda x: -x[1])[:5]})", flush=True)

    # diversity cap per (type, coarse, region)
    buckets = defaultdict(list)
    for r in rows: buckets[(r["type"], r["coarse"], r["region_id"])].append(r)
    kept_rows = []
    for b, lst in buckets.items():
        kept_rows.extend(lst[:bucket_cap])
    random.shuffle(kept_rows)
    print(f"after diversity cap (bucket={bucket_cap}, buckets={len(buckets)}): {len(kept_rows):,}", flush=True)
    rows = kept_rows

    # global size cap (stratified subsample)
    if global_cap and len(rows) > global_cap:
        bystrat = defaultdict(list)
        for r in rows: bystrat[(r["type"], r["coarse"], r["region_id"])].append(r)
        random.seed(seed + 1)
        # proportional subsample
        total = len(rows)
        kept_rows = []
        for b, lst in bystrat.items():
            k = int(round(len(lst) * global_cap / total))
            kept_rows.extend(random.sample(lst, min(k, len(lst))))
        random.shuffle(kept_rows)
        print(f"after global cap ({global_cap}): {len(kept_rows):,}", flush=True)
        rows = kept_rows

    # stratified split by (ctype, coarse, region)
    bystrat = defaultdict(list)
    for r in rows: bystrat[(r["type"], r["coarse"], r["region_id"])].append(r)
    splits = {"train": [], "val": [], "test": []}
    for t, lst in bystrat.items():
        random.shuffle(lst)
        n = len(lst)
        if n >= 10:
            nval = max(1, int(n * val_frac))
            ntest = max(1, int(n * test_frac))
            splits["val"].extend(lst[:nval]); splits["test"].extend(lst[nval:nval + ntest])
            splits["train"].extend(lst[nval + ntest:])
        else:
            splits["train"].extend(lst)
    for name in splits:
        random.shuffle(splits[name])
        outp = FINAL / f"{name}.jsonl"
        with open(outp, "w") as fh:
            for r in splits[name]:
                fh.write(json.dumps(r) + "\n")
        print(f"  {name}: {len(splits[name]):,} -> {outp}", flush=True)

    # stats
    dist = defaultdict(int)
    for r in rows: dist[r["type"]] += 1
    dird = defaultdict(int)
    for r in rows: dird[r["direction"]] += 1
    td = defaultdict(int)  # (type, direction) combos
    for r in rows: td[(r["type"], r["direction"])] += 1
    cdist = defaultdict(int)
    for r in rows: cdist[r["coarse"]] += 1
    regd = defaultdict(int)
    for r in rows: regd[r["region_id"]] += 1
    stats = {
        "final_rows": len(rows),
        "type_dist": dict(sorted(dist.items(), key=lambda x: -x[1])),
        "direction_dist": dict(sorted(dird.items(), key=lambda x: -x[1])),
        "type_direction_dist": {f"{k[0]}:{k[1]}": v for k, v in sorted(td.items(), key=lambda x: -x[1])},
        "coarse_dist": dict(cdist),
        "region_dist": dict(sorted(regd.items(), key=lambda x: -x[1])),
        "pixdiff": {"min": min(r["pixdiff"] for r in rows),
                    "p50": float(np.median([r["pixdiff"] for r in rows])),
                    "p90": float(np.percentile([r["pixdiff"] for r in rows], 90)),
                    "max": max(r["pixdiff"] for r in rows)},
        "caption_len": {"min": min(len(r["caption"]) for r in rows),
                        "p50": float(np.median([len(r['caption']) for r in rows])),
                        "max": max(len(r["caption"]) for r in rows)},
        "splits": {k: len(v) for k, v in splits.items()},
    }
    (FINAL / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k not in ("type_direction_dist", "region_dist")}, indent=2), flush=True)
    print("top types:", dict(list(sorted(dist.items(), key=lambda x: -x[1]))[:12]), flush=True)
    print("top regions:", dict(list(sorted(regd.items(), key=lambda x: -x[1]))[:8]), flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket_cap", type=int, default=200)
    ap.add_argument("--near_thresh", type=float, default=0.5)
    ap.add_argument("--min_pixdiff", type=float, default=3.0)
    ap.add_argument("--global_cap", type=int, default=0, help="0 = no global cap (diversity cap governs)")
    a = ap.parse_args()
    main(a.bucket_cap, a.near_thresh, a.min_pixdiff, a.global_cap)
