"""QA: objective quality checks on the v2 change dataset.

1) AUC of mean |before-after| pixel difference separating CHANGED vs NOCHANGE
   (validates the 4B filter against an objective signal).
2) Distribution stats: ctype, coarse location, caption length, pixdiff.
3) Duplication check: exact + near (Jaccard) duplicate rate in the final set.
4) Montage PNGs (before|after + caption) for visual spot-check.
"""
import json, re, sys
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, IMG, FINAL

def pixdiff(pid: str) -> float:
    try:
        b = Image.open(IMG / f"{pid}_before.png").convert("L").resize((64, 64))
        a = Image.open(IMG / f"{pid}_after.png").convert("L").resize((64, 64))
        d = np.abs(np.asarray(b, dtype=np.int16) - np.asarray(a, dtype=np.int16))
        return float(d.mean())
    except Exception:
        return -1.0

def norm(s): return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).strip()
def trigrams(s):
    s = norm(s)
    return {s[i:i+3] for i in range(max(0, len(s)-2))} if len(s) >= 3 else {s}

def main(n_sample=400, montage=12):
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(OUT / "candidate_pairs.jsonl")}
    det = [json.loads(l) for l in open(OUT / "detected.jsonl")]
    n_changed = sum(1 for d in det if d["changed"])
    print(f"=== 4B filter rate ===")
    print(f"total detected: {len(det):,}   changed: {n_changed:,} ({n_changed/max(1,len(det))*100:.1f}%)")

    # sample changed + nochange for AUC
    import random
    random.seed(0)
    ch = random.sample([d for d in det if d["changed"]], min(n_sample, n_changed))
    no = random.sample([d for d in det if not d["changed"]], min(n_sample, len(det)-n_changed))
    print(f"\n=== AUC pixdiff changed-vs-nochange (n={len(ch)}/{len(no)}) ===")
    with ThreadPoolExecutor(32) as pool:
        dch = np.array([x for x in pool.map(lambda d: pixdiff(d["pair_id"]), ch) if x >= 0])
        dno = np.array([x for x in pool.map(lambda d: pixdiff(d["pair_id"]), no) if x >= 0])
    # rank-based AUC
    allv = np.concatenate([dch, dno])
    ranks = allv.argsort().argsort().astype(float) + 1
    rch = ranks[:len(dch)].sum()
    auc = (rch - len(dch) * (len(dch) + 1) / 2) / (len(dch) * len(dno))
    print(f"AUC = {auc:.3f}   changed: median={np.median(dch):.1f} p10={np.percentile(dch,10):.1f}  "
          f"nochange: median={np.median(dno):.1f} p90={np.percentile(dno,90):.1f}")

    # final set stats
    print(f"\n=== FINAL SET (train/val/test) ===")
    rows = []
    for split in ("train", "val", "test"):
        p = FINAL / f"{split}.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in open(p)]
    if not rows:
        print("  (final set not built yet)")
        return
    n = len(rows)
    caps = [r["caption"] for r in rows]
    exact = len({norm(c) for c in caps})
    print(f"rows: {n:,}   unique captions (exact): {exact:,} ({exact/n*100:.1f}%)")
    # sample near-dup check (10k subsample)
    sub = random.sample(rows, min(10000, n))
    trs = [trigrams(r["caption"]) for r in sub]
    ndup = 0
    for i in range(len(sub)):
        for j in range(i + 1, min(i + 60, len(sub))):
            inter = len(trs[i] & trs[j]); union = len(trs[i] | trs[j])
            if union and inter / union >= 0.5: ndup += 1; break
    print(f"near-dup rate in random 10k subsample (window 60): {ndup} ({ndup/max(1,len(sub))*100:.2f}%)")
    ct = defaultdict(int)
    for r in rows: ct[r["type"]] += 1
    dird = defaultdict(int)
    for r in rows: dird[r["direction"]] += 1
    co = defaultdict(int)
    for r in rows: co[r["coarse"]] += 1
    print("type dist:", dict(sorted(ct.items(), key=lambda x: -x[1])[:15]))
    print("direction dist:", dict(sorted(dird.items(), key=lambda x: -x[1])))
    print("coarse dist:", dict(co))
    lens = [len(c) for c in caps]
    print(f"caption len: min={min(lens)} p50={int(np.median(lens))} max={max(lens)}")
    pdiffs = [r["pixdiff"] for r in rows if "pixdiff" in r]
    if pdiffs:
        print(f"pixdiff: min={min(pdiffs):.1f} p50={np.median(pdiffs):.1f} p90={np.percentile(pdiffs,90):.1f}")
    # consistency: type head-word in caption
    typewords = {"mining": ("mine", "quarry", "excavat"), "water": ("water", "lake", "pond", "river", "canal", "marsh", "stream"),
                 "parking": ("parking", "carpark"), "road": ("road", "highway", "path", "track", "street", "bridge", "lane"),
                 "building": ("building", "house", "home", "structure", "residential", "apartment", "warehouse", "factory", "shed"),
                 "vegetation": ("tree", "forest", "vegetation", "canopy", "orchard", "grove", "plantation", "shrub", "wood"),
                 "field": ("field", "crop", "farm", "farmland", "agriculture", "pasture", "till", "cultivat")}
    okc = sum(1 for r in rows if r["type"] != "other" and any(w in r["caption"].lower() for w in typewords.get(r["type"], ())))
    print(f"type keyword in caption: {okc}/{n} ({okc/n*100:.1f}%)")
    # location words present in caption
    locwords = ("upper", "lower", "left", "right", "center", "centre", "top", "bottom", "middle")
    okl = sum(1 for r in rows if any(w in r["caption"].lower() for w in locwords))
    print(f"caption mentions a location: {okl}/{n} ({okl/n*100:.1f}%)")

    # montages: 12 random final rows -> 3x4 grid of before|after pairs with caption
    sel = random.sample(rows, min(montage, n))
    cw, chh = 512, 256  # combo cell width (256+256+8 ~ 520 -> use 512)
    cell = (520, 256)
    cols, gridrows = 3, 4
    M = Image.new("RGB", (cols * (cell[0] + 20) + 20, gridrows * (cell[1] + 70) + 20), "white")
    dr = ImageDraw.Draw(M)
    for i, r in enumerate(sel[:12]):
        cx = 10 + (i % cols) * (cell[0] + 20)
        cy = 10 + (i // cols) * (cell[1] + 70)
        b = Image.open(r["before"]).convert("RGB")
        a = Image.open(r["after"]).convert("RGB")
        combo = Image.new("RGB", (b.width + a.width + 8, max(b.height, a.height)), (255, 0, 0))
        combo.paste(b, (0, 0)); combo.paste(a, (b.width + 8, 0))
        combo = combo.resize(cell)
        M.paste(combo, (cx, cy))
        cap = r["caption"][:150].replace("\n", " ")
        dr.text((cx, cy + cell[1] + 6), f"[{r['type']}·{r['direction']}|{r.get('coarse','')}|d={r.get('pixdiff','-')}] {cap}", fill="black")
    outp = OUT / "qa_montage.png"
    M.save(outp)
    print(f"\nmontage -> {outp}")

if __name__ == "__main__":
    main()
