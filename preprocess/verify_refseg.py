"""Spot-check the homogenized ref-seg collection: for each source, sample records
and verify image/mask exist, sizes match, masks are binary, and categories look sane.

python verify_refseg.py [--n 5]
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path("/data/susanket/ref-seg")
SOURCES = ["remotesam270k", "risbench", "aeriald", "rrsisd"]


def check_record(r: dict) -> list[str]:
    errs = []
    img_p = ROOT / r["image"]
    msk_p = ROOT / r["mask"]
    if not img_p.is_file():
        errs.append(f"missing image {r['image']}")
        return errs
    if not msk_p.is_file():
        errs.append(f"missing mask {r['mask']}")
        return errs
    img = Image.open(img_p).convert("RGB")
    msk = Image.open(msk_p).convert("L")
    if img.size != msk.size:
        errs.append(f"size mismatch {img.size} vs {msk.size}")
    vals = set(msk.getdata())
    if not vals <= {0, 255}:
        errs.append(f"non-binary mask values {sorted(vals)[:5]}")
    if int(sum(1 for v in msk.getdata() if v > 127)) == 0:
        # remotesam270k deliberately contains all-zero "One-to-Zero" null masks
        if r["source"] != "remotesam270k":
            errs.append("all-zero mask")
    if not r["expression"].strip():
        errs.append("empty expression")
    return errs


def main() -> None:
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 5
    random.seed(0)
    failures = 0
    for src in SOURCES:
        p = ROOT / f"{src}.records.jsonl"
        if not p.is_file():
            print(f"== {src}: (no records file yet)")
            continue
        recs = [json.loads(l) for l in open(p)]
        splits = dict(Counter(r["split"] for r in recs))
        withcat = sum(1 for r in recs if r["category"])
        sample = random.sample(recs, min(n, len(recs)))
        nerr = 0
        for r in sample:
            errs = check_record(r)
            if errs:
                nerr += 1
                print(f"   !! {r['id']}: {errs}")
        print(f"== {src}: {len(recs):,} records | splits={splits} | "
              f"with_category={withcat:,} | sampled={len(sample)} failures={nerr}")
        failures += nerr
    print("\nOVERALL:", "FAIL" if failures else "OK")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
