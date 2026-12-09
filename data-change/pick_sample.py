"""Build a small stratified sample input for the captioning dry-run.

Stratified so the assessment covers every VQA shape:
    yesno-yes, yesno-no, mc-A, mc-B, mc-C, mc-D
Only rows whose before/after images are already on disk are eligible (the
assessment PNGs need them).

Usage:
    python pick_sample.py --split test --n 20 --seed 0
    -> <data>/vqa_test_sample20.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

DATA = Path("/data/susanket/vlm/data-change")

QUOTA = [
    ("yesno", "yes", 10),
    ("yesno", "no", 4),
    ("mc", "A", 2),
    ("mc", "B", 2),
    ("mc", "C", 1),
    ("mc", "D", 1),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-image-check", action="store_true", help="don't require before/after on disk")
    args = ap.parse_args()

    recs = [json.loads(l) for l in (DATA / f"vqa_{args.split}.jsonl").read_text().splitlines() if l.strip()]
    if not args.skip_image_check:
        recs = [r for r in recs if Path(r["before"]).exists() and Path(r["after"]).exists()]

    buckets: dict[tuple, list] = defaultdict(list)
    for r in recs:
        if r["answer_type"] == "yesno":
            buckets[("yesno", r["answer_resolved"])].append(r)
        else:
            buckets[("mc", r["answer_raw"])].append(r)

    rng = random.Random(args.seed)
    scale = max(args.n / sum(q for _, _, q in QUOTA), 0.05)
    picked: list[dict] = []
    for typ, ans, q in QUOTA:
        want = max(1, round(q * scale))
        pool = buckets.get((typ, ans), [])
        picked.extend(rng.sample(pool, min(want, len(pool))))
    # fill up from whatever remains if a bucket was short
    if len(picked) < args.n:
        have = {r["id"] for r in picked}
        rest = [r for r in recs if r["id"] not in have]
        picked.extend(rng.sample(rest, min(args.n - len(picked), len(rest))))

    out = DATA / f"vqa_{args.split}_sample{args.n}.jsonl"
    with out.open("w") as fh:
        for r in picked[: args.n]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(picked[: args.n])} samples -> {out}")
    for r in picked[: args.n]:
        print(f"  {r['id']}  [{r['answer_type']}/{r['answer_resolved'] if r['answer_type']=='yesno' else r['answer_raw']}]  {r['question'][:70]}")


if __name__ == "__main__":
    main()
