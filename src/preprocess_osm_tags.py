#!/usr/bin/env python
"""Clean the OSM ``key_elements`` tags in the osm/ CSVs down to the main object.

Each row is ``file_name,key_elements`` where ``key_elements`` is a Python list of OSM tags.
Tags come in a few shapes; we reduce each to a clean object name:

    leisure=park                      ->  park
    amenity=school                    ->  school
    building=semidetached_house       ->  semidetached house
    leisure=swimming_pool             ->  swimming pool
    leisure=pitch:sport=soccer        ->  soccer pitch     (object + qualifier)
    leisure=pitch:sport=soccer;basketball -> soccer basketball pitch
    leisure=sports_centre:sport=multi ->  multi sports centre
    leisure=golf_course:sport=golf    ->  golf course      (qualifier already in object -> deduped)
    building                          ->  building         (bare key: keep as-is)

Rule (applied in order):
    1. if there is a ``=``, keep only the part after the FIRST ``=``   (drop the OSM key)
    2. if there is a ``:``, split into the main object + a ``key=value`` qualifier
       (e.g. ``:sport=soccer``); the result is the qualifier(s) joined to the object,
       dropping any qualifier word already implied by the object (golf in "golf course")
    3. replace ``_`` with a space, trim / collapse whitespace

Writes each CSV in place, after backing it up to ``<file>.bak`` (created once).
Use ``--dry-run`` to preview the mapping without writing anything.
"""
from __future__ import annotations

import argparse
import ast
import csv
import shutil
from collections import Counter
from pathlib import Path

DEFAULT_DIR = "/data/susanket/vlm/datav2/osm"


def _clean_word(s: str) -> str:
    return " ".join(s.replace("_", " ").split())


def clean_tag(tag: str) -> str:
    s = str(tag).strip()
    orig = s
    # 1) drop the OSM key: keep only the part after the first '='
    if "=" in s:
        s = s.split("=", 1)[1]
    # 2) split off a ':key=qualifier' modifier (e.g. ':sport=soccer')
    if ":" in s:
        main, qual = s.split(":", 1)
        if "=" in qual:
            qual = qual.split("=", 1)[1]
        quals = [q for q in qual.split(";") if q.strip()]  # e.g. 'soccer;basketball'
        main_c = _clean_word(main)
        qual_c = [_clean_word(q) for q in quals]
        # drop qualifier words already implied by the object (golf in "golf course")
        kept = [q for q in qual_c if q.lower() not in main_c.lower()]
        return " ".join(kept + [main_c]) if kept else main_c
    # 3) plain value: underscores -> spaces
    s = _clean_word(s)
    return s or orig  # never return an empty string


def parse_tags(raw: str):
    """Parse the ``key_elements`` column (a Python-list repr) into a list of tag strings.

    Uses ``ast.literal_eval`` so both single- and double-quoted elements parse correctly
    (the originals quote apostrophe-tags like ``"Bear's Den"`` in double quotes).
    """
    raw = (raw or "").strip()
    if raw in ("", "[]"):
        return []
    val = ast.literal_eval(raw)
    if isinstance(val, (list, tuple)):
        return [str(t) for t in val]
    return [str(val)]


def fmt(tags) -> str:
    # Serialize exactly like the original (Python list repr): normal strings in single
    # quotes, strings containing an apostrophe in double quotes (e.g. "Bear's Den").
    return str(list(tags))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default=DEFAULT_DIR)
    ap.add_argument("--dry-run", action="store_true", help="preview only; do not write")
    args = ap.parse_args()
    root = Path(args.dir)

    csvs = sorted(root.glob("mask-*.csv"))
    if not csvs:
        raise SystemExit(f"no mask-*.csv found in {root}")

    rows = tags_total = 0
    changed = empty = 0
    before_after: dict[str, str] = {}
    tagc = Counter()

    for f in csvs:
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            fieldnames = rd.fieldnames
            for row in rd:
                rows += 1
                tags = parse_tags(row["key_elements"])
                cleaned = [clean_tag(t) for t in tags]
                tagc.update(tags)
                tags_total += len(tags)
                if cleaned != tags:
                    changed += 1
                if not tags:
                    empty += 1
                if tags and cleaned != tags:
                    for a, b in zip(tags, cleaned):
                        if a != b:
                            before_after.setdefault(a, b)

    print(f"dir          : {root}")
    print(f"csv files    : {len(csvs)}  ({', '.join(f.name for f in csvs)})")
    print(f"data rows    : {rows}  (rows with no tags: {empty})")
    print(f"tags total   : {tags_total}   distinct raw tags: {len(tagc)}")
    print(f"rows changed : {changed}  ({100 * changed / max(rows, 1):.1f}%)")
    print(f"distinct tags whose text changes: {len(before_after)}")
    print()
    print("=== SAMPLE: raw tag -> cleaned (top 45 by frequency) ===")
    freq = {t: tagc[t] for t in before_after}
    for t in sorted(before_after, key=lambda x: -freq[x])[:45]:
        print(f"  {freq[t]:>9d}   {t!r:42s}  ->  {before_after[t]!r}")
    print()
    if args.dry_run:
        print("DRY RUN: no files written. Re-run without --dry-run to apply (backups -> .bak).")
        return

    # ---- apply ----
    for f in csvs:
        bak = f.with_suffix(f.suffix + ".bak")
        if not bak.exists():
            shutil.copy2(f, bak)
        tmp = f.with_suffix(f.suffix + ".tmp")
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            fieldnames = rd.fieldnames
            rows_in = list(rd)
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for row in rows_in:
                row["key_elements"] = fmt([clean_tag(t) for t in parse_tags(row["key_elements"])])
                w.writerow(row)
        tmp.replace(f)
        print(f"wrote {f.name}  (backup: {bak.name})")
    print("DONE.")


if __name__ == "__main__":
    main()
