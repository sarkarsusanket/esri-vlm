"""Parse raw RSRCC metadata.csv files into flat, structured VQA records.

Raw layout (per split):
    <raw>/<split>/metadata.csv            columns: before_file_name, after_file_name, text
    <raw>/<split>/images/<bucket>/<uuid>_{before,after}.png

Output (per split), one JSON line per row:
    <data>/vqa_<split>.jsonl
    {
      "id":            "train-000123",
      "split":         "train",
      "before":        "<raw>/train/images/000/xxx_before.png",
      "after":         "<raw>/train/images/000/xxx_after.png",
      "question":      "...",
      "options":       {"A": "...", "B": "..."} | null,
      "answer_raw":    "Yes" | "A",
      "answer_type":   "yesno" | "mc",
      "answer_resolved": "yes" | "no" | "<text of the correct option>",
      "text":          "<original raw text field>"
    }

Usage:
    python build_vqa.py [--splits train val test]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

RAW = Path("/data/susanket/vlm/data-change/raw")
OUT = Path("/data/susanket/vlm/data-change")

# the annotation format is not fully consistent; observed variants:
#   **Question:** ...          **Question**: ...
#   **Answer:** Yes            **Answer**: Yes
#   **Answer: A**              **Answer: C)**
#   **A)** text  (standard)    **A) text**  (bold wraps whole option)
#   A) text  (no bold)         **B)<ZWSP>** text  (zero-width space)
ANSWER_RE = re.compile(r"\*\*Answer")
OPTION_LINE_RE = re.compile(r"^\s*\*{0,2}\s*([A-F])\)\s*(.*)$")
# start of an option line or the answer line, used to bound the question
BOUND_RE = re.compile(r"\n\*{0,2}\s*[A-F]\)|\n\*\*Answer")


def extract_options(text: str) -> dict:
    options = {}
    for line in text.split("\n"):
        m = OPTION_LINE_RE.match(line)
        if not m:
            continue
        body = m.group(2).replace("\u200b", "").replace("\ufeff", "")
        body = re.sub(r"^\*+\s*", "", body)
        body = re.sub(r"\s*\*+$", "", body)
        options[m.group(1)] = body.strip()
    return options


def parse_text(text: str) -> dict:
    # the text field stores newlines as literal "\n" (backslash + n) sequences
    text = text.replace("\\n", "\n")

    qm = re.search(r"\*\*Question", text)
    if qm:
        qtail = qm.string[qm.end():].lstrip(":* \t")
        question = BOUND_RE.split(qtail, 1)[0].strip()
    else:
        # plain format: "Question: ...\nAnswer: ..." (no bold markers)
        m = re.match(r"Question:\s*(.*?)(?=\n[A-F]\)|\nAnswer:|\Z)", text, re.S)
        question = m.group(1).strip() if m else text.strip()

    options = extract_options(text)

    am = ANSWER_RE.search(text)
    if am is None:
        am = re.search(r"Answer:\s*", text)
    answer_raw = ""
    if am:
        tail = am.string[am.end():].lstrip(":* \t")
        m = re.match(r"([A-Fa-f]|[Yy]es|[Nn]o)\s*\)?", tail)
        answer_raw = m.group(1) if m else tail.strip()

    if options:
        letter = re.sub(r"[^A-Fa-f]", "", answer_raw)
        letter = letter.upper()[:1] if letter else ""
        if letter not in options:
            raise ValueError(f"mc answer {answer_raw!r} not in options {list(options)}")
        return {
            "question": question,
            "options": options,
            "answer_raw": answer_raw,
            "answer_type": "mc",
            "answer_resolved": options[letter],
        }

    low = answer_raw.lower()
    if low not in ("yes", "no"):
        raise ValueError(f"yesno answer not Yes/No: {answer_raw!r}")
    return {
        "question": question,
        "options": None,
        "answer_raw": answer_raw,
        "answer_type": "yesno",
        "answer_resolved": low,
    }


def build_split(split: str) -> None:
    meta = RAW / split / "metadata.csv"
    if not meta.exists():
        sys.exit(f"missing {meta} (download still running?)")

    out_path = OUT / f"vqa_{split}.jsonl"
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    n = 0
    with meta.open(newline="", encoding="utf-8") as fh, tmp_path.open("w", encoding="utf-8") as out:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            parsed = parse_text(row["text"])
            rec = {
                "id": f"{split}-{i:06d}",
                "split": split,
                "before": str(RAW / split / row["before_file_name"]),
                "after": str(RAW / split / row["after_file_name"]),
                **parsed,
                "text": row["text"],
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    tmp_path.replace(out_path)
    print(f"{split}: {n} rows -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        build_split(split)


if __name__ == "__main__":
    main()
