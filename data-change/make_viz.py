"""Render assessment PNGs for captioned RSRCC samples.

One PNG per sample: before/after image pair on top, the original VQA and the
generated caption below. Written to /home/susanket/esri-vlm/viz/data-change/.

Usage:
    python make_viz.py --input captions/captions_train_sample20.jsonl [--max 20]
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

VIZ = Path("/home/susanket/esri-vlm/viz/data-change")
FONT_P = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

W_IMG = 512
PAD = 24
GAP = 16
TEXT_W = W_IMG * 2 + PAD * 2 + GAP


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_B if bold else FONT_P, size)


def wrap(draw: ImageDraw.ImageDraw, text: str, f: ImageFont.FreeTypeFont, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=f) <= width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def block_height(draw, f, text, width) -> int:
    n = len(wrap(draw, text, f, width))
    lh = f.getbbox("Ag")[3] - f.getbbox("Ag")[1] + 6
    return n * lh


def render(rec: dict, out_path: Path) -> None:
    before = Image.open(rec["before"]).convert("RGB")
    after = Image.open(rec["after"]).convert("RGB")
    before = before.resize((W_IMG, W_IMG), Image.LANCZOS)
    after = after.resize((W_IMG, W_IMG), Image.LANCZOS)

    f_head = font(22, bold=True)
    f_lbl = font(15, bold=True)
    f_txt = font(15)
    lh = f_txt.getbbox("Ag")[3] - f_txt.getbbox("Ag")[1] + 6
    width = TEXT_W - PAD * 2

    vqa_text = f"Q:  {rec['question']}\nA:  {'Yes' if rec['answer_resolved'] == 'yes' else 'No' if rec['answer_resolved'] == 'no' else rec['answer_resolved']}"
    cap_text = rec["caption"]

    vqa_h = block_height(None, f_txt, vqa_text, width) if False else None
    # measure with a scratch draw
    scratch = Image.new("RGB", (10, 10))
    sd = ImageDraw.Draw(scratch)
    vqa_lines = wrap(sd, vqa_text, f_txt, width)
    cap_lines = wrap(sd, cap_text, f_txt, width)
    vqa_h = len(vqa_lines) * lh + 30
    cap_h = len(cap_lines) * lh + 30

    H = PAD + 30 + GAP + W_IMG + GAP + vqa_h + 12 + cap_h + PAD
    canvas = Image.new("RGB", (TEXT_W, H), "white")
    d = ImageDraw.Draw(canvas)

    # header
    d.text((PAD, PAD), f"{rec['id']}   [{rec['answer_type']}]", font=f_head, fill="#111")

    # images
    y0 = PAD + 30 + GAP
    d.text((PAD, y0 - 20), "before", font=f_lbl, fill="#0066cc")
    d.text((PAD + W_IMG + GAP, y0 - 20), "after", font=f_lbl, fill="#cc5500")
    canvas.paste(before, (PAD, y0))
    canvas.paste(after, (PAD + W_IMG + GAP, y0))

    # vqa block
    y = y0 + W_IMG + GAP
    d.rectangle([PAD, y, TEXT_W - PAD, y + vqa_h], outline="#bbbbbb", width=1)
    d.text((PAD + 10, y + 6), "Original VQA", font=f_lbl, fill="#444")
    ty = y + 6 + 24
    for ln in vqa_lines:
        d.text((PAD + 10, ty), ln, font=f_txt, fill="#222")
        ty += lh

    # caption block
    y += vqa_h + 12
    d.rectangle([PAD, y, TEXT_W - PAD, y + cap_h], outline="#2a9d2a", width=2)
    d.text((PAD + 10, y + 6), "Caption (qwen3.5-27b)", font=f_lbl, fill="#1a7d1a")
    ty = y + 6 + 24
    for ln in cap_lines:
        d.text((PAD + 10, ty), ln, font=f_txt, fill="#111")
        ty += lh

    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--max", type=int, default=0)
    args = ap.parse_args()

    in_path = Path(args.input)
    recs = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max:
        recs = recs[: args.max]
    recs.sort(key=lambda r: r["id"])

    VIZ.mkdir(parents=True, exist_ok=True)
    for rec in recs:
        stem = rec["id"].replace("train-", "train_").replace("val-", "val_").replace("test-", "test_")
        out = VIZ / f"{stem}.png"
        render(rec, out)
        print(f"  {out.name}  |  {rec['caption'][:90]}")
    print(f"{len(recs)} PNGs -> {VIZ}")


if __name__ == "__main__":
    main()
