"""Render comparison PNGs: VLM image-captioning vs VQA-derived caption.

One PNG per sample: before/after pair, then (1) the VLM free paragraph
(written from the images alone), (2) the original VQA, (3) the VQA-derived
single-fact caption — so the coverage gap can be judged at a glance.
Outputs -> /home/susanket/esri-vlm/viz/data-change/ (vlm_*.png)

Usage:
    python make_viz_vlm.py \
        --vlm  /data/susanket/vlm/data-change/captions/vlm_test_sample20.jsonl \
        --vqa  /data/susanket/vlm/data-change/vqa_test_sample20.jsonl \
        --cap  /data/susanket/vlm/data-change/captions/captions_test_sample20.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from make_viz import W_IMG, PAD, GAP, TEXT_W, font, wrap

VIZ = Path("/home/susanket/esri-vlm/viz/data-change")
F_HEAD = font(22, bold=True)
F_LBL = font(15, bold=True)
F_TXT = font(15)
LH = F_TXT.getbbox("Ag")[3] - F_TXT.getbbox("Ag")[1] + 6
WIDTH = TEXT_W - PAD * 2
SCRATCH = Image.new("RGB", (10, 10))
SD = ImageDraw.Draw(SCRATCH)


def text_h(text: str) -> int:
    return max(1, len(wrap(SD, text, F_TXT, WIDTH))) * LH


def label(d: ImageDraw.ImageDraw, y: int, text: str, color: str) -> int:
    d.text((PAD + 10, y + 6), text, font=F_LBL, fill=color)
    return y + 6 + 24


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--vqa", required=True)
    ap.add_argument("--cap", required=True)
    args = ap.parse_args()

    vlm = {r["id"]: r for r in map(json.loads, open(args.vlm))}
    vqa = {r["id"]: r for r in map(json.loads, open(args.vqa))}
    cap = {r["id"]: r for r in map(json.loads, open(args.cap))}
    ids = sorted(set(vlm) & set(vqa) & set(cap))
    print(f"{len(ids)} samples")

    VIZ.mkdir(parents=True, exist_ok=True)
    for rid in ids:
        v, q, c = vlm[rid], vqa[rid], cap[rid]
        before = Image.open(q["before"]).convert("RGB").resize((W_IMG, W_IMG), Image.LANCZOS)
        after = Image.open(q["after"]).convert("RGB").resize((W_IMG, W_IMG), Image.LANCZOS)

        vlm_h = text_h(v["vlm_caption"]) + 30
        vqa_text = (
            f"Q:  {q['question']}\n"
            f"A:  {'Yes' if q['answer_resolved'] == 'yes' else 'No' if q['answer_resolved'] == 'no' else q['answer_resolved']}"
        )
        vqa_h = text_h(vqa_text) + 30
        cap_h = text_h(c["caption"]) + 30

        H = PAD + 30 + GAP + W_IMG + GAP + vlm_h + 12 + vqa_h + 12 + cap_h + PAD
        canvas = Image.new("RGB", (TEXT_W, H), "white")
        d = ImageDraw.Draw(canvas)

        d.text((PAD, PAD), f"{rid}   [{q['answer_type']}]", font=F_HEAD, fill="#111")

        y0 = PAD + 30 + GAP
        d.text((PAD, y0 - 20), "before", font=F_LBL, fill="#0066cc")
        d.text((PAD + W_IMG + GAP, y0 - 20), "after", font=F_LBL, fill="#cc5500")
        canvas.paste(before, (PAD, y0))
        canvas.paste(after, (PAD + W_IMG + GAP, y0))

        # 1) VLM paragraph (star of the show)
        y = y0 + W_IMG + GAP
        d.rectangle([PAD, y, TEXT_W - PAD, y + vlm_h], outline="#7a3fd1", width=2)
        ty = label(d, y, "VLM caption (qwen3.5 looked at the images)", "#5a2fb0")
        for ln in wrap(SD, v["vlm_caption"], F_TXT, WIDTH):
            d.text((PAD + 10, ty), ln, font=F_TXT, fill="#111")
            ty += LH
        y += vlm_h + 12

        # 2) original VQA
        d.rectangle([PAD, y, TEXT_W - PAD, y + vqa_h], outline="#bbbbbb", width=1)
        ty = label(d, y, "Original VQA (single fact)", "#444")
        for ln in wrap(SD, vqa_text, F_TXT, WIDTH):
            d.text((PAD + 10, ty), ln, font=F_TXT, fill="#222")
            ty += LH
        y += vqa_h + 12

        # 3) VQA-derived caption
        d.rectangle([PAD, y, TEXT_W - PAD, y + cap_h], outline="#2a9d2a", width=2)
        ty = label(d, y, "Caption from VQA only (qwen3.5)", "#1a7d1a")
        for ln in wrap(SD, c["caption"], F_TXT, WIDTH):
            d.text((PAD + 10, ty), ln, font=F_TXT, fill="#111")
            ty += LH

        out = VIZ / f"vlm_{rid.replace('-', '_')}.png"
        canvas.save(out)
        print(f"  {out.name}  vlm={len(v['vlm_caption'])}ch  vqa-cap={len(c['caption'])}ch")
    print(f"-> {VIZ}")


if __name__ == "__main__":
    main()
