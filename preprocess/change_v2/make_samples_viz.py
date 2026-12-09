"""Build a curated before|after + caption montage from the v2 pilot final set
(for user review). One montage: changed examples per type; one: NOCHANGE examples."""
import json, sys, textwrap
from pathlib import Path
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, IMG, FINAL

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f_meta = ImageFont.truetype(FONT, 13)
f_cap = ImageFont.truetype(FONT, 14)
f_head = ImageFont.truetype(FONTB, 17)
f_small = ImageFont.truetype(FONT, 11)

COLW, IMGH = 520, 256
TEXT_H = 118
CELL_W = COLW + 16
CELL_H = IMGH + TEXT_H + 10


def load_combo(before_path, after_path):
    b = Image.open(before_path).convert("RGB")
    a = Image.open(after_path).convert("RGB")
    combo = Image.new("RGB", (b.width + a.width + 6, max(b.height, a.height)), (220, 30, 30))
    combo.paste(b, (0, 0))
    combo.paste(a, (b.width + 6, 0))
    return combo.resize((COLW, IMGH))


def draw_cell(M, x, y, title, combo, cap, meta):
    M.paste(combo, (x, y))
    d = ImageDraw.Draw(M)
    d.text((x + 2, y + IMGH + 2), title, font=f_head, fill=(180, 30, 30))
    ty = y + IMGH + 24
    for line in textwrap.wrap(cap, 78)[:3]:
        d.text((x + 2, ty), line, font=f_cap, fill=(20, 20, 20))
        ty += 17
    d.text((x + 2, y + IMGH + TEXT_H - 16), meta, font=f_small, fill=(90, 90, 90))


def make_grid(caption_rows, cells, outp, cols=3):
    rows_n = (len(cells) + cols - 1) // cols
    W = 20 + cols * CELL_W + 10
    H = 60 + rows_n * CELL_H + 10
    M = Image.new("RGB", (W, H), (245, 245, 245))
    d = ImageDraw.Draw(M)
    d.text((20, 14), caption_rows, font=f_head, fill=(10, 10, 10))
    for i, (r, combo) in enumerate(cells):
        x = 20 + (i % cols) * CELL_W
        y = 60 + (i // cols) * CELL_H
        meta = (f"type={r['ctype']}  |  loc={r.get('location','')}  |  {r['before_year']}->{r['after_year']}  "
                f"|  region={r.get('region_id','?')}  |  pixdiff={r.get('pixdiff','?')}")
        draw_cell(M, x, y, r["ctype"], combo, r["caption"], meta)
    M.save(outp)
    print("saved", outp)


def main():
    final = []
    for split in ("train", "val", "test"):
        p = FINAL / f"{split}.jsonl"
        if p.exists():
            final += [json.loads(l) for l in open(p)]
    print(f"final rows: {len(final)}")

    # pick 2 per type (largest pixdiff = clearest change)
    bytype = defaultdict(list)
    for r in final:
        bytype[r["ctype"]].append(r)
    cells = []
    for t in ["new building", "deforestation", "new trees planted", "new road",
              "new water body", "new parking lot or infrastructure", "new mining or quarry"]:
        lst = sorted(bytype.get(t, []), key=lambda r: -r.get("pixdiff", 0))[:2]
        for r in lst:
            cells.append((r, load_combo(r["before"], r["after"])))
    make_grid("v2 change dataset — PILOT samples (before | after, red bar = boundary)", cells,
              Path("/home/susanket/esri-vlm/viz/v2_change_samples.png"))

    # NOCHANGE examples with high pixel diff (the tricky rejections)
    det = [json.loads(l) for l in open(OUT / "detected.jsonl")]
    no = [r for r in det if not r["changed"]]
    import numpy as np
    from PIL import Image as I
    def pd(pid):
        b = np.asarray(I.open(IMG / f"{pid}_before.png").convert("L").resize((64, 64)), dtype=np.int16)
        a = np.asarray(I.open(IMG / f"{pid}_after.png").convert("L").resize((64, 64)), dtype=np.int16)
        return float(np.abs(b - a).mean())
    for r in no:
        r["pixdiff"] = pd(r["pair_id"])
    no = sorted(no, key=lambda r: -r["pixdiff"])[:6]
    cells2 = []
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(OUT / "candidate_pairs.jsonl")}
    for r in no:
        p = pairs[r["pair_id"]]
        combo = load_combo(str(IMG / f"{r['pair_id']}_before.png"), str(IMG / f"{r['pair_id']}_after.png"))
        meta = (f"4B verdict = NOCHANGE   |   {p['before_year']}->{p['after_year']}   |   pixdiff={r['pixdiff']:.1f}   "
                f"|   {r['raw'][:60]!r}")
        cells2.append(({"ctype": "NOCHANGE (rejected by 4B filter)", "caption":
                        "Rejected as non-structural (seasonal / lighting / vegetation). "
                        "Check: is the rejection correct?", "pixdiff": r["pixdiff"],
                        "before_year": p["before_year"], "after_year": p["after_year"],
                        "region_id": "?"}, combo))
    make_grid("v2 change dataset — NOCHANGE rejections with HIGHEST pixel-diff (are these correct rejections?)",
              cells2, Path("/home/susanket/esri-vlm/viz/v2_nochange_rejections.png"))


if __name__ == "__main__":
    main()
