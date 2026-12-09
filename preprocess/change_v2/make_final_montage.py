"""Diverse sample montage from the FINAL v2 dataset (train split).
Picks examples across (type, direction, region) to show breadth + quality."""
import json, sys, textwrap, random
from pathlib import Path
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, FINAL

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f_meta = ImageFont.truetype(FONT, 12)
f_cap = ImageFont.truetype(FONT, 13)
f_head = ImageFont.truetype(FONTB, 15)

COLW, IMGH = 500, 250
TEXT_H = 120
CELL_W = COLW + 14
CELL_H = IMGH + TEXT_H + 8


def load_combo(before_path, after_path):
    b = Image.open(before_path).convert("RGB")
    a = Image.open(after_path).convert("RGB")
    combo = Image.new("RGB", (b.width + a.width + 6, max(b.height, a.height)), (220, 30, 30))
    combo.paste(b, (0, 0)); combo.paste(a, (b.width + 6, 0))
    return combo.resize((COLW, IMGH))


def main(n_per_combo=1, max_cells=24, seed=1):
    rows = [json.loads(l) for l in open(FINAL / "train.jsonl")]
    print(f"final train rows: {len(rows):,}")
    random.seed(seed)
    # group by (type, direction)
    bytd = defaultdict(list)
    for r in rows:
        bytd[(r["type"], r["direction"])].append(r)
    # pick top combos by size, then sample diverse regions
    combos = sorted(bytd.items(), key=lambda x: -len(x[1]))[:12]
    cells = []
    for (t, d), lst in combos:
        # pick n_per_combo from distinct regions
        byreg = defaultdict(list)
        for r in lst:
            byreg[r["region_id"]].append(r)
        regs = list(byreg.keys())
        random.shuffle(regs)
        for reg in regs[:n_per_combo * 2]:
            r = random.choice(byreg[reg])
            cells.append((t, d, r))
            if len(cells) >= max_cells:
                break
        if len(cells) >= max_cells:
            break
    # render
    cols = 3
    rows_n = (len(cells) + cols - 1) // cols
    W = 20 + cols * CELL_W + 10
    H = 50 + rows_n * CELL_H + 10
    M = Image.new("RGB", (W, H), (246, 246, 246))
    dd = ImageDraw.Draw(M)
    dd.text((20, 12), "v2 FINAL dataset — diverse samples (before | after). type+direction, region, years, pixdiff",
            font=f_head, fill=(10, 10, 10))
    for i, (t, d, r) in enumerate(cells):
        x = 20 + (i % cols) * CELL_W
        y = 50 + (i // cols) * CELL_H
        combo = load_combo(r["before"], r["after"])
        M.paste(combo, (x, y))
        dd.text((x + 2, y + IMGH + 2), f"{t} · {d}", font=f_head, fill=(170, 30, 30))
        ty = y + IMGH + 22
        for line in textwrap.wrap(r["caption"], 74)[:3]:
            dd.text((x + 2, ty), line, font=f_cap, fill=(20, 20, 20))
            ty += 16
        meta = f"{r['region_id']}  |  {r['before_year']}->{r['after_year']}  |  pixdiff={r['pixdiff']}  |  loc={r.get('location','')}"
        dd.text((x + 2, y + IMGH + TEXT_H - 14), meta, font=f_meta, fill=(100, 100, 100))
    outp = OUT / "final_montage.png"
    M.save(outp)
    # copy to viz/
    viz = Path("/home/susanket/esri-vlm/viz/v2_final_samples.png")
    M.save(viz)
    print("saved", outp, "and", viz)


if __name__ == "__main__":
    main()
