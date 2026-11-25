"""E5: Does the Modality Gap Affect Different Semantic Concepts Differently?

Semantic categories (keyword rules applied to the 10k validation captions, subset B):
  object, attribute, spatial, scene, counting, compositional (= object + one of the others)

For each category (captions may hit several):
  * paired similarity, I2T/T2I R@1/5/10, positive-negative separation — baseline
  * same metrics after E3's centering and gap-direction interventions (fit on A)
  * relative performance change across categories

Annotation source: keyword rules over the block_07 captions (recorded in
category_annotations.csv, one mask row per sample).

Outputs: experiment_05/{category_metrics.csv, category_annotations.csv, plots/, report.md, run_info.json}
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

KEYWORDS = {
    "object": r"\b(cars?|vehicles?|buildings?|houses?|trees?|roads?|bridges?|aircraft|airplanes?|"
              r"helicopters?|ships?|boats?|trains?|towers?|dams?|reservoirs?|windmills?|"
              r"solar panels?|barns?|runways?|helipads?|pools?|fields?|crops?|tracks?|airports?|"
              r"ports?|harbors?|stadiums?|golf courses?|parking lots?|intersections?|tanks?|"
              r"chicken coops?|piles?|sheds?|warehouses?|factories?|power plants?|substations?)\b",
    "attribute": r"\b(red|blue|green|white|black|yellow|gray|grey|brown|dark|light|large|small|"
                 r"flat|curved|wide|narrow|concrete|paved|asphalt|gravel|metallic|brick|glass|wooden|"
                 r"tall|short|long|dense|sparse|varied|uniform)\b",
    "spatial": r"\b(left|right|upper|lower|top|bottom|above|below|beside|besides?|adjacent|"
               r"between|along|across|near|next to|around|surround(ed|ing)?|corners?|edges?|"
               r"center|middle|side|sides?|north|south|east|west|northeast|southeast|northwest|"
               r"southwest|boundary|boundaries?|strip|strips?|row|rows?|cluster|clusters?|line|lines?)\b",
    "scene": r"\b(urban|residential|suburban|industrial|agricultural|forests?|forest|golf course|"
             r"airport|harbor|port|stadium|desert|coastal|beach|valleys?|rivers?|lakes?|ocean|"
             r"highways?|intersection|neighborhoods?|towns?|cities?|villages?|farms?|"
             r"pastures?|plantations?|quarries?|landfills?|waste (treatment|water)?)\b",
    "counting": r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
                r"several|numerous|multiple|many|a few|few|dozens?|hundreds?|dozens|countless)\b",
}
KEYWORDS["compositional"] = None  # derived below


def assign_categories(captions: list) -> np.ndarray:
    """Return (n, 6) bool mask. Order: object, attribute, spatial, scene, counting, compositional."""
    order = ["object", "attribute", "spatial", "scene", "counting", "compositional"]
    pats = {k: re.compile(v, flags=re.IGNORECASE) for k, v in KEYWORDS.items() if v}
    masks = np.zeros((len(captions), len(order)), dtype=bool)
    for i, cap in enumerate(captions):
        hits = {k: bool(p.search(cap)) for k, p in pats.items()}
        for j, k in enumerate(order[:5]):
            masks[i, j] = hits[k]
        masks[i, 5] = hits["object"] and (hits["spatial"] or hits["attribute"] or hits["counting"])
    return masks, order


def ranks_from_sim(sim: np.ndarray):
    diag = np.diag(sim)
    r_i2t = (sim > diag[None, :]).sum(axis=0) + 1
    r_t2i = (sim.T > diag[None, :]).sum(axis=0) + 1
    return r_i2t, r_t2i


def cat_metrics(sim: np.ndarray, s: np.ndarray, r_i2t: np.ndarray, r_t2i: np.ndarray,
                mask: np.ndarray) -> dict:
    idx = np.where(mask)[0]
    if len(idx) < 10:
        return {"n": len(idx)}
    sub = sim[np.ix_(idx, np.arange(sim.shape[0]))]
    sep = s[idx].mean() - (sub.sum(axis=1) - s[idx]).mean() / (sim.shape[0] - 1)
    out = {"n": int(len(idx)), "paired_sim": float(s[idx].mean()), "separation": float(sep)}
    for k in (1, 5, 10):
        out[f"I2T_R@{k}"] = float((r_i2t[idx] <= k).mean())
        out[f"T2I_R@{k}"] = float((r_t2i[idx] <= k).mean())
    return out


def main() -> None:
    out = C.exp_dir(5)
    out.mkdir(parents=True, exist_ok=True)
    embd = C.COMMON / "embeddings"
    img, txt = np.load(embd / "img_B.npy"), np.load(embd / "txt_B.npy")
    captions = [json.loads(l)["caption"] for l in
                open(C.COMMON / "captions_eval.jsonl")]

    masks, order = assign_categories(captions)

    import pandas as pd
    ann = pd.DataFrame(masks, columns=order)
    ann.insert(0, "sample_idx", np.arange(len(captions)))
    ann.insert(1, "caption", captions)
    ann.to_csv(out / "category_annotations.csv", index=False)
    print("[E5] category sizes:", {k: int(ann[k].sum()) for k in order})

    sim = txt @ img.T
    s = np.diag(sim)
    r_i2t, r_t2i = ranks_from_sim(sim)

    # baseline metrics per category
    rows = []
    for j, cat in enumerate(order):
        row = {"condition": "baseline", "category": cat,
               **cat_metrics(sim, s, r_i2t, r_t2i, masks[:, j])}
        rows.append(row)

    # intervention metrics: reuse E3 transforms (fit on A). If E3 ran, load cached
    # transformed B embeddings; else compute here with the same code path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from experiment_03 import fit_params, apply_cond
    img_A, txt_A = np.load(embd / "img_A.npy"), np.load(embd / "txt_A.npy")
    fit = fit_params(img_A, txt_A, [0])
    for cond in ("center", "gap"):
        zi = apply_cond(img, fit, cond, is_txt=False)
        zt = apply_cond(txt, fit, cond, is_txt=True)
        sim_c = zt @ zi.T
        s_c = np.diag(sim_c)
        r_i2t_c, r_t2i_c = ranks_from_sim(sim_c)
        for j, cat in enumerate(order):
            rows.append({"condition": cond, "category": cat,
                         **cat_metrics(sim_c, s_c, r_i2t_c, r_t2i_c, masks[:, j])})

    df = pd.DataFrame(rows)
    df.to_csv(out / "category_metrics.csv", index=False)

    plots(df, order)
    report(df, order)
    C.record_run_info(out / "run_info.json", experiment=5)
    print("[E5] complete")


def plots(df, order) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = C.exp_dir(5) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    order = [c for c in order]
    base = df[df["condition"] == "baseline"].set_index("category")
    cen = df[df["condition"] == "center"].set_index("category")
    gap = df[df["condition"] == "gap"].set_index("category")
    x = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.2, base["I2T_R@1"], 0.4, label="baseline", color="#64748b")
    ax.bar(x + 0.2, gap["I2T_R@1"], 0.4, label="gap removal", color="#dc2626")
    ax.set_xticks(x, order); ax.set_ylabel("I2T R@1")
    ax.set_title("E5.1  Category-wise I2T Recall@1 (baseline vs gap removal)")
    ax.legend(); C.style_ax(ax)
    C.savefig(fig, out / "e5_01_r1_by_cat.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.2, base["paired_sim"], 0.4, label="baseline", color="#64748b")
    ax.bar(x + 0.2, gap["paired_sim"], 0.4, label="gap removal", color="#dc2626")
    ax.set_xticks(x, order); ax.set_ylabel("paired cosine sim")
    ax.set_title("E5.2  Category-wise paired similarity")
    ax.legend(); C.style_ax(ax)
    C.savefig(fig, out / "e5_02_paired_sim_by_cat.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    d_cen = (cen["I2T_R@1"] - base["I2T_R@1"]) * 100
    d_gap = (gap["I2T_R@1"] - base["I2T_R@1"]) * 100
    ax.bar(x - 0.2, d_cen, 0.4, label="Δ after centering", color="#2563eb")
    ax.bar(x + 0.2, d_gap, 0.4, label="Δ after gap removal", color="#dc2626")
    ax.axhline(0, color="#334155", lw=1)
    ax.set_xticks(x, order); ax.set_ylabel("Δ I2T R@1 (percentage points)")
    ax.set_title("E5.3/4  Category-wise performance change after interventions")
    ax.legend(); C.style_ax(ax)
    C.savefig(fig, out / "e5_03_delta_by_cat.png")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(base["separation"], base["I2T_R@1"], s=90, color="#0f172a", zorder=3)
    for i, c in enumerate(order):
        ax.annotate(c, (base.loc[c, "separation"], base.loc[c, "I2T_R@1"]),
                    xytext=(6, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel("category-wise modality separation (pos−neg sim)")
    ax.set_ylabel("I2T R@1")
    ax.set_title("E5.5  Separation vs retrieval per semantic category")
    C.style_ax(ax)
    C.savefig(fig, out / "e5_04_sep_vs_perf.png")


def report(df, order) -> None:
    out = C.exp_dir(5)
    base = df[df["condition"] == "baseline"].set_index("category")
    cen = df[df["condition"] == "center"].set_index("category")
    gap = df[df["condition"] == "gap"].set_index("category")

    table = "| category | n | paired sim | I2T R@1 | T2I R@1 | sep. | Δcenter R@1 | Δgap R@1 |\n|---|---|---|---|---|---|---|---|\n"
    for c in order:
        table += (f"| {c} | {int(base.loc[c, 'n']):,} | {base.loc[c, 'paired_sim']:.4f} | "
                  f"{base.loc[c, 'I2T_R@1']:.4f} | {base.loc[c, 'T2I_R@1']:.4f} | "
                  f"{base.loc[c, 'separation']:.4f} | "
                  f"{(cen.loc[c, 'I2T_R@1'] - base.loc[c, 'I2T_R@1']):+.4f} | "
                  f"{(gap.loc[c, 'I2T_R@1'] - base.loc[c, 'I2T_R@1']):+.4f} |\n")

    best = base["I2T_R@1"].idxmax()
    worst = base["I2T_R@1"].idxmin()
    most_delta = (gap["I2T_R@1"] - base["I2T_R@1"]).idxmax()
    least_delta = (gap["I2T_R@1"] - base["I2T_R@1"]).idxmin()

    txt = f"""# Experiment 5 — Semantic Heterogeneity of the Modality Gap

**Categories** (keyword rules over block_07 captions; full per-sample masks in
`category_annotations.csv`; a caption may belong to several categories):

| category | rule (abbreviated) |
|---|---|
| object | car, building, road, bridge, aircraft, helipad, golf course, parking lot, … |
| attribute | red, green, white, flat, curved, large, dense, … |
| spatial | left, right, beside, adjacent, between, along, surrounding, corner, … |
| scene | urban, residential, agricultural, forest, harbor, desert, … |
| counting | one … ten, several, numerous, multiple, a few, … |
| compositional | object + (spatial OR attribute OR counting) |

## Results (10k validation subset B)

{table}
* Highest baseline I2T R@1: **{best}** ({base.loc[best, 'I2T_R@1']:.3f}); lowest: **{worst}** ({base.loc[worst, 'I2T_R@1']:.3f}).
* Most affected by gap-direction removal: **{most_delta}** ({(gap.loc[most_delta, 'I2T_R@1'] - base.loc[most_delta, 'I2T_R@1']):+.4f});
  least: **{least_delta}** ({(gap.loc[least_delta, 'I2T_R@1'] - base.loc[least_delta, 'I2T_R@1']):+.4f}).

## Figures
* `plots/e5_01_r1_by_cat.png` — category-wise R@1.
* `plots/e5_02_paired_sim_by_cat.png` — category-wise paired similarity.
* `plots/e5_03_delta_by_cat.png` — Δ after centering / gap removal.
* `plots/e5_04_sep_vs_perf.png` — separation vs performance scatter.
"""
    (out / "report.md").write_text(txt)


if __name__ == "__main__":
    main()
