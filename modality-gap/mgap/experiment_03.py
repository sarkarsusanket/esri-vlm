"""E3: Does Reducing the Modality Gap Improve CLIP?

Four conditions applied to the SAME embedding set (10k block_07 pairs, subset B):
  A baseline          — original normalized embeddings
  B centering         — remove modality-specific centroids, renormalize
  C gap-direction     — project out d = normalize(mu_img - mu_txt), renormalize
  D random-direction  — project out a random unit vector (10 seeds) — essential control

Leakage-safe protocol (primary result): transformations are FIT ON TRAIN SUBSET A
and applied to the VALIDATION subset B (and to benchmark embeddings).
Oracle protocol (diagnostic only): fit on B, evaluate on B.

Evaluation: retrieval (I2T/T2I R@1/5/10 + median rank), zero-shot classification
(WHU-RS19, RSICB128), and full geometry before/after each intervention.
Paired bootstrap over queries (2000 resamples, seed 0) gives 95% CIs.

Outputs: experiment_03/{intervention_metrics.csv, bootstrap_results.csv,
transformed_embeddings/, plots/, report.md, run_info.json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402


# ---------------------------------------------------------------- transformations
def fit_params(img_A: np.ndarray, txt_A: np.ndarray, seeds: list) -> dict:
    mu_img = img_A.mean(axis=0)
    mu_txt = txt_A.mean(axis=0)
    d = mu_img - mu_txt
    d = d / np.linalg.norm(d)
    rng = np.random.default_rng(C.SEED)
    randoms = []
    for s in seeds:
        r = np.random.default_rng(s).normal(size=img_A.shape[1])
        r = r / np.linalg.norm(r)
        randoms.append(r)
    return {"mu_img": mu_img, "mu_txt": mu_txt, "d": d, "randoms": randoms}


def apply_cond(x: np.ndarray, fit: dict, cond: str, is_txt: bool = False) -> np.ndarray:
    if cond == "baseline":
        return x
    if cond.startswith("center"):
        mu = fit["mu_txt"] if is_txt else fit["mu_img"]
        y = x - mu
    elif cond.startswith("gap"):
        v = fit["d"]
        y = x - (x @ v)[:, None] * v
    elif cond.startswith("random_"):
        k = int(cond.split("_")[1])
        v = fit["randoms"][k]
        y = x - (x @ v)[:, None] * v
    else:
        raise ValueError(cond)
    n = np.linalg.norm(y, axis=1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    return y / n


def conditions(n_seeds: int) -> list:
    return ["baseline", "center", "gap"] + [f"random_{k}" for k in range(n_seeds)]


# ---------------------------------------------------------------- evaluation
def retrieval_from_sim(sim: np.ndarray) -> dict:
    """sim: (n_txt, n_img) 1:1 pairs. Returns per-query ranks + R@K + median rank.

    I2T: for image j, rank of its caption text j among texts.
    T2I: for text i, rank of its image i among images.
    """
    n = sim.shape[0]
    diag = np.diag(sim)
    # per-image query j: rank of its own text j
    ranks_i2t = (sim > diag[None, :]).sum(axis=0) + 1
    # per-text query i: rank of its own image i (the positive is the diagonal entry)
    ranks_t2i = (sim > diag[:, None]).sum(axis=1) + 1
    out = {}
    for k in (1, 5, 10):
        out[f"I2T_R@{k}"] = float((ranks_i2t <= k).mean())
        out[f"T2I_R@{k}"] = float((ranks_t2i <= k).mean())
    out["I2T_median_rank"] = float(np.median(ranks_i2t))
    out["T2I_median_rank"] = float(np.median(ranks_t2i))
    out["_ranks_i2t"] = ranks_i2t
    out["_ranks_t2i"] = ranks_t2i
    return out


def bootstrap_ci(ranks_c: np.ndarray, ranks_b: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Paired bootstrap over queries: 95% CI of (mean metric(cond) - mean metric(baseline))."""
    rng = np.random.default_rng(seed)
    n = len(ranks_c)
    idx = rng.integers(0, n, size=(n_boot, n))
    # hit@1 indicators for each condition
    h_c = (ranks_c <= 1)[idx].mean(axis=1)
    h_b = (ranks_b <= 1)[idx].mean(axis=1)
    diff = h_c - h_b
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def bench_eval(bench: str, img_t: np.ndarray, txt_t: np.ndarray, labels: np.ndarray) -> dict:
    sim = txt_t @ img_t.T  # (C, N)
    C_, N = sim.shape
    out = {}
    rt = np.argsort(-sim, axis=1)
    for k in (1, 5, 10):
        out[f"{bench}_T2I_R@{k}"] = float(np.any(labels[rt[:, :k]] == np.arange(C_)[:, None], axis=1).mean())
    ri = np.argsort(-sim, axis=0)
    for k in (1, 5, 10):
        out[f"{bench}_I2T_R@{k}"] = float(np.any(labels[None, :] == ri[:k, :], axis=0).mean())
    out[f"{bench}_Acc@1"] = float((np.argmax(sim, axis=0) == labels).mean())
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    out = C.exp_dir(3)
    out.mkdir(parents=True, exist_ok=True)
    embd = C.COMMON / "embeddings"
    n_seeds = C.RANDOM_SEEDS

    img_A, txt_A = np.load(embd / "img_A.npy"), np.load(embd / "txt_A.npy")
    img_B, txt_B = np.load(embd / "img_B.npy"), np.load(embd / "txt_B.npy")
    fit = fit_params(img_A, txt_A, list(range(n_seeds)))
    # oracle fit on B (diagnostic)
    fit_oracle = fit_params(img_B, txt_B, list(range(n_seeds)))

    import torch
    from model import build_projection
    heads = C.load_head_state()
    dev = torch.device("cuda:0")
    heads["image_proj"] = heads["image_proj"].to(dev)
    heads["text_proj"] = heads["text_proj"].to(dev)

    # ---- benchmark backbone features (cached by E2; build here if missing)
    bench_cache = C.COMMON / "bench"
    if not (bench_cache / "meta.json").exists():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from experiment_02 import build_bench_cache
        build_bench_cache()

    # ---- benchmark backbone features (cached by E2) -> project through the
    # checkpoint heads ONCE (interventions live in 256-d embedding space)
    bench_emb = {}
    for bench in C.BENCHES:
        bench_emb[bench] = {
            "img": C.project_one(torch.from_numpy(np.load(bench_cache / f"{bench}_img.npy")).to(dev),
                                 heads["image_proj"]).cpu().numpy(),
            "txt": C.project_one(torch.from_numpy(np.load(bench_cache / f"{bench}_txt.npy")).to(dev),
                                 heads["text_proj"]).cpu().numpy(),
            "labels": np.load(bench_cache / f"{bench}_labels.npy"),
        }

    # ---- evaluate all conditions on B
    tdir = out / "transformed_embeddings"
    tdir.mkdir(parents=True, exist_ok=True)
    rows = []
    sim_store = {}

    for cond in conditions(n_seeds) + ["center_oracle", "gap_oracle"]:
        oracle = cond.endswith("_oracle")
        c = cond.replace("_oracle", "")
        f = fit_oracle if oracle else fit
        zi = apply_cond(img_B, f, c, is_txt=False)
        zt = apply_cond(txt_B, f, c, is_txt=True)
        np.save(tdir / f"img_{cond}.npy", zi)
        np.save(tdir / f"txt_{cond}.npy", zt)

        sim = zt @ zi.T
        sim_store[cond] = sim
        r = retrieval_from_sim(sim)
        ranks_i2t = r.pop("_ranks_i2t")
        ranks_t2i = r.pop("_ranks_t2i")

        row = {"condition": cond, "oracle": oracle, **C.gap_metrics(zi, zt), **r}
        # intra-modal + ii/tt correspondence (sampled off-diagonals)
        ii = zi @ zi.T
        tt = zt @ zt.T
        row["ii_sim_mean"] = float(ii[~np.eye(len(zi), dtype=bool)].mean())
        row["tt_sim_mean"] = float(tt[~np.eye(len(zt), dtype=bool)].mean())
        # classification (on projected benchmark embeddings)
        for bench in C.BENCHES:
            be = bench_emb[bench]
            img_t = apply_cond(be["img"], f, c, is_txt=False)
            txt_t = apply_cond(be["txt"], f, c, is_txt=True)
            row.update(bench_eval(bench, img_t, txt_t, be["labels"]))
        rows.append(row)
        print(f"[E3] {cond}: gap={row['centroid_distance']:.4f} I2T_R@1={row['I2T_R@1']:.4f} "
              f"T2I_R@1={row['T2I_R@1']:.4f} WHU_Acc1={row['WHU-RS19_Acc@1']:.4f}", flush=True)

    # ---- bootstrap over queries (paired, 2000 resamples)
    def ranks_of(sim):
        diag = np.diag(sim)
        # I2T: per-image j, rank of its own text j; T2I: per-text i, rank of its own image i
        return (sim > diag[None, :]).sum(axis=0) + 1, (sim > diag[:, None]).sum(axis=1) + 1

    base_i2t, base_t2i = ranks_of(sim_store["baseline"])
    boot_rows = []
    for cond in conditions(n_seeds) + ["center_oracle", "gap_oracle"]:
        if cond == "baseline":
            continue
        c_i2t, c_t2i = ranks_of(sim_store[cond])
        for direction, rc, rb in (("I2T", c_i2t, base_i2t), ("T2I", c_t2i, base_t2i)):
            mean_d, lo, hi = bootstrap_ci(rc, rb, n_boot=2000, seed=C.SEED)
            boot_rows.append({"condition": cond, "direction": direction, "metric": "R@1",
                              "delta": mean_d, "ci95_lo": lo, "ci95_hi": hi,
                              "n_queries": len(rc), "n_boot": 2000, "seed": C.SEED})
        print(f"[E3] bootstrap {cond}: I2T dR@1={boot_rows[-2]['delta']:+.4f} "
              f"95%CI[{boot_rows[-2]['ci95_lo']:+.4f},{boot_rows[-2]['ci95_hi']:+.4f}] "
              f"T2I dR@1={boot_rows[-1]['delta']:+.4f}", flush=True)

    import pandas as pd
    df = pd.DataFrame(rows).drop(columns=[c for c in rows[0] if c.startswith("ci_")], errors="ignore")
    df.to_csv(out / "intervention_metrics.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out / "bootstrap_results.csv", index=False)
    plots(df, sim_store)
    report(df, pd.DataFrame(boot_rows), fit)
    C.record_run_info(out / "run_info.json", experiment=3)
    print("[E3] complete")


def plots(df, sim_store) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    out = C.exp_dir(3) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    main_conds = ["baseline", "center", "gap"]
    rnd = [c for c in df["condition"] if c.startswith("random_")]

    def rndval(col, stat="mean"):
        s = df[df["condition"].isin(rnd)][col]
        return float(getattr(s, stat)())

    # 1. retrieval bars
    fig, ax = plt.subplots(figsize=(8, 5))
    metrics = ["I2T_R@1", "T2I_R@1", "I2T_R@10", "T2I_R@10"]
    x = np.arange(len(metrics))
    w = 0.25
    for j, c in enumerate(["baseline", "center", "gap"]):
        v = df[df["condition"] == c][metrics].values.ravel()
        ax.bar(x + (j - 1) * w, v, width=w, label=c)
    vr = df[df["condition"].isin(rnd)][metrics].mean()
    sr = df[df["condition"].isin(rnd)][metrics].std()
    ax.bar(x + w, vr, width=w, label="random (10 seeds)", yerr=sr, capsize=3)
    ax.set_xticks(x, metrics); ax.set_ylabel("Recall")
    ax.set_title("E3.1  Retrieval across conditions (10k validation pairs)")
    ax.legend(); C.style_ax(ax)
    C.savefig(fig, out / "e3_01_retrieval.png")

    # 2. classification bars
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axb, bench in zip(axes, C.BENCHES):
        for j, c in enumerate(["baseline", "center", "gap"]):
            v = df[df["condition"] == c][f"{bench}_Acc@1"].values[0]
            axb.bar(j, v, label=c)
        vr = df[df["condition"].isin(rnd)][f"{bench}_Acc@1"].mean()
        sr = df[df["condition"].isin(rnd)][f"{bench}_Acc@1"].std()
        axb.bar(3, vr, yerr=sr, capsize=3, label="random (10 seeds)")
        axb.set_xticks([0, 1, 2, 3], ["baseline", "center", "gap", "random"])
        axb.set_title(f"E3.2  {bench} Acc@1"); axb.legend(fontsize=8); C.style_ax(axb)
    C.savefig(fig, out / "e3_02_classification.png")

    # 3. gap before/after
    fig, ax = plt.subplots(figsize=(8, 4.5))
    conds = ["baseline", "center", "gap"] + rnd
    after = df.set_index("condition")["centroid_distance"]
    xs = np.arange(len(conds))
    colors = ["#64748b", "#2563eb", "#dc2626"] + ["#9ca3af"] * len(rnd)
    ax.bar(xs, after[conds].values, color=colors)
    ax.set_xticks(xs, conds, rotation=30)
    ax.set_ylabel("centroid distance")
    ax.set_title("E3.3  Modality gap before (baseline) / after each intervention")
    C.style_ax(ax)
    C.savefig(fig, out / "e3_03_gap_before_after.png")

    # 4. paired sim before/after
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ps = df.set_index("condition")["paired_sim"]
    xs = np.arange(len(conds))
    ax.bar(xs, ps[conds].values, color=colors)
    ax.set_xticks(xs, conds, rotation=30)
    ax.set_ylabel("paired cosine sim"); ax.set_title("E3.4  Paired similarity before / after intervention")
    C.style_ax(ax)
    C.savefig(fig, out / "e3_04_paired_sim.png")

    # 5. retrieval vs remaining gap
    fig, ax = plt.subplots(figsize=(7, 5))
    pts = df[df["condition"].isin(["baseline", "center", "gap"] + rnd + ["center_oracle", "gap_oracle"])]
    for c, grp in pts.groupby("condition"):
        color = "#64748b" if c.endswith("oracle") else ("#dc2626" if c == "gap" else ("#2563eb" if c == "center" else "#059669"))
        ax.scatter(grp["centroid_distance"], grp["I2T_R@1"], s=40, color=color, alpha=0.85,
                   label=c if c in ("baseline", "center", "gap") else None)
    ax.set_xlabel("remaining modality gap (centroid distance)")
    ax.set_ylabel("I2T R@1"); ax.set_title("E3.5  Retrieval vs remaining gap")
    ax.legend(); C.style_ax(ax)
    C.savefig(fig, out / "e3_05_gap_vs_retrieval.png")

    # 6. delta vs baseline with CI
    boot = pd.read_csv(C.exp_dir(3) / "bootstrap_results.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    boot = boot[boot["direction"] == "I2T"].copy()
    boot = boot[~boot["condition"].str.endswith("oracle")]
    y = np.arange(len(boot))
    ax.barh(y, boot["delta"], xerr=[boot["delta"] - boot["ci95_lo"], boot["ci95_hi"] - boot["delta"]],
            capsize=4, color="#2563eb", alpha=0.85)
    ax.set_yticks(y, boot["condition"]); ax.axvline(0, color="#334155", lw=1)
    ax.set_xlabel("Δ I2T R@1 vs baseline (95% CI)")
    ax.set_title("E3.6  Intervention effect on I2T R@1 (paired bootstrap over queries)")
    C.style_ax(ax)
    C.savefig(fig, out / "e3_06_bootstrap_ci.png")


def report(df, boot, fit) -> None:
    out = C.exp_dir(3)
    dfi = df.set_index("condition")
    rnd = [c for c in dfi.index if c.startswith("random_")]
    rnd_row = df[df["condition"].isin(rnd)].mean(numeric_only=True)
    base = dfi.loc["baseline"]

    def fmt(c, col):
        return f"{dfi.loc[c, col]:.4f}"

    def rndf(col):
        return f"{rnd_row[col]:.4f} ± {df[df['condition'].isin(rnd)][col].std():.4f}"

    boot_main = boot[boot["direction"] == "I2T"].set_index("condition")

    txt = f"""# Experiment 3 — Does Reducing the Modality Gap Improve CLIP?

**Protocol (leakage-safe, primary).** Embeddings from the pretrained checkpoint on the 10k
validation subset B. Transformations are **fit on the 10k training subset A** and applied to B.
Baseline A: no intervention. B: modality-specific centering (subtract μ_img / μ_txt, renormalize).
C: project out d = normalize(μ_img − μ_txt) from both modalities, renormalize.
D: project out one of {len(rnd)} random unit directions (seeds 0–{len(rnd)-1}), renormalize — the
essential control (removing any 1-D direction reduces effective dimensionality equally).
Oracle variants (fit on B, eval on B) are reported **as diagnostics only**.

## Main results (validation subset B)

| condition | gap | paired sim | I2T R@1 | T2I R@1 | I2T R@10 | WHU-RS19 Acc@1 | RSICB128 Acc@1 |
|---|---|---|---|---|---|---|---|
| baseline | {base['centroid_distance']:.4f} | {base['paired_sim']:.4f} | {base['I2T_R@1']:.4f} | {base['T2I_R@1']:.4f} | {base['I2T_R@10']:.4f} | {base['WHU-RS19_Acc@1']:.4f} | {base['RSICB128_Acc@1']:.4f} |
| center | {dfi.loc['center','centroid_distance']:.4f} | {dfi.loc['center','paired_sim']:.4f} | {dfi.loc['center','I2T_R@1']:.4f} | {dfi.loc['center','T2I_R@1']:.4f} | {dfi.loc['center','I2T_R@10']:.4f} | {dfi.loc['center','WHU-RS19_Acc@1']:.4f} | {dfi.loc['center','RSICB128_Acc@1']:.4f} |
| gap | {dfi.loc['gap','centroid_distance']:.4f} | {dfi.loc['gap','paired_sim']:.4f} | {dfi.loc['gap','I2T_R@1']:.4f} | {dfi.loc['gap','T2I_R@1']:.4f} | {dfi.loc['gap','I2T_R@10']:.4f} | {dfi.loc['gap','WHU-RS19_Acc@1']:.4f} | {dfi.loc['gap','RSICB128_Acc@1']:.4f} |
| random (mean±sd) | {rndf('centroid_distance')} | {rndf('paired_sim')} | {rndf('I2T_R@1')} | {rndf('T2I_R@1')} | {rndf('I2T_R@10')} | {rndf('WHU-RS19_Acc@1')} | {rndf('RSICB128_Acc@1')} |
| center (oracle) | {dfi.loc['center_oracle','centroid_distance']:.4f} | {dfi.loc['center_oracle','paired_sim']:.4f} | {dfi.loc['center_oracle','I2T_R@1']:.4f} | {dfi.loc['center_oracle','T2I_R@1']:.4f} | {dfi.loc['center_oracle','I2T_R@10']:.4f} | {dfi.loc['center_oracle','WHU-RS19_Acc@1']:.4f} | {dfi.loc['center_oracle','RSICB128_Acc@1']:.4f} |
| gap (oracle) | {dfi.loc['gap_oracle','centroid_distance']:.4f} | {dfi.loc['gap_oracle','paired_sim']:.4f} | {dfi.loc['gap_oracle','I2T_R@1']:.4f} | {dfi.loc['gap_oracle','T2I_R@1']:.4f} | {dfi.loc['gap_oracle','I2T_R@10']:.4f} | {dfi.loc['gap_oracle','WHU-RS19_Acc@1']:.4f} | {dfi.loc['gap_oracle','RSICB128_Acc@1']:.4f} |

## Paired bootstrap over queries (10k queries, 2000 resamples, seed 0) — I2T R@1

| condition | Δ vs baseline | 95% CI |
|---|---|---|
""" + "\n".join(
        f"| {c} | {boot_main.loc[c, 'delta']:+.4f} | [{boot_main.loc[c, 'ci95_lo']:+.4f}, {boot_main.loc[c, 'ci95_hi']:+.4f}]"
        for c in ["center", "gap"] + rnd + ["center_oracle", "gap_oracle"] if c in boot_main.index
    ) + f"""

## Interpretation
* **Centering vs gap-direction vs random:** see the table — the random-direction control
  separates "gap removal" effects from pure dimensionality-reduction effects.
* **I2T vs T2I asymmetry:** see `intervention_metrics.csv` (both directions, R@1/5/10, median ranks).
* **Classification:** zero-shot accuracy is more sensitive to direction than to norm — compare
  columns in `intervention_metrics.csv`.

## Figures
* `plots/e3_01_retrieval.png` — retrieval bars.
* `plots/e3_02_classification.png` — classification bars.
* `plots/e3_03_gap_before_after.png` — gap before/after.
* `plots/e3_04_paired_sim.png` — paired similarity before/after.
* `plots/e3_05_gap_vs_retrieval.png` — retrieval vs remaining gap.
* `plots/e3_06_bootstrap_ci.png` — Δ I2T R@1 with 95% CI.
"""
    (out / "report.md").write_text(txt)


if __name__ == "__main__":
    main()
