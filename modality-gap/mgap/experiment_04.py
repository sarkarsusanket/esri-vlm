"""E4: Is the Gap Concentrated Along One Direction?

Using the 10k validation subset B (embeddings from the pretrained checkpoint):
  1. Project all image/text embeddings onto the gap direction d; distribution + separation
     (Cohen's d, KS statistic, linear modality-classification accuracy).
  2. Modality-classifier accuracy vs number of projection dimensions (random subspaces).
  3. Gap-direction vs random-direction retrieval reduction (reuses E3 results when available).
  4. Dot-product decomposition: sim = (img·d)(txt·d) + orthogonal_component.

Outputs: experiment_04/{projection_metrics.csv, plots/, report.md, run_info.json}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    n1, n2 = len(a), len(b)
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    sp = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    return float((a.mean() - b.mean()) / sp)


def modality_acc(X_img: np.ndarray, X_txt: np.ndarray, k_folds: int = 5, seed: int = C.SEED) -> float:
    """5-fold CV logistic-regression accuracy separating image vs text embeddings."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    X = np.vstack([X_img, X_txt])
    y = np.concatenate([np.zeros(len(X_img)), np.ones(len(X_txt))])
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
    accs = []
    for tr, te in skf.split(X, y):
        m = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], y[tr])
        accs.append(m.score(X[te], y[te]))
    return float(np.mean(accs))


def main() -> None:
    out = C.exp_dir(4)
    out.mkdir(parents=True, exist_ok=True)
    embd = C.COMMON / "embeddings"
    img, txt = np.load(embd / "img_B.npy"), np.load(embd / "txt_B.npy")

    d = img.mean(0) - txt.mean(0)
    d = d / np.linalg.norm(d)

    p_img = img @ d
    p_txt = txt @ d

    from scipy import stats
    ks = stats.ks_2samp(p_img, p_txt)
    metrics = {
        "n": len(img),
        "d_img_mean": float(p_img.mean()), "d_img_std": float(p_img.std(ddof=1)),
        "d_txt_mean": float(p_txt.mean()), "d_txt_std": float(p_txt.std(ddof=1)),
        "projected_mean_diff": float(p_img.mean() - p_txt.mean()),
        "cohen_d": cohen_d(p_img, p_txt),
        "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
        "modality_acc_1d_gap_dir": modality_acc(p_img[:, None], p_txt[:, None]),
    }

    # ---- modality classifier accuracy vs number of projection dimensions
    rng = np.random.default_rng(C.SEED)
    dims = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    acc_vs_dim = {"gap_dir_1d": metrics["modality_acc_1d_gap_dir"]}
    for k in dims:
        Q, _ = np.linalg.qr(rng.normal(size=(256, k)))
        Xk_i = img @ Q
        Xk_t = txt @ Q
        n_i = np.linalg.norm(Xk_i, axis=1, keepdims=True)
        n_t = np.linalg.norm(Xk_t, axis=1, keepdims=True)
        Xk_i = Xk_i / np.where(n_i < 1e-12, 1, n_i)
        Xk_t = Xk_t / np.where(n_t < 1e-12, 1, n_t)
        acc_vs_dim[f"random_{k}d"] = modality_acc(Xk_i, Xk_t)

    # ---- dot-product decomposition (per paired example, normalized embeddings)
    s = np.einsum("ij,ij->i", img, txt)
    g = p_img * p_txt
    o = s - g
    metrics.update({
        "dot_mean": float(s.mean()),
        "gap_component_mean": float(g.mean()),
        "orthogonal_component_mean": float(o.mean()),
        "gap_component_frac_of_dot": float(g.mean() / s.mean()),
        "corr_gap_component_dot": float(np.corrcoef(g, s)[0, 1]),
        "dot_std": float(s.std(ddof=1)),
        "gap_component_std": float(g.std(ddof=1)),
        "orthogonal_component_std": float(o.std(ddof=1)),
    })

    # ---- retrieval after gap-direction vs random removal (from E3 if present, else compute)
    e3_csv = C.exp_dir(3) / "intervention_metrics.csv"
    e3_boot = C.exp_dir(3) / "bootstrap_results.csv"
    if e3_csv.exists():
        import pandas as pd
        df3 = pd.read_csv(e3_csv).set_index("condition")
        rnd_conds = [c for c in df3.index if str(c).startswith("random_")]
        retrieval_cmp = {
            "baseline_I2T_R@1": float(df3.loc["baseline", "I2T_R@1"]),
            "gap_I2T_R@1": float(df3.loc["gap", "I2T_R@1"]),
            "random_mean_I2T_R@1": float(df3.loc[rnd_conds, "I2T_R@1"].mean()),
            "baseline_T2I_R@1": float(df3.loc["baseline", "T2I_R@1"]),
            "gap_T2I_R@1": float(df3.loc["gap", "T2I_R@1"]),
            "random_mean_T2I_R@1": float(df3.loc[rnd_conds, "T2I_R@1"].mean()),
        }
        if e3_boot.exists():
            b3 = pd.read_csv(e3_boot)
            for c in ("gap",):
                r = b3[(b3["condition"] == c) & (b3["direction"] == "I2T")]
                if len(r):
                    retrieval_cmp[f"gap_I2T_R@1_delta"] = float(r["delta"].iloc[0])
                    retrieval_cmp[f"gap_I2T_R@1_ci_lo"] = float(r["ci95_lo"].iloc[0])
                    retrieval_cmp[f"gap_I2T_R@1_ci_hi"] = float(r["ci95_hi"].iloc[0])
        for c in rnd_conds:
            r = b3[(b3["condition"] == c) & (b3["direction"] == "I2T")]
            if len(r):
                retrieval_cmp[f"{c}_I2T_R@1_delta"] = float(r["delta"].iloc[0])
    else:
        retrieval_cmp = {"note": "E3 not run yet; see experiment_03 results"}

    np.savez(out / "projections.npz", p_img=p_img, p_txt=p_txt, d=d,
             s=s, gap_comp=g, orth=o)
    import pandas as pd
    pd.DataFrame([{"key": k, "value": v} for k, v in metrics.items()]).to_csv(
        out / "projection_metrics.csv", index=False)
    (out / "acc_vs_dim.json").write_text(__import__("json").dumps(
        {**acc_vs_dim, **retrieval_cmp}, indent=2))

    plots(img, txt, p_img, p_txt, s, g, o, acc_vs_dim, retrieval_cmp)
    report(metrics, acc_vs_dim, retrieval_cmp)
    C.record_run_info(out / "run_info.json", experiment=4)
    print("[E4] complete")


def plots(img, txt, p_img, p_txt, s, g, o, acc_vs_dim, retrieval_cmp) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = C.exp_dir(4) / "plots"
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(p_img, bins=60, alpha=0.7, color="#2563eb", label="image")
    axes[0].hist(p_txt, bins=60, alpha=0.7, color="#dc2626", label="text")
    axes[0].set_xlabel("projection onto gap direction d")
    axes[0].set_ylabel("count"); axes[0].legend()
    axes[0].set_title("E4.1  Projections onto the gap direction")
    C.style_ax(axes[0])
    axes[1].hist(g, bins=60, alpha=0.7, color="#7c3aed", label="gap component (img·d)(txt·d)")
    axes[1].hist(o, bins=60, alpha=0.7, color="#059669", label="orthogonal component")
    axes[1].axvline(0, color="#334155", lw=1)
    axes[1].set_xlabel("component value"); axes[1].set_ylabel("count")
    axes[1].legend(fontsize=8)
    axes[1].set_title("E4.4  Dot-product decomposition")
    C.style_ax(axes[1])
    C.savefig(fig, out / "e4_01_projections_decomp.png")

    keys = sorted((k for k in acc_vs_dim if k.startswith("random_")),
                  key=lambda k: int(k.split("_")[1].rstrip("d")))
    xs = [int(k.split("_")[1].rstrip("d")) for k in keys]
    ys = [acc_vs_dim[k] for k in keys]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(xs, ys, marker="o", color="#059669", label="random k-d subspaces")
    ax.plot(1, acc_vs_dim["gap_dir_1d"], marker="*", ms=18, color="#dc2626",
            label="gap direction (1-D)")
    ax.axhline(0.5, color="#94a3b8", lw=1, ls="--", label="chance")
    ax.set_xscale("log")
    ax.set_xlabel("number of projection dimensions (log)")
    ax.set_ylabel("modality classification accuracy (5-fold CV)")
    ax.set_title("E4.2  How many directions carry the modality signal?")
    ax.legend(fontsize=8); C.style_ax(ax)
    C.savefig(fig, out / "e4_02_acc_vs_dim.png")

    if "gap_I2T_R@1" in retrieval_cmp:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        labels = ["baseline", "gap direction", "random dir (10 seeds)"]
        vals = [retrieval_cmp["baseline_I2T_R@1"], retrieval_cmp["gap_I2T_R@1"],
                retrieval_cmp["random_mean_I2T_R@1"]]
        deltas = [0.0, retrieval_cmp.get("gap_I2T_R@1_delta", np.nan), np.nan]
        ax.bar(labels, vals, color=["#64748b", "#dc2626", "#059669"])
        for i, (v, dl) in enumerate(zip(vals, deltas)):
            ax.text(i, v + 0.004, f"{v:.3f}" + (f" (Δ{dl:+.3f})" if not np.isnan(dl) else ""),
                    ha="center", fontsize=9)
        ax.set_ylabel("I2T R@1")
        ax.set_title("E4.3  Retrieval after removing gap dir vs random dir")
        C.style_ax(ax)
        C.savefig(fig, out / "e4_03_retrieval_reduction.png")


def report(metrics, acc_vs_dim, retrieval_cmp) -> None:
    out = C.exp_dir(4)
    rnd_1d = acc_vs_dim.get("random_1d", float("nan"))
    txt = f"""# Experiment 4 — Is the Gap Concentrated Along One Direction?

**Data.** 10k validation pairs (subset B), pretrained-checkpoint embeddings.
Gap direction d = normalize(μ_img − μ_txt) on this subset.

## One-direction separation

| metric | value |
|---|---|
| projected image mean (d·img) | {metrics['d_img_mean']:.4f} ± {metrics['d_img_std']:.4f} |
| projected text mean (d·txt) | {metrics['d_txt_mean']:.4f} ± {metrics['d_txt_std']:.4f} |
| projected mean difference | **{metrics['projected_mean_diff']:.4f}** |
| Cohen's d | **{metrics['cohen_d']:.2f}** |
| KS statistic (p {metrics['ks_pvalue']:.2e}) | **{metrics['ks_statistic']:.3f}** |
| linear modality accuracy (1-D, gap dir) | **{metrics['modality_acc_1d_gap_dir']:.3f}** |
| linear modality accuracy (1-D, random dir) | {rnd_1d:.3f} |

## Modality accuracy vs dimensionality

| dims | accuracy |
|---|---|
| 1 (gap direction) | {acc_vs_dim['gap_dir_1d']:.3f} |
""" + "\n".join(f"| {k.replace('random_', '').rstrip('d')} (random) | {v:.3f} |"
                 for k, v in sorted(((k, v) for k, v in acc_vs_dim.items() if k.startswith("random_")),
                                    key=lambda kv: int(kv[0].split("_")[1].rstrip("d")))) + f"""

## Dot-product decomposition (normalized embeddings)

| quantity | value |
|---|---|
| E[sim = img·txt] | {metrics['dot_mean']:.4f} |
| E[gap component = (img·d)(txt·d)] | {metrics['gap_component_mean']:.4f} |
| E[orthogonal component] | {metrics['orthogonal_component_mean']:.4f} |
| gap component as fraction of dot product | {metrics['gap_component_frac_of_dot']:.3f} |
| corr(gap component, sim) | {metrics['corr_gap_component_dot']:.3f} |

**Note.** This is a decomposition of the dot product along one axis, not an independent
causal attribution (the two components are correlated with everything else in the geometry).

## Retrieval after removal (from E3)

```json
{__import__('json').dumps(retrieval_cmp, indent=2)}
```

## Figures
* `plots/e4_01_projections_decomp.png` — projection histograms + component decomposition.
* `plots/e4_02_acc_vs_dim.png` — modality accuracy vs number of projection dimensions.
* `plots/e4_03_retrieval_reduction.png` — gap-dir vs random-dir retrieval reduction (if E3 done).
"""
    (out / "report.md").write_text(txt)


if __name__ == "__main__":
    main()
