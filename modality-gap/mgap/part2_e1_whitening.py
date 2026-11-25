"""Part 2, Experiment 1: Per-modality whitening.

Conditions (all statistics fit on split A, selected on B, reported on C):
  - baseline, center (Part-1 baseline, re-fitted on A)
  - full whitening: W = (Sigma + eps I)^{-1/2}, eps in {1e-6, 1e-5, 1e-4, 1e-3, 1e-2}
  - PCA whitening: keep top-k eigen-directions, k in {32, 64, 128}, eps = 1e-4
    (intentionally incompatible bases across modalities — documented limitation)
  - shrinkage: (1-a)Sigma + a*c*I, a in {0.01, 0.05, 0.1, 0.2, 0.5}, eps = 1e-6
  - Ledoit-Wolf (sklearn) with eps = 1e-6

Outputs: experiment_01_whitening/{metrics_B.csv, metrics_C.csv, selected.json,
plots/, report.md, run_info.json}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C          # noqa: E402
import part2_common as P2   # noqa: E402


def build_conditions(img_A, txt_A) -> list[tuple[str, np.ndarray, object, np.ndarray, object]]:
    mu_i, Sig_i = P2.fit_stats(img_A)
    mu_t, Sig_t = P2.fit_stats(txt_A)
    Id = P2.eye()
    conds = []

    conds.append(("baseline", Id, None, Id, None))
    conds.append(("center", Id, -mu_i, Id, -mu_t))

    for eps in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        W_i, W_t = P2.isqrtm(Sig_i, eps), P2.isqrtm(Sig_t, eps)
        conds.append((f"full_eps_{eps:g}", W_i, -mu_i, W_t, -mu_t))

    for k in (32, 64, 128):
        w_i, V_i = P2.eigh_m(Sig_i)   # ascending
        w_t, V_t = P2.eigh_m(Sig_t)
        # top-k = last k (descending)
        A_i = V_i[:, -k:] @ np.diag(1.0 / np.sqrt(w_i[-k:] + 1e-4))
        A_t = V_t[:, -k:] @ np.diag(1.0 / np.sqrt(w_t[-k:] + 1e-4))
        # centered reduction: y = (z - mu) A  ==  z A + b  with b = -mu @ A
        conds.append((f"pca_{k}", A_i, -(mu_i @ A_i), A_t, -(mu_t @ A_t)))

    for a in (0.01, 0.05, 0.1, 0.2, 0.5):
        S_i, c_i = P2.shrink_cov(Sig_i, a)
        S_t, c_t = P2.shrink_cov(Sig_t, a)
        W_i, W_t = P2.isqrtm(S_i, 1e-6), P2.isqrtm(S_t, 1e-6)
        conds.append((f"shrink_{a:g}", W_i, -mu_i, W_t, -mu_t))

    try:
        from sklearn.covariance import LedoitWolf
        lw_i = LedoitWolf().fit(img_A.astype(np.float64))
        lw_t = LedoitWolf().fit(txt_A.astype(np.float64))
        W_i = P2.isqrtm(lw_i.covariance_, 1e-6)
        W_t = P2.isqrtm(lw_t.covariance_, 1e-6)
        conds.append(("ledoit_wolf", W_i, -mu_i, W_t, -mu_t))
        lw_info = {"img_shrinkage": float(lw_i.shrinkage_), "txt_shrinkage": float(lw_t.shrinkage_)}
    except Exception as e:  # pragma: no cover
        conds.append(("ledoit_wolf", Id, None, Id, None))
        lw_info = {"error": str(e)}

    fit_info = {
        "eps_convention": "eps added to eigenvalues inside (S+epsI)^{+-1/2}",
        "pca_eps": 1e-4, "shrink_eps": 1e-6, "lw_eps": 1e-6,
        "ledoit_wolf": lw_info,
        "lambda_max": {"img": float(P2.eigh_m(Sig_i)[0].max()), "txt": float(P2.eigh_m(Sig_t)[0].max())},
        "condition_number": {"img": float(P2.eigh_m(Sig_i)[0].max() / max(P2.eigh_m(Sig_i)[0].min(), 1e-300)),
                             "txt": float(P2.eigh_m(Sig_t)[0].max() / max(P2.eigh_m(Sig_t)[0].min(), 1e-300))},
        "eff_rank": {"img": P2.eff_rank(P2.eigh_m(Sig_i)[0]), "txt": P2.eff_rank(P2.eigh_m(Sig_t)[0])},
        "shrinkage_scale": {"img_c": float(np.trace(Sig_i) / 256), "txt_c": float(np.trace(Sig_t) / 256)},
        "note_pca": "PCA whitening uses per-modality eigen-bases; cross-modal dot products live in "
                    "incompatible bases (intentional per plan, documented limitation).",
    }
    return conds, fit_info


def main() -> None:
    out = P2.p2_dir("experiment_01_whitening")
    splits = P2.load_splits()
    bench = P2.load_bench_emb()
    conds, fit_info = build_conditions(splits["img_A"], splits["txt_A"])

    rowsB, rowsC = [], []
    for name, Ai, bi, At, bt in conds:
        rB, rC, _ = P2.eval_condition(name, Ai, bi, At, bt, splits, bench)
        rowsB.append(rB)
        rowsC.append(rC)
        print(f"[E1] {name:18s} B: I2T={rB['I2T_R@1']:.4f} T2I={rB['T2I_R@1']:.4f} | "
              f"C: I2T={rC['I2T_R@1']:.4f} T2I={rC['T2I_R@1']:.4f} "
              f"WHU={rC['WHU-RS19_Acc@1']:.4f}", flush=True)

    P2.save_rows(rowsB, out / "metrics_B.csv")
    P2.save_rows(rowsC, out / "metrics_C.csv")

    # selection on B
    best = max(rowsB, key=P2.sel_score)
    selected = {"condition": best["condition"], "sel_score_B": P2.sel_score(best),
                "sel_score_rule": P2.SEL_KEYS,
                "I2T_R@1_B": best["I2T_R@1"], "T2I_R@1_B": best["T2I_R@1"],
                "I2T_R@1_C": [r for r in rowsC if r["condition"] == best["condition"]][0]["I2T_R@1"],
                "T2T_R@1_C": [r for r in rowsC if r["condition"] == best["condition"]][0]["T2I_R@1"]}
    P2.save_json(selected, out / "selected.json")
    P2.save_json(fit_info, out / "fit_info.json")
    print(f"[E1] selected on B: {best['condition']} (score {P2.sel_score(best):.4f})")

    plots(out, rowsB, rowsC, best["condition"], conds, splits, bench, fit_info)
    report(out, rowsB, rowsC, best["condition"], fit_info)
    P2.record(out, experiment="part2_e1_whitening",
              n_conditions=len(conds), selected=best["condition"])


# ---------------------------------------------------------------- plots
def _ax_spectrum(ax, Sig, label):
    w, _ = P2.eigh_m(Sig)
    w = np.sort(w)[::-1]
    ax.loglog(np.arange(1, len(w) + 1), np.clip(w, 1e-18, None), "o-", ms=2, lw=1, label=label)


def plots(out, rowsB, rowsC, best_name, conds, splits, bench, fit_info):
    import matplotlib.pyplot as plt
    mu_i, Sig_i = P2.fit_stats(splits["img_A"])
    mu_t, Sig_t = P2.fit_stats(splits["txt_A"])
    pd_ = out / "plots"

    # 1. eigenvalue spectra img vs txt
    fig, axes = plt.subplots(1, 1, figsize=(6.5, 3.8))
    _ax_spectrum(axes, Sig_i, "image (A)")
    _ax_spectrum(axes, Sig_t, "text (A)")
    axes.set_xlabel("eigenvalue index (desc.)"); axes.set_ylabel("eigenvalue")
    P2.style_ax(axes, "Covariance spectra (fit split A)")
    axes.legend()
    P2.savefig(fig, pd_ / "01_eigenvalue_spectra.png")

    names = [r["condition"] for r in rowsB]
    # 2. condition number / effective rank (raw vs best condition, per modality)
    conds_by_name = {c[0]: c for c in conds}
    import numpy as _np

    def spectrum_of(A, b, Z):
        Y = (Z @ A + b) if b is not None else Z @ A
        Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
        _, S2 = P2.fit_stats(Y.astype(np.float32))
        return P2.eigh_m(S2)[0]

    c = conds_by_name[best_name]
    series = [
        ("image_raw", P2.eigh_m(Sig_i)[0]),
        ("text_raw", P2.eigh_m(Sig_t)[0]),
        (f"image_{best_name}", spectrum_of(c[1], c[2], splits["img_A"].astype(np.float64))),
        (f"text_{best_name}", spectrum_of(c[3], c[4], splits["txt_A"].astype(np.float64))),
    ]
    fig2, ax2 = plt.subplots(figsize=(6.5, 3.6))
    x = _np.arange(len(series))
    cn = [w.max() / max(w.min(), 1e-300) for w, _ in [(s[1], s[0]) for s in series]]
    er = [P2.eff_rank(w) for w in [s[1] for s in series]]
    cols = ["tab:blue", "tab:orange", "tab:blue", "tab:orange"]
    ax2.bar(x, cn, 0.6, color=cols, alpha=0.9)
    for xi, e, lab in zip(x, er, [s[0] for s in series]):
        ax2.text(xi, e / 2, f"ER={e:.0f}", ha="center", va="top", fontsize=7, color="white")
    ax2.set_yscale("log"); ax2.set_xticks(x); ax2.set_xticklabels([s[0] for s in series], fontsize=7)
    ax2.set_ylabel("condition number (log)")
    P2.style_ax(ax2, f"Condition number + effective rank (raw vs {best_name})")
    P2.savefig(fig2, pd_ / "02_condition_number.png")

    # 3. retrieval vs config (B, selection split)
    fig, ax = plt.subplots(figsize=(9.5, 4))
    x = _np.arange(len(names))
    ax.bar(x - 0.2, [r["I2T_R@1"] * 100 for r in rowsB], 0.4, label="I2T R@1", color="tab:blue")
    ax.bar(x + 0.2, [r["T2I_R@1"] * 100 for r in rowsB], 0.4, label="T2I R@1", color="tab:orange")
    ax.axhline(1.87, color="grey", ls=":", lw=1, label="original (baseline B)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Recall@1 (%)")
    P2.style_ax(ax, f"Retrieval vs whitening config (B; best = {best_name})")
    ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "03_retrieval_vs_config_B.png")

    # 4. classification vs config (C)
    fig, ax = plt.subplots(figsize=(9.5, 4))
    ax.bar(x - 0.2, [r["WHU-RS19_Acc@1"] * 100 for r in rowsC], 0.4, label="WHU-RS19 Acc@1", color="tab:green")
    ax.bar(x + 0.2, [r["RSICB128_Acc@1"] * 100 for r in rowsC], 0.4, label="RSICB128 Acc@1", color="tab:red")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Accuracy (%)")
    P2.style_ax(ax, "Zero-shot classification vs whitening config (C)")
    ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "04_classification_vs_config_C.png")

    # 5. centroid distance + paired sim before/after (C)
    base = next(r for r in rowsC if r["condition"] == "baseline")
    bestC = next(r for r in rowsC if r["condition"] == best_name)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    cats = ["centroid\ndistance", "paired sim"]
    ax.bar([0], [base["centroid_distance"]], 0.5, color="tab:blue", alpha=0.35, label="original (C)")
    ax.bar([1], [base["paired_sim"]], 0.5, color="tab:blue", alpha=0.35)
    ax.bar([0.5], [bestC["centroid_distance"]], 0.5, color="tab:red", label=f"{best_name} (C)")
    ax.bar([1.5], [bestC["paired_sim"]], 0.5, color="tab:red")
    ax.set_xticks([0, 0.5, 1, 1.5]); ax.set_xticklabels(["gap", "gap*", "paired", "paired*"], fontsize=8)
    P2.style_ax(ax, "Geometry before/after (C)")
    ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "05_geometry_before_after_C.png")

    # 6. pos/neg distributions baseline vs best (C)
    c = conds_by_name[best_name]
    imgC, txtC = splits["img_C"], splits["txt_C"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [(axes[0], (P2.eye(), None, P2.eye(), None), "original"),
              (axes[1], (c[1], c[2], c[3], c[4]), best_name)]
    for ax, (A, b, A2, b2), title in panels:
        zi = P2.apply_cond(imgC, A, b)
        zt = P2.apply_cond(txtC, A2, b2)
        n = len(zi)
        rng = _np.random.default_rng(C.SEED)
        pos = (zi * zt).sum(-1)
        neg = (zi * zt[rng.integers(0, n, size=n)]).sum(-1)
        ax.hist(pos, bins=50, alpha=0.7, density=True, label=f"pos (mean={pos.mean():.3f})")
        ax.hist(neg, bins=50, alpha=0.7, density=True, label=f"neg (mean={neg.mean():.3f})")
        ax.set_title(title)
        ax.set_xlabel("image-text similarity"); ax.set_ylabel("density")
        P2.style_ax(ax)
        ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "06_posneg_baseline_vs_best_C.png")
    print(f"[E1] plots saved to {pd_}")


# ---------------------------------------------------------------- report
def report(out, rowsB, rowsC, best_name, fit_info):
    import pandas as pd
    b = pd.read_csv(out / "metrics_B.csv")
    c = pd.read_csv(out / "metrics_C.csv")
    cols = ["condition", "I2T_R@1", "T2I_R@1", "I2T_R@5", "T2I_R@5", "I2T_MRR", "T2I_MRR",
            "WHU-RS19_Acc@1", "RSICB128_Acc@1", "centroid_distance", "paired_sim",
            "ii_sim_mean", "tt_sim_mean", "separation", "pearson", "spearman", "modality_acc_C"]
    best_B = b.loc[b.condition == best_name].iloc[0]
    base_B = b.loc[b.condition == "baseline"].iloc[0]
    best_C = c.loc[c.condition == best_name].iloc[0]
    base_C = c.loc[c.condition == "baseline"].iloc[0]

    lw = fit_info.get("ledoit_wolf", {})
    md = f"""# Part 2 / Experiment 1 — Per-modality whitening

**Protocol.** All statistics fit on split A (10k pairs); hyper-parameters selected on B
(10k pairs) by mean(I2T R@1, T2I R@1); final results reported on C (4k pairs).
Transform = linear map + centering, then L2-normalize (Part 1 convention), float64 covariances
with eps added to eigenvalues.

## Fit diagnostics (split A)

- Eigenvalue spectra are extremely ill-conditioned: cond(image) ≈ {fit_info['condition_number']['img']:.2e},
  cond(text) ≈ {fit_info['condition_number']['txt']:.2e}; effective rank ≈ {fit_info['eff_rank']['img']:.1f} (img) /
  {fit_info['eff_rank']['txt']:.1f} (txt) out of 256.
- Shrinkage scale c = tr(Σ)/D: img {fit_info['shrinkage_scale']['img_c']:.4f}, txt {fit_info['shrinkage_scale']['txt_c']:.4f}.
- Ledoit-Wolf shrinkage: img {lw.get('img_shrinkage', 'n/a')}, txt {lw.get('txt_shrinkage', 'n/a')}
  {"(sklearn unavailable: Ledoit-Wolf row is the baseline — see fit_info.json)" if 'error' in lw else ""}.

## Results (test split C)

| condition | I2T R@1 | T2I R@1 | I2T MRR | T2I MRR | WHU-RS19 Acc@1 | RSICB128 Acc@1 | centroid dist. | paired sim | ii−tt Pearson | modality acc |
|---|---|---|---|---|---|---|---|---|---|---|
"""
    for _, r in c.iterrows():
        mac = f"{r['modality_acc_C']*100:.1f}%" if "modality_acc_C" in c.columns and pd.notna(r.get("modality_acc_C")) else "—"
        md += (f"| {r['condition']} | {r['I2T_R@1']*100:.2f}% | {r['T2I_R@1']*100:.3f}% | "
               f"{r['I2T_MRR']:.4f} | {r['T2I_MRR']:.4f} | {r['WHU-RS19_Acc@1']*100:.2f}% | "
               f"{r['RSICB128_Acc@1']*100:.2f}% | {r['centroid_distance']:.4f} | {r['paired_sim']:.4f} | "
               f"{r['pearson']:.3f} | {mac} |\n")
    md += f"""
## Selection (on B)

Selected: **{best_name}** with B score mean(I2T R@1, T2I R@1) = {P2.sel_score(best_B.to_dict()):.4f}
(baseline {P2.sel_score(base_B.to_dict()):.4f}).

- I2T R@1: B {base_B['I2T_R@1']*100:.2f}% → {best_B['I2T_R@1']*100:.2f}%; C {base_C['I2T_R@1']*100:.2f}% → {best_C['I2T_R@1']*100:.2f}%
- T2I R@1: B {base_B['T2I_R@1']*100:.3f}% → {best_B['T2I_R@1']*100:.3f}%; C {base_C['T2I_R@1']*100:.3f}% → {best_C['T2I_R@1']*100:.3f}%
- WHU-RS19 Acc@1 (C): {base_C['WHU-RS19_Acc@1']*100:.2f}% → {best_C['WHU-RS19_Acc@1']*100:.2f}%;
  RSICB128 Acc@1 (C): {base_C['RSICB128_Acc@1']*100:.2f}% → {best_C['RSICB128_Acc@1']*100:.2f}%

## Caveats

- PCA-whitening rows use per-modality eigen-bases: cross-modal dot products are in **incompatible
  bases** (intentional per plan) — they probe the hypothesis directly but are not a fair
  apples-to-apples alignment.
- eps values are absolute (added to eigenvalues); relative scale = eps/λmax is reported in fit_info.json.
- Whitening amplifies small eigen-directions; with cond ≈ 1e10 the unregularized inverse is dominated
  by numerical noise, which the eps sweep is designed to expose.

## Plots

1. `plots/02_condition_number.png` — condition number / effective rank of raw and transformed covariances
2. `plots/03_retrieval_vs_config_B.png` — I2T/T2I R@1 across whitening configs (B)
3. `plots/04_classification_vs_config_C.png` — zero-shot accuracy across configs (C)
4. `plots/05_geometry_before_after_C.png` — centroid distance and paired similarity before/after (C)
5. `plots/06_posneg_baseline_vs_best_C.png` — positive vs negative similarity distributions (C)
"""
    (out / "report.md").write_text(md)


if __name__ == "__main__":
    main()
