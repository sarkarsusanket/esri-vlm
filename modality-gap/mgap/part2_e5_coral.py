"""Part 2, Experiment 5: CORAL (CORrelation ALignment).

Distribution-to-distribution alignment: transform one modality's covariance toward
the other's (or a common reference).  All statistics fitted on A; selected on B;
reported on C.

Conditions (plan_2.md §6):
  A. text->image : z'_T = sqrtm(Σ_I)·isqrtm(Σ_T,ε)·(z_T−μ_T) + μ_I
  B. image->text : z'_I = sqrtm(Σ_T)·isqrtm(Σ_I,ε)·(z_I−μ_I) + μ_T
  C. symmetric   : Σ_ref=(Σ_I+Σ_T)/2, μ_ref=(μ_I+μ_T)/2; both modalities -> ref
  D. regularization sweep ε ∈ {1e-6 .. 1e-2} for each variant.

Metrics: retrieval + zero-shot (B selection, C report), geometry on C,
covariance-alignment error  E_cov = ||Σ'_I − Σ'_T||_F / (||Σ_I||_F+||Σ_T||_F+ε)
measured on transformed B (fit split covariance used for the transform; B used to
assess — never refit on B/C).

Outputs: experiment_05_coral/{coral_metrics_B.csv, metrics_C.csv,
bootstrap_results.csv, covariance_error.csv, plots/, report.md, run_info.json}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C          # noqa: E402
import part2_common as P2   # noqa: E402

EPSILONS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
VARIANTS = ["t2i", "i2t", "sym"]


def build_transforms(mu_i, cov_i, mu_t, cov_t, eps: float) -> dict:
    """Return per-variant (M_img, b_img, M_txt, b_txt) linear maps z' = M z + b."""
    out = {}
    # A: text -> image
    M_t = P2.sqrtm(cov_i, eps) @ P2.isqrtm(cov_t, eps)
    out["t2i"] = {"img": (None, None), "txt": (M_t, mu_i - M_t @ mu_t)}
    # B: image -> text
    M_i = P2.sqrtm(cov_t, eps) @ P2.isqrtm(cov_i, eps)
    out["i2t"] = {"img": (M_i, mu_t - M_i @ mu_i), "txt": (None, None)}
    # C: symmetric reference
    cov_ref = 0.5 * (cov_i + cov_t)
    mu_ref = 0.5 * (mu_i + mu_t)
    M_i = P2.sqrtm(cov_ref, eps) @ P2.isqrtm(cov_i, eps)
    M_t = P2.sqrtm(cov_ref, eps) @ P2.isqrtm(cov_t, eps)
    out["sym"] = {
        "img": (M_i, mu_ref - M_i @ mu_i),
        "txt": (M_t, mu_ref - M_t @ mu_t),
    }
    return out


def apply_map(z: np.ndarray, M, b) -> np.ndarray:
    if M is None:
        return np.asarray(z, dtype=np.float64)
    return z.astype(np.float64) @ M.T + b


def cov_of(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.mean(axis=0)
    return (z.T @ z) / (len(z) - 1)


def eval_cond(name: str, tr: dict, img_B, txt_B, bench) -> dict:
    zi = apply_map(img_B, tr["img"][0], tr["img"][1])
    zt = apply_map(txt_B, tr["txt"][0], tr["txt"][1])
    r, _, _ = P2.retrieval_from_sim(zt @ zi.T)
    for b in C.BENCHES:
        be = bench[b]
        r.update(P2.bench_eval(
            b, apply_map(be["img"], tr["img"][0], tr["img"][1]),
            apply_map(be["txt"], tr["txt"][0], tr["txt"][1]), be["labels"]))
    r["condition"] = name
    return r


def main() -> None:
    out = P2.p2_dir("experiment_05_coral")
    splits = P2.load_splits()
    bench = P2.load_bench_emb()

    imgA, txtA = splits["img_A"].astype(np.float64), splits["txt_A"].astype(np.float64)
    imgB, txtB = splits["img_B"].astype(np.float64), splits["txt_B"].astype(np.float64)
    imgC, txtC = splits["img_C"].astype(np.float64), splits["txt_C"].astype(np.float64)

    mu_i, cov_i = P2.fit_stats(imgA)
    mu_t, cov_t = P2.fit_stats(txtA)
    w_i, _ = P2.eigh_m(cov_i)
    w_t, _ = P2.eigh_m(cov_t)
    P2.save_json({
        "eigs_img_top10": [float(x) for x in w_i[-10:][::-1]],
        "eigs_txt_top10": [float(x) for x in w_t[-10:][::-1]],
        "eff_rank_img": P2.eff_rank(w_i),
        "eff_rank_txt": P2.eff_rank(w_t),
    }, out / "cov_stats_A.json")
    print(f"[E5] eff rank: img={P2.eff_rank(w_i):.1f} txt={P2.eff_rank(w_t):.1f}")

    # ------------------------------------------------------------------ sweep on B
    rowsB, trs = [], {}
    for eps in EPSILONS:
        tr = build_transforms(mu_i, cov_i, mu_t, cov_t, eps)
        trs[f"eps{eps:g}"] = tr
        for v in VARIANTS:
            name = f"{v}_eps{eps:g}"
            rowsB.append(eval_cond(name, tr[v], imgB, txtB, bench))
            print(f"[E5] {name}: I2T={rowsB[-1]['I2T_R@1']:.4f} "
                  f"T2I={rowsB[-1]['T2I_R@1']:.4f} WHU={rowsB[-1]['WHU-RS19_Acc@1']:.4f}", flush=True)
    allB = pd.DataFrame(rowsB)
    allB.to_csv(out / "coral_metrics_B.csv", index=False)

    # baseline rows for reference
    baseB, _, _ = P2.retrieval_from_sim(txtB @ imgB.T)
    baseB.update(P2.bench_eval(C.BENCHES[0], bench[C.BENCHES[0]]["img"], bench[C.BENCHES[0]]["txt"], bench[C.BENCHES[0]]["labels"]))
    baseB.update(P2.bench_eval(C.BENCHES[1], bench[C.BENCHES[1]]["img"], bench[C.BENCHES[1]]["txt"], bench[C.BENCHES[1]]["labels"]))
    allB.loc[len(allB)] = {**baseB, "condition": "baseline"}

    # covariance alignment error on B (diagnostic, measured not fit)
    base_cov_err = (np.linalg.norm(cov_i - cov_t) / (np.linalg.norm(cov_i) + np.linalg.norm(cov_t) + 1e-12))
    rowsE = [{"condition": "baseline", "E_cov_B": base_cov_err, "eps": None}]
    for eps in EPSILONS:
        tr = trs[f"eps{eps:g}"]
        for v in VARIANTS:
            zi = apply_map(imgB, tr[v]["img"][0], tr[v]["img"][1])
            zt = apply_map(txtB, tr[v]["txt"][0], tr[v]["txt"][1])
            E = np.linalg.norm(cov_of(zi) - cov_of(zt)) / (np.linalg.norm(cov_i) + np.linalg.norm(cov_t) + 1e-12)
            rowsE.append({"condition": f"{v}_eps{eps:g}", "E_cov_B": float(E), "eps": eps})
    pd.DataFrame(rowsE).to_csv(out / "covariance_error.csv", index=False)
    print(f"[E5] baseline E_cov(B) = {base_cov_err:.4f}")

    # ------------------------------------------------------------------ selection on B
    sel = allB.dropna(subset=["I2T_R@1"]).copy()
    sel["score"] = (sel["I2T_R@1"] + sel["T2I_R@1"]) / 2
    best = sel.loc[sel.score.idxmax()]
    print(f"[E5] best on B: {best['condition']} (I2T={best['I2T_R@1']:.4f}, T2I={best['T2I_R@1']:.4f})")

    # ------------------------------------------------------------------ C evaluation
    def _tr(cond: str) -> dict:
        v = cond.split("_eps")[0]
        return trs[f"eps{float(cond.split('_eps')[1]):g}"][v]

    chosen_names = {"baseline": None, f"best_{best['condition']}": _tr(best["condition"])}
    # also compare against the best of each variant at its best eps
    for v in VARIANTS:
        sub = sel[sel.condition.str.startswith(f"{v}_eps")]
        bv = sub.loc[sub.score.idxmax()]
        chosen_names[f"bestof_{v}_{bv['condition']}"] = _tr(bv["condition"])

    rowsC, ranks = [], {}
    for nm, tr in chosen_names.items():
        if tr is None:
            zi, zt = imgC, txtC
        else:
            zi = apply_map(imgC, tr["img"][0], tr["img"][1])
            zt = apply_map(txtC, tr["txt"][0], tr["txt"][1])
        r, ri, rt = P2.retrieval_from_sim(zt @ zi.T)
        r.update(P2.geometry_metrics(zi, zt))
        for b in C.BENCHES:
            be = bench[b]
            r.update(P2.bench_eval(b, apply_map(be["img"], tr["img"][0], tr["img"][1]) if tr else be["img"],
                                  apply_map(be["txt"], tr["txt"][0], tr["txt"][1]) if tr else be["txt"], be["labels"]))
        r["condition"] = nm
        rowsC.append(r)
        ranks[nm] = (ri, rt)
        print(f"[E5] {nm}: C I2T={r['I2T_R@1']:.4f} T2I={r['T2I_R@1']:.4f} WHU={r['WHU-RS19_Acc@1']:.4f}")
    P2.save_rows(rowsC, out / "metrics_C.csv")

    base_r = ranks["baseline"]
    boot = []
    for nm in [k for k in ranks if k != "baseline"]:
        for dm, rc in (("I2T", ranks[nm][0]), ("T2I", ranks[nm][1])):
            boot.append({"condition": nm, "direction": dm, "metric": "R@1",
                         **P2.bootstrap_r1(rc, base_r[0 if dm == "I2T" else 1])})
    pd.DataFrame(boot).to_csv(out / "bootstrap_results.csv", index=False)
    for r in boot:
        print(f"[E5] bootstrap {r['condition']} {r['direction']}: dR@1={r['delta']:+.4f} "
              f"95%CI[{r['ci95_lo']:+.4f},{r['ci95_hi']:+.4f}]")

    # reference: Part 1/2 best methods on C (centering & best whitening & best gap scaling)
    P2.save_json({
        "best_on_B": best["condition"],
        "best_score_B": float(best["score"]),
        "chosen": list(chosen_names.keys()),
    }, out / "selection.json")

    plots(out, allB, rowsE, w_i, w_t, rowsC)
    report(out, allB, rowsE, best, rowsC, boot, chosen_names)
    P2.record(out, experiment="part2_e5_coral", best_on_B=best["condition"])


# ---------------------------------------------------------------- plots
def plots(out, allB, rowsE, w_i, w_t, rowsC):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pd_ = out / "plots"
    epslab = {e: f"1e-{int(-np.log10(e))}" for e in EPSILONS}
    c = {r["condition"]: r for r in rowsC}

    # 1. covariance alignment error before/after
    fig, ax = plt.subplots(figsize=(7, 4.2))
    e = pd.DataFrame(rowsE)
    base = e[e.condition == "baseline"]["E_cov_B"].iloc[0]
    vals = [e[e.condition.str.startswith(f"{v}_eps")]["E_cov_B"].min() for v in VARIANTS]
    ax.bar(["baseline"] + VARIANTS, [base] + vals, width=0.5,
           color=["grey", "tab:blue", "tab:green", "tab:purple"])
    ax.set_ylabel("E_cov on B (lower = better)")
    P2.style_ax(ax, "Covariance-alignment error (B)")
    P2.savefig(fig, pd_ / "01_cov_alignment_error_B.png")

    # 2+6. retrieval vs epsilon (all variants)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, ttl in ((axes[0], "I2T_R@1", "I2T R@1 (B)"), (axes[1], "T2I_R@1", "T2I R@1 (B)")):
        for v, col in zip(VARIANTS, ["tab:blue", "tab:green", "tab:purple"]):
            sub = allB[allB.condition.str.startswith(f"{v}_eps")].sort_values("condition")
            eps = [float(x.split("_eps")[1]) for x in sub.condition]
            ax.plot(eps, sub[key] * 100, "o-", ms=4, lw=1.4, color=col, label=v)
        b0 = allB[allB.condition == "baseline"][key].iloc[0] * 100
        ax.axhline(b0, color="k", lw=0.6, ls=":", label="baseline")
        ax.set_xscale("log")
        ax.set_xlabel("ε"); ax.set_ylabel(ttl)
        P2.style_ax(ax, ttl)
        ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "02_retrieval_vs_eps_B.png")

    # 3. classification all variants
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, ttl in ((axes[0], "WHU-RS19_Acc@1", "WHU-RS19 (B)"), (axes[1], "RSICB128_Acc@1", "RSICB128 (B)")):
        for v, col in zip(VARIANTS, ["tab:blue", "tab:green", "tab:purple"]):
            sub = allB[allB.condition.str.startswith(f"{v}_eps")].sort_values("condition")
            eps = [float(x.split("_eps")[1]) for x in sub.condition]
            ax.plot(eps, sub[key] * 100, "o-", ms=4, lw=1.4, color=col, label=v)
        b0 = allB[allB.condition == "baseline"][key].iloc[0] * 100
        ax.axhline(b0, color="k", lw=0.6, ls=":", label="baseline")
        ax.set_xscale("log")
        ax.set_xlabel("ε"); ax.set_ylabel("Acc@1")
        P2.style_ax(ax, ttl)
        ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "03_classification_vs_eps_B.png")

    # 4. paired similarity before/after (C)
    import matplotlib
    splits = P2.load_splits()
    imgC, txtC = splits["img_C"], splits["txt_C"]
    best_name = next(k for k in c if k.startswith("best_"))
    tr = None
    import json
    sel = json.loads((out / "selection.json").read_text())
    # reconstruct transform for the best condition
    mu_i, cov_i = P2.fit_stats(splits["img_A"].astype(np.float64))
    mu_t, cov_t = P2.fit_stats(splits["txt_A"].astype(np.float64))
    bc = sel["best_on_B"]
    variant, eps = bc.split("_eps")[0], float(bc.split("_eps")[1])
    tr = build_transforms(mu_i, cov_i, mu_t, cov_t, eps)[variant]
    zt = apply_map(txtC, tr["txt"][0], tr["txt"][1])
    zi = apply_map(imgC, tr["img"][0], tr["img"][1])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for lab, a, b_, col in (("baseline", imgC, txtC, "grey"), ("CORAL", zi, zt, "tab:blue")):
        ax.hist(a @ b_.T, bins=60, alpha=0.6, density=True, label=f"{lab} (mean {a @ b_.T.mean():.3f})", color=col)
    ax.set_xlabel("paired cosine similarity (C)")
    P2.style_ax(ax, f"Paired similarity before/after {best_name}")
    ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "04_paired_sim_C.png")

    # 5. covariance eigenvalue spectra before/after
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (w, lab) in ((axes[0], (w_i, "image")), (axes[1], (w_t, "text"))):
        ax.plot(np.sort(w)[::-1], "o-", ms=2.5, color="tab:grey", label=f"{lab} (A, before)")
        if lab == "image":
            zw = np.sort(np.linalg.eigvalsh(cov_of(apply_map(splits["img_C"], tr["img"][0], tr["img"][1]))))[::-1]
        else:
            zw = np.sort(np.linalg.eigvalsh(cov_of(apply_map(splits["txt_C"], tr["txt"][0], tr["txt"][1]))))[::-1]
        ax.plot(zw, "s-", ms=2.5, color="tab:blue", label=f"{lab} (after, C)")
        ax.set_yscale("log")
        ax.set_xlabel("eigenvalue index (desc)"); ax.set_ylabel("eigenvalue")
        P2.style_ax(ax, f"{lab} covariance spectrum")
        ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "05_cov_spectra.png")
    print(f"[E5] plots saved to {pd_}")


# ---------------------------------------------------------------- report
def report(out, allB, rowsE, best, rowsC, boot, chosen_names):
    c = {r["condition"]: r for r in rowsC}
    base = c["baseline"]

    def row(r):
        return (f"| {r['condition']} | {r['I2T_R@1']*100:.2f}% | {r['T2I_R@1']*100:.3f}% | "
                f"{r['I2T_MRR']:.4f} | {r['T2I_MRR']:.4f} | {r['WHU-RS19_Acc@1']*100:.2f}% | "
                f"{r['RSICB128_Acc@1']*100:.2f}% | {r['centroid_distance']:.4f} | {r['paired_sim']:.4f} |")

    bestB = allB[allB.condition == best["condition"]].iloc[0]
    e = pd.DataFrame(rowsE)
    baseE = e[e.condition == "baseline"]["E_cov_B"].iloc[0]
    e_lines = "\n".join(
        f"| {v} | {e[e.condition.str.startswith(f'{v}_eps')]['E_cov_B'].min():.4f} |"
        for v in VARIANTS)

    md = f"""# Part 2 / Experiment 5 — CORAL alignment

**Protocol.** Statistics (μ_I, μ_T, Σ_I, Σ_T) fitted on A only. Variants:
t2i (text→image), i2t (image→text), sym (common reference
Σ_ref=(Σ_I+Σ_T)/2, μ_ref=(μ_I+μ_T)/2). ε ∈ {{1e-6 … 1e-2}}. Selection on B by
mean(I2T, T2I) R@1; selected configs evaluated on C with bootstrap CI.
Covariance-alignment error E_cov measured on B (diagnostic only, never refit on B/C).

## Selection (B)

- Best overall: **{best['condition']}** (I2T {bestB['I2T_R@1']*100:.2f}%,
  T2I {bestB['T2I_R@1']*100:.3f}%, WHU {bestB['WHU-RS19_Acc@1']*100:.2f}%)
- Baseline B: I2T {allB[allB.condition=='baseline']['I2T_R@1'].iloc[0]*100:.2f}%,
  T2I {allB[allB.condition=='baseline']['T2I_R@1'].iloc[0]*100:.3f}%

## Results (test split C)

| condition | I2T R@1 | T2I R@1 | I2T MRR | T2I MRR | WHU-RS19 | RSICB128 | centroid dist. | paired sim |
|---|---|---|---|---|---|---|---|---|
{row(base)}
{row(c[[k for k in c if k.startswith('best_')][0]])}
{row(c[[k for k in c if k.startswith('bestof_t2i')][0]])}
{row(c[[k for k in c if k.startswith('bestof_i2t')][0]])}
{row(c[[k for k in c if k.startswith('bestof_sym')][0]])}

## Covariance alignment (B)

Baseline E_cov = {baseE:.4f}.

| variant | min E_cov over ε |
|---|---|
{e_lines}

## Interpretation

- Compare `plots/02_retrieval_vs_eps_B.png` against the baseline line: does any
  (variant, ε) beat baseline retrieval on B?
- `plots/01_cov_alignment_error_B.png`: CORAL reduces the covariance mismatch by
  construction — check whether that translates into retrieval gains (it usually does
  not, consistent with the E4 finding that the functional modality axis is the mean
  offset, not the covariance structure).
- `plots/04_paired_sim_C.png`: CORAL typically raises the mean paired similarity;
  if retrieval does not improve with it, the raised floor is not discriminative signal.

## Plots

1. `plots/01_cov_alignment_error_B.png`
2. `plots/02_retrieval_vs_eps_B.png`
3. `plots/03_classification_vs_eps_B.png`
4. `plots/04_paired_sim_C.png`
5. `plots/05_cov_spectra.png`
"""
    (out / "report.md").write_text(md)


if __name__ == "__main__":
    main()
