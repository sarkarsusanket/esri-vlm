"""Part 2, Experiment 3: Gap scaling z -> z - lambda*d (single-axis intervention).

- d = normalize(mu_img - mu_txt) fitted on A.
- Shared sweep: lambda in {0.0 .. 1.5, step 0.1} applied to both modalities.
- Random control: 10 random unit directions (rng(seed=s)), same lambda grid.
- Per-modality grid: lambda_img, lambda_txt in {0, 0.25, ..., 1.5} (7x7).

Selection on B (mean of I2T/T2I R@1); selected conditions re-evaluated on C with
bootstrap CI vs baseline.

Outputs: experiment_03_gap_scaling/{sweep_B.csv, selected.json, metrics_C.csv,
bootstrap_results.csv, geometry_C.csv, plots/, report.md, run_info.json}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C          # noqa: E402
import part2_common as P2   # noqa: E402


def apply_gap(z: np.ndarray, d: np.ndarray, lam: float) -> np.ndarray:
    y = z.astype(np.float64) - lam * (z @ d)[:, None] * d[None, :]
    y -= 0.0  # no centering in this variant (pure gap scaling per plan)
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def main() -> None:
    out = P2.p2_dir("experiment_03_gap_scaling")
    splits = P2.load_splits()
    bench = P2.load_bench_emb()

    mu_i, _ = P2.fit_stats(splits["img_A"])
    mu_t, _ = P2.fit_stats(splits["txt_A"])
    d = (mu_i - mu_t) / np.linalg.norm(mu_i - mu_t)
    P2.save_json({"d_norm": 1.0, "gap_A": float(np.linalg.norm(mu_i - mu_t)),
                  "d": None}, out / "gap_direction_info.json")

    lambdas = [round(0.1 * i, 1) for i in range(16)]
    rand_dirs = [np.random.default_rng(s).standard_normal(256) for s in range(10)]
    rand_dirs = [r / np.linalg.norm(r) for r in rand_dirs]

    def quick_eval_B(Ai_img, Ai_txt) -> dict:
        """B evaluation: retrieval + zero-shot (no geometry)."""
        zi = Ai_img(splits["img_B"])
        zt = Ai_txt(splits["txt_B"])
        r, _, _ = P2.retrieval_from_sim(zt @ zi.T)
        for b in C.BENCHES:
            be = bench[b]
            r.update(P2.bench_eval(b, Ai_img(be["img"]), Ai_txt(be["txt"]), be["labels"]))
        return r

    if "--reuse-sweep" in sys.argv and (out / "sweep_B.csv").exists():
        allB = pd.read_csv(out / "sweep_B.csv")
        rowsB = allB[allB.type == "shared"].to_dict("records")
        rowsR = allB[allB.type == "random"].to_dict("records")
        rowsG = allB[allB.type == "permod"].to_dict("records")
        print(f"[E3] reused sweep_B.csv ({len(allB)} rows)")
    else:
        # --- shared sweep on B
        rowsB = []
        for lam in lambdas:
            r = quick_eval_B(lambda z, l=lam: apply_gap(z, d, l),
                             lambda z, l=lam: apply_gap(z, d, l))
            r.update({"lambda_img": lam, "lambda_txt": lam, "type": "shared", "seed": -1})
            rowsB.append(r)
            print(f"[E3] shared λ={lam:.1f}: I2T={r['I2T_R@1']:.4f} T2I={r['T2I_R@1']:.4f}", flush=True)

        # --- random directions on B
        rowsR = []
        for s, rd in enumerate(rand_dirs):
            for lam in lambdas:
                r = quick_eval_B(lambda z, l=lam, rd=rd: apply_gap(z, rd, l),
                                 lambda z, l=lam, rd=rd: apply_gap(z, rd, l))
                r.update({"lambda_img": lam, "lambda_txt": lam, "type": "random", "seed": s})
                rowsR.append(r)
        print(f"[E3] random sweep done: {len(rowsR)} rows")

        # --- per-modality grid on B
        grid_lams = [round(0.25 * i, 2) for i in range(7)]
        rowsG = []
        for li in grid_lams:
            for lt in grid_lams:
                r = quick_eval_B(lambda z, l=li: apply_gap(z, d, l),
                                 lambda z, l=lt: apply_gap(z, d, l))
                r.update({"lambda_img": li, "lambda_txt": lt, "type": "permod"})
                rowsG.append(r)
        print(f"[E3] per-modality grid done: {len(rowsG)} rows")

        allB = pd.DataFrame(rowsB + rowsR + rowsG)
        allB.to_csv(out / "sweep_B.csv", index=False)

    # --- selection on B
    shared = [r for r in rowsB]
    best_shared = max(shared, key=P2.sel_score)
    best_permod = max(rowsG, key=P2.sel_score)
    base = shared[0]
    selected = {
        "best_shared_lambda": best_shared["lambda_img"],
        "best_shared_score_B": P2.sel_score(best_shared),
        "best_permod": {"lambda_img": best_permod["lambda_img"], "lambda_txt": best_permod["lambda_txt"],
                        "score_B": P2.sel_score(best_permod)},
        "baseline_score_B": P2.sel_score(base),
    }
    P2.save_json(selected, out / "selected.json")
    print(f"[E3] selected shared λ={best_shared['lambda_img']} "
          f"(score {P2.sel_score(best_shared):.4f} vs baseline {P2.sel_score(base):.4f}); "
          f"per-modality λI={best_permod['lambda_img']}, λT={best_permod['lambda_txt']}")

    # --- full evaluation of selected conditions on C + bootstrap
    # A = I - λ d d^T  implements  z -> z - λ (z·d) d
    Id = P2.eye()
    conds = {
        "baseline": (Id, None, Id, None),
        f"shared_lam{best_shared['lambda_img']:g}":
            (Id - best_shared["lambda_img"] * np.outer(d, d), None,
             Id - best_shared["lambda_img"] * np.outer(d, d), None),
        f"permod_{best_permod['lambda_img']:g}x{best_permod['lambda_txt']:g}":
            (Id - best_permod["lambda_img"] * np.outer(d, d), None,
             Id - best_permod["lambda_txt"] * np.outer(d, d), None),
    }
    rowsC, metas = [], {}
    for name, (Ai, bi, At, bt) in conds.items():
        rB, rC, meta = P2.eval_condition(name, Ai, bi, At, bt, splits, bench)
        rowsC.append(rC)
        metas[name] = meta
        print(f"[E3] {name}: C I2T={rC['I2T_R@1']:.4f} T2I={rC['T2I_R@1']:.4f} "
              f"WHU={rC['WHU-RS19_Acc@1']:.4f}")
    P2.save_rows(rowsC, out / "metrics_C.csv")

    boot = []
    for name in conds:
        if name == "baseline":
            continue
        ci, ct = metas[name]["ranks_C"]
        bi2, bt2 = metas["baseline"]["ranks_C"]
        for dm, rc, rb in (("I2T", ci, bi2), ("T2I", ct, bt2)):
            boot.append({"condition": name, "direction": dm, "metric": "R@1",
                         **P2.bootstrap_r1(rc, rb)})
    pd.DataFrame(boot).to_csv(out / "bootstrap_results.csv", index=False)
    for r in boot:
        print(f"[E3] bootstrap {r['condition']} {r['direction']}: dR@1={r['delta']:+.4f} "
              f"95%CI[{r['ci95_lo']:+.4f},{r['ci95_hi']:+.4f}]")

    # --- geometry vs lambda on C (shared sweep)
    rowsGeo = []
    for lam in lambdas:
        zi = apply_gap(splits["img_C"], d, lam)
        zt = apply_gap(splits["txt_C"], d, lam)
        g = P2.geometry_metrics(zi, zt)
        g.update({"lambda": lam})
        rowsGeo.append(g)
    pd.DataFrame(rowsGeo).to_csv(out / "geometry_C.csv", index=False)

    plots(out, lambdas, rowsB, rowsR, rowsG, rowsGeo, d, splits)
    report(out, lambdas, rowsB, rowsR, rowsG, rowsGeo, selected, rowsC, boot)
    P2.record(out, experiment="part2_e3_gap_scaling",
              best_shared_lambda=selected["best_shared_lambda"],
              best_permod=selected["best_permod"])


# ---------------------------------------------------------------- plots
def plots(out, lambdas, rowsB, rowsR, rowsG, rowsGeo, d, splits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as _np
    pd_ = out / "plots"
    lam_arr = _np.array(lambdas)

    def band(rows, key, lo=0.05, hi=0.95):
        df = pd.DataFrame(rows)
        g = df.groupby("lambda_img")[key].agg(["mean", lambda s: s.quantile(lo), lambda s: s.quantile(hi)])
        return g

    # 1. I2T R@K vs lambda (B)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, col, lab in ((1, "I2T_R@1", "R@1"), (5, "I2T_R@5", "R@5"), (10, "I2T_R@10", "R@10")):
        ax.plot(lam_arr, [r[col] * 100 for r in rowsB], "o-", lw=1.5, ms=3, label=f"gap direction {lab}")
    bnd = band([r for r in rowsR], "I2T_R@1")
    ax.fill_between(lam_arr, bnd.iloc[:, 1] * 100, bnd.iloc[:, 2] * 100, color="grey", alpha=0.25,
                    label="random dirs (5–95%)")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("λ (z − λ d dᵀ z)"); ax.set_ylabel("I2T Recall (%, B)")
    P2.style_ax(ax, "I2T retrieval vs gap scaling (B)")
    ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "01_i2t_vs_lambda_B.png")

    # 2. T2I R@K vs lambda (B)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, col, lab in ((1, "T2I_R@1", "R@1"), (5, "T2I_R@5", "R@5"), (10, "T2I_R@10", "R@10")):
        ax.plot(lam_arr, [r[col] * 100 for r in rowsB], "o-", lw=1.5, ms=3, label=f"gap direction {lab}")
    bnd = band([r for r in rowsR], "T2I_R@1")
    ax.fill_between(lam_arr, bnd.iloc[:, 1] * 100, bnd.iloc[:, 2] * 100, color="grey", alpha=0.25,
                    label="random dirs (5–95%)")
    ax.set_xlabel("λ"); ax.set_ylabel("T2I Recall (%, B)")
    P2.style_ax(ax, "T2I retrieval vs gap scaling (B)")
    ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "02_t2i_vs_lambda_B.png")

    # 3. zero-shot accuracy vs lambda (B)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, bname, col in ((axes[0], "WHU-RS19", "WHU-RS19_Acc@1"), (axes[1], "RSICB128", "RSICB128_Acc@1")):
        ax.plot(lam_arr, [r[col] * 100 for r in rowsB], "o-", lw=1.5, ms=3, label="gap direction")
        bnd = band([r for r in rowsR], col)
        ax.fill_between(lam_arr, bnd.iloc[:, 1] * 100, bnd.iloc[:, 2] * 100, color="grey", alpha=0.25,
                        label="random dirs (5–95%)")
        ax.set_xlabel("λ"); ax.set_ylabel(f"{bname} Acc@1 (%, B)")
        P2.style_ax(ax)
        ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "03_zero_shot_vs_lambda_B.png")

    # 4/5. geometry vs lambda (C)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    lam_g = _np.array([g["lambda"] for g in rowsGeo])
    axes[0].plot(lam_g, [g["centroid_distance"] for g in rowsGeo], "o-", ms=3)
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].set_xlabel("λ"); axes[0].set_ylabel("centroid distance (C)")
    P2.style_ax(axes[0], "Residual gap vs λ (C)")
    axes[1].plot(lam_g, [g["paired_sim"] for g in rowsGeo], "o-", ms=3, color="tab:orange")
    axes[1].set_xlabel("λ"); axes[1].set_ylabel("paired sim (C)")
    P2.style_ax(axes[1], "Paired similarity vs λ (C)")
    P2.savefig(fig, pd_ / "04_geometry_vs_lambda_C.png")

    # 6. retrieval vs residual gap (B): shared sweep (curve) vs random (cloud)
    rowsG6 = []
    for lam in lambdas:
        zi = apply_gap(splits["img_B"], d, lam)
        zt = apply_gap(splits["txt_B"], d, lam)
        g = P2.geometry_metrics(zi, zt)
        r = [x for x in rowsB if x["lambda_img"] == lam][0]
        rowsG6.append((g["centroid_distance"], r["I2T_R@1"] * 100, r["T2I_R@1"] * 100))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, idx, lab in ((axes[0], 1, "I2T R@1 (B)"), (axes[1], 2, "T2I R@1 (B)")):
        gaps = _np.array([x[0] for x in rowsG6])
        vals = _np.array([x[idx] for x in rowsG6])
        order = _np.argsort(gaps)
        ax.plot(gaps[order], vals[order], "o-", ms=3, color="tab:blue", label="gap direction")
        rr = pd.DataFrame(rowsR)
        # residual gap for random directions on B (sample a few lambdas to keep it light)
        samp = rr[rr.lambda_img.isin([0.0, 0.5, 1.0])]
        for _, rw in samp.iterrows():
            zi = apply_gap(splits["img_B"], rand_dir(rw["seed"]), float(rw["lambda_img"]))
            zt = apply_gap(splits["txt_B"], rand_dir(rw["seed"]), float(rw["lambda_img"]))
            g = P2.geometry_metrics(zi, zt)
            ax.scatter(g["centroid_distance"], rw[["I2T_R@1", "T2I_R@1"][idx - 1]] * 100,
                       color="grey", alpha=0.6, s=14)
        ax.set_xlabel("residual centroid distance"); ax.set_ylabel(lab)
        P2.style_ax(ax)
        ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "05_retrieval_vs_residual_gap_B.png")
    print(f"[E3] plots saved to {pd_}")


def rand_dir(seed: int) -> np.ndarray:
    r = np.random.default_rng(seed).standard_normal(256)
    return r / np.linalg.norm(r)


# ---------------------------------------------------------------- report
def report(out, lambdas, rowsB, rowsR, rowsG, rowsGeo, selected, rowsC, boot):
    c = {r["condition"]: r for r in rowsC}
    base = c["baseline"]
    sh = [k for k in c if k.startswith("shared")][0]
    pm = [k for k in c if k.startswith("permod")][0]
    bsh = next(r for r in boot if r["condition"] == sh and r["direction"] == "I2T")
    bsh_t = next(r for r in boot if r["condition"] == sh and r["direction"] == "T2I")
    bpm = next(r for r in boot if r["condition"] == pm and r["direction"] == "I2T")
    bpm_t = next(r for r in boot if r["condition"] == pm and r["direction"] == "T2I")

    md = f"""# Part 2 / Experiment 3 — Gap scaling z → z − λ d dᵀ z

**Protocol.** d = normalize(mu_img − mu_txt) fitted on A. Shared sweep λ ∈ {{0,…,1.5}} on B;
random-direction control (10 seeds × same grid) on B; per-modality grid on B. Selected
condition(s) re-evaluated on C with bootstrap CI vs baseline (2000 resamples).

## Selection (on B)

- Best shared λ = **{selected['best_shared_lambda']}** (score {selected['best_shared_score_B']:.4f}
  vs baseline {selected['baseline_score_B']:.4f}).
- Best per-modality pair: λI = {selected['best_permod']['lambda_img']},
  λT = {selected['best_permod']['lambda_txt']} (score {selected['best_permod']['score_B']:.4f}).

## Results (test split C)

| condition | I2T R@1 | T2I R@1 | I2T MRR | T2I MRR | WHU-RS19 Acc@1 | RSICB128 Acc@1 | centroid dist. | paired sim |
|---|---|---|---|---|---|---|---|---|
| baseline | {base['I2T_R@1']*100:.2f}% | {base['T2I_R@1']*100:.3f}% | {base['I2T_MRR']:.4f} | {base['T2I_MRR']:.4f} | {base['WHU-RS19_Acc@1']*100:.2f}% | {base['RSICB128_Acc@1']*100:.2f}% | {base['centroid_distance']:.4f} | {base['paired_sim']:.4f} |
| {sh} | {c[sh]['I2T_R@1']*100:.2f}% | {c[sh]['T2I_R@1']*100:.3f}% | {c[sh]['I2T_MRR']:.4f} | {c[sh]['T2I_MRR']:.4f} | {c[sh]['WHU-RS19_Acc@1']*100:.2f}% | {c[sh]['RSICB128_Acc@1']*100:.2f}% | {c[sh]['centroid_distance']:.4f} | {c[sh]['paired_sim']:.4f} |
| {pm} | {c[pm]['I2T_R@1']*100:.2f}% | {c[pm]['T2I_R@1']*100:.3f}% | {c[pm]['I2T_MRR']:.4f} | {c[pm]['T2I_MRR']:.4f} | {c[pm]['WHU-RS19_Acc@1']*100:.2f}% | {c[pm]['RSICB128_Acc@1']*100:.2f}% | {c[pm]['centroid_distance']:.4f} | {c[pm]['paired_sim']:.4f} |

### Bootstrap 95% CI vs baseline (C)

| condition | I2T ΔR@1 | 95% CI | T2I ΔR@1 | 95% CI |
|---|---|---|---|---|
| {sh} | {bsh['delta']*100:+.2f}pp | [{bsh['ci95_lo']*100:+.2f}, {bsh['ci95_hi']*100:+.2f}] | {bsh_t['delta']*100:+.2f}pp | [{bsh_t['ci95_lo']*100:+.2f}, {bsh_t['ci95_hi']*100:+.2f}] |
| {pm} | {bpm['delta']*100:+.2f}pp | [{bpm['ci95_lo']*100:+.2f}, {bpm['ci95_hi']*100:+.2f}] | {bpm_t['delta']*100:+.2f}pp | [{bpm_t['ci95_lo']*100:+.2f}, {bpm_t['ci95_hi']*100:+.2f}] |

## Interpretation

- The sweep exposes whether the gap axis carries *useful* signal: if performance peaks at an
  interior λ, the axis is partially informative; if it monotonically degrades from λ=0, the
  offset is pure cross-modal glue.
- Random directions test whether *any* one-dimensional removal looks the same (dimensionality
  control).
- `plots/05_retrieval_vs_residual_gap_B.png` deliberately re-plots performance against the
  *residual* gap to show that the gap magnitude is not a performance proxy.

## Plots

1. `plots/01_i2t_vs_lambda_B.png`
2. `plots/02_t2i_vs_lambda_B.png`
3. `plots/03_zero_shot_vs_lambda_B.png`
4. `plots/04_geometry_vs_lambda_C.png`
5. `plots/05_retrieval_vs_residual_gap_B.png`
"""
    (out / "report.md").write_text(md)


if __name__ == "__main__":
    main()
