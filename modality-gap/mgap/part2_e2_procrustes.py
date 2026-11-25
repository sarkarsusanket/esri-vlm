"""Part 2, Experiment 2: Procrustes alignment (explicit cross-modal rotation).

Fit on A: centered matrices X = img_A - mu_i, Y = txt_A - mu_t.
  - it : R  = argmin ||X R - Y||_F   (SVD of X^T Y, det-corrected)
  - ti : R' = argmin ||Y R' - X||_F
  - sym: H  = real orthogonal square root of R  (H H = R, H H^T = I, checked)

Conditions (then L2-normalize, Part-1 convention):
  - it : img -> (z - mu_i) R        txt -> z
  - ti : img -> z                   txt -> (z - mu_t) R'
  - sym: img -> (z - mu_i) H        txt -> (z - mu_t) H^T

Outputs: experiment_02_procrustes/{metrics_B.csv, metrics_C.csv, frobenius_errors.csv,
bootstrap_results.csv, plots/, report.md, run_info.json}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C          # noqa: E402
import part2_common as P2   # noqa: E402


def procrustes(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, dict]:
    """R = argmin ||X R - Y||_F (orthogonal), det-corrected. X,Y: (n, D) centered."""
    M = X.T @ Y
    U, S, Vt = np.linalg.svd(M)
    det = np.linalg.det(U @ Vt)
    if det < 0:
        Vt = Vt.copy()
        Vt[-1] *= -1.0
    R = U @ Vt
    info = {"det_corrected": bool(det < 0), "singular_values": S[:8].tolist()}
    return R, info


def orth_sqrtm(R: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """Real orthogonal matrix H with H H = R (via eigen-decomposition, no sqrt of matrix product)."""
    w, Q = np.linalg.eig(R)
    sqrt_w = np.sqrt(w)
    try:
        H = Q @ np.diag(sqrt_w) @ np.linalg.inv(Q)
    except np.linalg.LinAlgError:
        return None, {"error": "eigenvectors not invertible"}
    max_im = float(np.max(np.abs(np.imag(H))))
    if max_im > 1e-6:
        return None, {"error": f"complex square root, max|Im|={max_im:.2e}"}
    H = np.real(H)
    return H, {
        "max_imag": max_im,
        "resid_HH_minus_R": float(np.linalg.norm(H @ H - R, "fro")),
        "resid_HHt_minus_I": float(np.linalg.norm(H @ H.T - np.eye(len(R)), "fro")),
    }


def main() -> None:
    out = P2.p2_dir("experiment_02_procrustes")
    splits = P2.load_splits()
    bench = P2.load_bench_emb()
    Id = P2.eye()

    imgA, txtA = splits["img_A"], splits["txt_A"]
    mu_i, _ = P2.fit_stats(imgA)
    mu_t, _ = P2.fit_stats(txtA)
    X = imgA.astype(np.float64) - mu_i
    Y = txtA.astype(np.float64) - mu_t

    R, info_it = procrustes(X, Y)
    Rt, info_ti = procrustes(Y, X)
    H, info_sym = orth_sqrtm(R)
    if H is None:
        raise RuntimeError(f"orthogonal square root failed: {info_sym}")

    conds = {
        "baseline": (Id, None, Id, None),
        "it": (R, -mu_i, Id, None),
        "ti": (Id, None, Rt, -mu_t),
        "sym": (H, -mu_i, H.T, -mu_t),
    }

    # Procrustes fit error on A vs held-out B/C (relative Frobenius of the alignment objective)
    def rel_err(diff: np.ndarray, Xi: np.ndarray, Xj: np.ndarray) -> float:
        return float(np.linalg.norm(diff, "fro") / (np.linalg.norm(Xi, "fro") * np.linalg.norm(Xj, "fro")))

    rows_frob = []
    for split in "ABC":
        Xi = splits[f"img_{split}"].astype(np.float64)
        Xt = splits[f"txt_{split}"].astype(np.float64)
        if split == "A":
            Xi_c, Xt_c = X, Y
        else:
            Xi_c, Xt_c = Xi - mu_i, Xt - mu_t
        rows_frob.append({"condition": "it", "split": split,
                          "frob_rel_error": rel_err(Xi_c @ R - Xt_c, Xi_c, Xt_c)})
        rows_frob.append({"condition": "ti", "split": split,
                          "frob_rel_error": rel_err(Xt_c @ Rt - Xi_c, Xt_c, Xi_c)})
        rows_frob.append({"condition": "sym", "split": split,
                          "frob_rel_error": rel_err(Xi_c @ H - Xt_c @ H.T, Xi_c, Xt_c)})
        print(f"[E2] {split}: it={rows_frob[-3]['frob_rel_error']:.4f} "
              f"ti={rows_frob[-2]['frob_rel_error']:.4f} sym={rows_frob[-1]['frob_rel_error']:.4f}")

    import pandas as pd
    pd.DataFrame(rows_frob).to_csv(out / "frobenius_errors.csv", index=False)

    # evaluate conditions on B and C
    rowsB, rowsC, metas = [], [], {}
    for name, (Ai, bi, At, bt) in conds.items():
        rB, rC, meta = P2.eval_condition(name, Ai, bi, At, bt, splits, bench, geometry_B=True)
        rowsB.append(rB)
        rowsC.append(rC)
        metas[name] = meta
        print(f"[E2] {name:8s} B: I2T={rB['I2T_R@1']:.4f} T2I={rB['T2I_R@1']:.4f} | "
              f"C: I2T={rC['I2T_R@1']:.4f} T2I={rC['T2I_R@1']:.4f} WHU={rC['WHU-RS19_Acc@1']:.4f}", flush=True)

    P2.save_rows(rowsB, out / "metrics_B.csv")
    P2.save_rows(rowsC, out / "metrics_C.csv")

    # bootstrap vs baseline on C
    base_i2t, base_t2i = metas["baseline"]["ranks_C"]
    boot = []
    for name in ("it", "ti", "sym"):
        ci, ct = metas[name]["ranks_C"]
        for d, rc, rb in (("I2T", ci, base_i2t), ("T2I", ct, base_t2i)):
            boot.append({"condition": name, "direction": d, "metric": "R@1",
                         **P2.bootstrap_r1(rc, rb)})
    pd.DataFrame(boot).to_csv(out / "bootstrap_results.csv", index=False)
    for r in boot:
        print(f"[E2] bootstrap {r['condition']} {r['direction']}: dR@1={r['delta']:+.4f} "
              f"95%CI[{r['ci95_lo']:+.4f},{r['ci95_hi']:+.4f}]")

    fit_info = {"it": info_it, "ti": info_ti, "sym": info_sym,
                "note": "R from SVD of X^T Y with det correction; H via eig(R) (documented "
                        "in part2_common.orth_sqrtm usage)"}
    P2.save_json(fit_info, out / "fit_info.json")
    plots(out, conds, splits, rowsB, rowsC, rows_frob, boot)
    report(out, rowsB, rowsC, rows_frob, boot, fit_info)
    P2.record(out, experiment="part2_e2_procrustes",
              det_corrected_it=info_it["det_corrected"],
              sym_resid=info_sym["resid_HH_minus_R"])


# ---------------------------------------------------------------- plots
def _sim_block(Z, i, j, size=64):
    n = len(Z)
    S = Z @ Z.T
    return S[i:i + size, j:j + size]


def plots(out, conds, splits, rowsB, rowsC, rows_frob, boot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as _np
    pd_ = out / "plots"
    names = list(conds.keys())

    # 1. retrieval before/after (B and C)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, rows, tag in ((axes[0], rowsB, "B (selection)"), (axes[1], rowsC, "C (report)")):
        x = _np.arange(len(names))
        ax.bar(x - 0.2, [r["I2T_R@1"] * 100 for r in rows], 0.4, label="I2T R@1", color="tab:blue")
        ax.bar(x + 0.2, [r["T2I_R@1"] * 100 for r in rows], 0.4, label="T2I R@1", color="tab:orange")
        ax.set_xticks(x); ax.set_xticklabels(names)
        ax.set_ylabel("Recall@1 (%)"); P2.style_ax(ax, f"Retrieval ({tag})")
        ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "01_retrieval_before_after.png")

    # 2. paired sim + centroid distance before/after (C)
    base = next(r for r in rowsC if r["condition"] == "baseline")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = _np.arange(len(names))
    axes[0].bar(x, [r["paired_sim"] for r in rowsC], 0.6,
                color=["tab:grey"] + ["tab:red"] * 3)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names)
    axes[0].set_ylabel("paired image-text sim"); P2.style_ax(axes[0], "Paired sim (C)")
    axes[1].bar(x, [r["centroid_distance"] for r in rowsC], 0.6,
                color=["tab:grey"] + ["tab:red"] * 3)
    axes[1].set_xticks(x); axes[1].set_xticklabels(names)
    axes[1].set_ylabel("centroid distance"); P2.style_ax(axes[1], "Centroid distance (C)")
    P2.savefig(fig, pd_ / "02_geometry_before_after_C.png")

    # 3. Frobenius error A/B/C
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    conds_ = [n for n in names if n != "baseline"]
    x = _np.arange(len(conds_))
    for si, sp in enumerate("ABC"):
        vals = [r["frob_rel_error"] for r in rows_frob
                if r["split"] == sp and r["condition"] in conds_]
        ax.bar(x + si * 0.25, vals, 0.25, label=f"split {sp}")
    ax.set_xticks(x + 0.25); ax.set_xticklabels(conds_)
    ax.set_yscale("log"); ax.set_ylabel("relative Frobenius error")
    P2.style_ax(ax, "Alignment error across splits")
    ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "03_frobenius_error_ABC.png")

    # 4/5. intra-modal similarity blocks (64x64) before vs sym
    size = 64
    imgC = splits["img_C"]
    txtC = splits["txt_C"]
    c_sym = conds["sym"]
    Zi_base = imgC
    Zt_base = txtC
    Zi_sym = P2.apply_cond(imgC, c_sym[0], c_sym[1])
    Zt_sym = P2.apply_cond(txtC, c_sym[2], c_sym[3])
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.6))
    for col, (Zi, Zt, tag) in enumerate(((Zi_base, Zt_base, "baseline"), (Zi_sym, Zt_sym, "sym"))):
        Sii = Zi[:size] @ Zi[:size].T
        S_tt = Zt[:size] @ Zt[:size].T
        im0 = axes[0, col].imshow(Sii, cmap="viridis", vmin=-0.2, vmax=0.5)
        axes[0, col].set_title(f"image-image ({tag})")
        plt.colorbar(im0, ax=axes[0, col], fraction=0.04)
        im1 = axes[1, col].imshow(S_tt, cmap="viridis", vmin=-0.2, vmax=0.5)
        axes[1, col].set_title(f"text-text ({tag})")
        plt.colorbar(im1, ax=axes[1, col], fraction=0.04)
    P2.savefig(fig, pd_ / "04_intra_sim_blocks_baseline_vs_sym.png")

    # global Pearson of full ii/tt matrices before/after (C)
    def full_pearson(Zi, Zt):
        ii = Zi @ Zi.T
        tt = Zt @ Zt.T
        m = ~_np.eye(len(ii), dtype=bool)
        a = ii[m]; b = tt[m]
        return float(_np.corrcoef(a, b)[0, 1])
    base_p = full_pearson(Zi_base, Zt_base)
    sym_p = full_pearson(Zi_sym, Zt_sym)
    (pd_ / "intra_pearson.txt").write_text(
        f"full-matrix Pearson(img-img vs txt-txt) on C:\nbaseline={base_p:.4f}\nsym={sym_p:.4f}\n")

    # 6. fit error vs held-out (A -> B, C)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for n in [c for c in conds if c != "baseline"]:
        vals = [r["frob_rel_error"] for r in rows_frob if r["condition"] == n]
        ax.plot(list("ABC"), vals, "o-", label=n)
    ax.set_yscale("log"); ax.set_xticks(list("ABC"))
    ax.set_ylabel("relative Frobenius error")
    P2.style_ax(ax, "Fit (A) vs held-out (B, C) alignment error")
    ax.legend(fontsize=8)
    P2.savefig(fig, pd_ / "06_fit_vs_heldout.png")
    print(f"[E2] plots saved to {pd_}")


# ---------------------------------------------------------------- report
def report(out, rowsB, rowsC, rows_frob, boot, fit_info):
    b = {r["condition"]: r for r in rowsB}
    c = {r["condition"]: r for r in rowsC}
    baseB, baseC = b["baseline"], c["baseline"]
    md = """# Part 2 / Experiment 2 — Procrustes alignment

**Protocol.** Rotation(s) fitted on split A (centered, float64, SVD with det correction;
symmetric variant via real orthogonal square root H with H·H=R checked in fit_info.json).
Selected n/a (fixed conditions — all reported). Final metrics on C.

## Results (test split C)

| condition | I2T R@1 | T2I R@1 | I2T R@5 | T2I R@5 | I2T MRR | T2I MRR | WHU-RS19 Acc@1 | RSICB128 Acc@1 | paired sim | centroid dist. |
|---|---|---|---|---|---|---|---|---|---|---|
"""
    for n in ("baseline", "it", "ti", "sym"):
        r = c[n]
        md += (f"| {n} | {r['I2T_R@1']*100:.2f}% | {r['T2I_R@1']*100:.3f}% | "
               f"{r['I2T_R@5']*100:.2f}% | {r['T2I_R@5']*100:.3f}% | {r['I2T_MRR']:.4f} | {r['T2I_MRR']:.4f} | "
               f"{r['WHU-RS19_Acc@1']*100:.2f}% | {r['RSICB128_Acc@1']*100:.2f}% | "
               f"{r['paired_sim']:.4f} | {r['centroid_distance']:.4f} |\n")
    md += "\n### Bootstrap 95% CI vs baseline (C, R@1)\n\n| condition | I2T ΔR@1 | 95% CI | T2I ΔR@1 | 95% CI |\n|---|---|---|---|---|\n"
    for n in ("it", "ti", "sym"):
        bi = next(r for r in boot if r["condition"] == n and r["direction"] == "I2T")
        bt = next(r for r in boot if r["condition"] == n and r["direction"] == "T2I")
        md += (f"| {n} | {bi['delta']*100:+.2f}pp | [{bi['ci95_lo']*100:+.2f}, {bi['ci95_hi']*100:+.2f}] | "
               f"{bt['delta']*100:+.2f}pp | [{bt['ci95_lo']*100:+.2f}, {bt['ci95_hi']*100:+.2f}] |\n")
    md += f"""
## Interpretation

- The Procrustes fit error (relative Frobenius, split A) is small, but the held-out error is what
  matters for retrieval: see `frobenius_errors.csv` and `plots/03_frobenius_error_ABC.png`.
- If I2T improves while T2I is flat, the cross-modal dot product is dominated by the
  image-side mean offset (consistent with the asymmetric centroid norms found in Part 1:
  ‖mu_img‖ ≈ 0.70 vs ‖mu_txt‖ ≈ 0.82 on A).
- Symmetric variant keeps the map invertible: txt' = (z - mu_t) H^T.
- Intra-modal similarity structure: `plots/04_intra_sim_blocks_baseline_vs_sym.png` and
  `intra_pearson.txt` (global Pearson of the full ii/tt matrices on C).

## Plots

1. `plots/01_retrieval_before_after.png`
2. `plots/02_geometry_before_after_C.png`
3. `plots/03_frobenius_error_ABC.png`
4. `plots/04_intra_sim_blocks_baseline_vs_sym.png`
5. `plots/06_fit_vs_heldout.png`
"""
    (out / "report.md").write_text(md)


if __name__ == "__main__":
    main()
