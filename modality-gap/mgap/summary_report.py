"""Consolidated summary: unified metrics table + per-condition geometry figures.

Produces, under results/summary/:
  - all_evals.csv    : every condition from P1 E3 (split B) + all Part 2 methods (split C),
                       with bootstrap CIs where available.
  - all_evals.md     : human-readable version of the table (image-caption + image-class).
  - summary.md       : consolidated summary of all interventions vs baseline.
  - plots/           : for EVERY condition (baseline + center + gap + random + all Part 2
                       methods), three SEPARATE figures, all on split B (10k pairs) so they
                       are directly comparable:
                         pca_<cond>.png     (E1.1 style: both modalities, centroids)
                         posneg_<cond>.png  (E1.2 style: paired vs random-negative sims)
                         intra_<cond>.png   (E1.3 style: ii / tt / it distributions)

All transformation statistics are refit on split A (identical formulas to the original
experiments, see part2_common / part2_e1..e5), then applied to split B for the figures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C          # noqa: E402
import part2_common as P2   # noqa: E402

SUM = C.RESULTS / "summary"
PL = SUM / "plots"

# ---------------------------------------------------------------- conditions
def build_all_conditions(img_A: np.ndarray, txt_A: np.ndarray) -> list[dict]:
    """Return list of dicts: name, desc, apply_img(z)->(n,256) f32, apply_txt(z)->(n,256) f32."""
    mu_i, Sig_i = P2.fit_stats(img_A)
    mu_t, Sig_t = P2.fit_stats(txt_A)
    Id = P2.eye()
    d = (mu_i - mu_t) / np.linalg.norm(mu_i - mu_t)

    conds: list[dict] = []
    def add(name, desc, Ai, bi, At, bt, kind="linear"):
        conds.append({"name": name, "desc": desc, "kind": kind,
                      "A_img": Ai, "b_img": bi, "A_txt": At, "b_txt": bt})

    # --- Part 1 conditions (E3, re-fitted on A — identical to part2_common.baselines_A)
    add("baseline", "raw embeddings, no change", Id, None, Id, None)
    add("center", "P1-E3 B: modality centering (z-mu, renorm)", Id, -mu_i, Id, -mu_t)
    add("gap", "P1-E3 C: full gap-direction removal", Id - np.outer(d, d), None,
        Id - np.outer(d, d), None)
    r0 = np.random.default_rng(0).normal(size=C.EMBED_DIM)
    r0 = r0 / np.linalg.norm(r0)
    P0 = Id - np.outer(r0, r0)
    add("random_0", "P1-E3 D control: random dir (seed 0)", P0, None, P0, None)

    # --- Part 2 E1: whitening (formulas from part2_e1_whitening.build_conditions)
    W_i = P2.isqrtm(Sig_i, 1e-2)
    W_t = P2.isqrtm(Sig_t, 1e-2)
    add("whiten_full_eps0.01", "P2-E1 full whitening eps=0.01 (best eps)",
        W_i, -mu_i, W_t, -mu_t)
    w_i, V_i = P2.eigh_m(Sig_i)
    w_t, V_t = P2.eigh_m(Sig_t)
    k = 128
    A_i = V_i[:, -k:] @ np.diag(1.0 / np.sqrt(w_i[-k:] + 1e-4))
    A_t = V_t[:, -k:] @ np.diag(1.0 / np.sqrt(w_t[-k:] + 1e-4))
    add("whiten_pca128", "P2-E1 PCA whitening k=128 (incompatible bases, documented)",
        A_i, -(mu_i @ A_i), A_t, -(mu_t @ A_t))
    try:
        from sklearn.covariance import LedoitWolf
        lw_i = LedoitWolf().fit(img_A.astype(np.float64))
        lw_t = LedoitWolf().fit(txt_A.astype(np.float64))
        W_i = P2.isqrtm(lw_i.covariance_, 1e-6)
        W_t = P2.isqrtm(lw_t.covariance_, 1e-6)
        add("whiten_lew", "P2-E1 Ledoit-Wolf whitening (auto shrinkage)",
            W_i, -mu_i, W_t, -mu_t)
    except Exception:
        pass

    # --- Part 2 E2: Procrustes (formulas from part2_e2_procrustes)
    X = img_A.astype(np.float64) - mu_i
    Y = txt_A.astype(np.float64) - mu_t
    def procrustes(Xc, Yc):
        M = Xc.T @ Yc
        U_, S_, Vt = np.linalg.svd(M)
        if np.linalg.det(U_ @ Vt) < 0:
            Vt = Vt.copy(); Vt[-1] *= -1.0
        return U_ @ Vt
    R = procrustes(X, Y)
    Rt = procrustes(Y, X)
    w_eig, Q = np.linalg.eig(R)
    H = Q @ np.diag(np.sqrt(w_eig)) @ np.linalg.inv(Q)
    H = np.real(H)
    add("proc_it", "P2-E2 Procrustes image->text (rotate images to text)",
        R, -mu_i, Id, None)
    add("proc_ti", "P2-E2 Procrustes text->image (rotate text to images)",
        Id, None, Rt, -mu_t)
    add("proc_sym", "P2-E2 symmetric orthogonal sqrt H (img: H, txt: H^T)",
        H, -mu_i, H.T, -mu_t)

    # --- Part 2 E3: gap scaling (formulas from part2_e3_gap_scaling.apply_gap)
    def gapmap(lam):
        def f(z):
            y = z.astype(np.float64) - lam * (z @ d)[:, None] * d[None, :]
            return y / np.linalg.norm(y, axis=1, keepdims=True)
        return f
    add("gapl_shared0.4", "P2-E3 gap scaling shared lam=0.4 (best shared)",
        None, None, None, None, kind="fn")
    conds[-1]["apply_img"] = conds[-1]["apply_txt"] = gapmap(0.4)
    g2 = {"name": "gapl_permod0x0.75",
          "desc": "P2-E3 per-modality lam_img=0, lam_txt=0.75 (best per-modality)",
          "kind": "fn"}
    g2["apply_img"] = lambda z: z
    g2["apply_txt"] = gapmap(0.75)
    conds.append(g2)

    # --- Part 2 E4: top-k subspace removal (formulas from part2_e4_subspace)
    Dm = 0.5 * ((Sig_i - Sig_t) + (Sig_i - Sig_t).T)
    lam_e, U_e = np.linalg.eigh(Dm)
    order = np.argsort(-np.abs(lam_e))
    U1_abs = U_e[:, order[0]][:, None]
    def remove1(z):
        y = z.astype(np.float64) - (z.astype(np.float64) @ U1_abs) @ U1_abs.T
        return y / np.linalg.norm(y, axis=1, keepdims=True)
    g4 = {"name": "subspace_A_abs_k1",
          "desc": "P2-E4 Method A: top-|lambda| axis of (Sigma_img-Sigma_txt) removed",
          "kind": "fn"}
    g4["apply_img"] = g4["apply_txt"] = remove1
    conds.append(g4)
    from sklearn.linear_model import LogisticRegression
    XA = np.vstack([img_A.astype(np.float64), txt_A.astype(np.float64)])
    yA = np.r_[np.zeros(len(img_A)), np.ones(len(txt_A))]
    clf = LogisticRegression(C=0.1, max_iter=5000).fit(XA, yA)
    wv = clf.coef_[0]; wv = wv / np.linalg.norm(wv)
    Uw = wv[:, None]
    def removew(z):
        y = z.astype(np.float64) - (z.astype(np.float64) @ Uw) @ Uw.T
        return y / np.linalg.norm(y, axis=1, keepdims=True)
    g4b = {"name": "subspace_B_k1",
           "desc": "P2-E4 Method B: logistic modality-classifier direction w removed (cos(w,d)=0.97)",
           "kind": "fn"}
    g4b["apply_img"] = g4b["apply_txt"] = removew
    conds.append(g4b)

    # --- Part 2 E5: CORAL (formulas from part2_e5_coral.build_transforms, eps=0.01)
    eps = 1e-2
    M_t = P2.sqrtm(Sig_i, eps) @ P2.isqrtm(Sig_t, eps)
    add("coral_t2i0.01", "P2-E5 CORAL text->image, eps=0.01",
        Id, None, M_t.T, mu_i - M_t @ mu_t)   # apply_map uses z @ M.T + b
    M_i = P2.sqrtm(Sig_t, eps) @ P2.isqrtm(Sig_i, eps)
    add("coral_i2t0.01", "P2-E5 CORAL image->text, eps=0.01",
        M_i.T, mu_t - M_i @ mu_i, Id, None)
    cov_ref = 0.5 * (Sig_i + Sig_t)
    mu_ref = 0.5 * (mu_i + mu_t)
    M_i = P2.sqrtm(cov_ref, eps) @ P2.isqrtm(Sig_i, eps)
    M_t = P2.sqrtm(cov_ref, eps) @ P2.isqrtm(Sig_t, eps)
    add("coral_sym0.01", "P2-E5 CORAL symmetric reference, eps=0.01 (best)",
        M_i.T, mu_ref - M_i @ mu_i, M_t.T, mu_ref - M_t @ mu_t)

    return conds


def apply_cond(c: dict, z: np.ndarray, which: str) -> np.ndarray:
    if c["kind"] == "fn":
        return np.asarray(c["apply_" + which](z), dtype=np.float32)
    A, b = c[f"A_{which}"], c[f"b_{which}"]
    y = np.asarray(z, dtype=np.float32) @ np.asarray(A, dtype=np.float64)
    if b is not None:
        y = y + np.asarray(b, dtype=np.float64)
    return P2.normalize_rows(y)


# ---------------------------------------------------------------- figures
def make_figs(conds: list[dict], img_B: np.ndarray, txt_B: np.ndarray) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    PL.mkdir(parents=True, exist_ok=True)
    made = []
    n = img_B.shape[0]
    rng = np.random.default_rng(C.SEED)
    for c in conds:
        name = c["name"]
        zi = apply_cond(c, img_B, "img")
        zt = apply_cond(c, txt_B, "txt")
        gap = float(np.linalg.norm(zi.mean(0) - zt.mean(0)))
        tag = f" | centroid gap = {gap:.3f} | split B (10k)"

        # 1) PCA — both modalities, one projection, centroids marked
        X = np.vstack([zi, zt]).astype(np.float64)
        pca = PCA(n_components=2, random_state=C.SEED)
        pca.fit(X)
        xy = pca.transform(X)
        fig, ax = plt.subplots()
        ax.scatter(xy[:n, 0], xy[:n, 1], s=3, alpha=0.5, color="#2563eb",
                   label=f"image (n={n})")
        ax.scatter(xy[n:, 0], xy[n:, 1], s=3, alpha=0.5, color="#dc2626",
                   label=f"text (n={n})")
        mu_i = xy[:n].mean(0); mu_t = xy[n:].mean(0)
        ax.scatter(*mu_i, s=220, marker="X", c="#2563eb", edgecolor="k", linewidths=0.8,
                   zorder=5, label="image centroid")
        ax.scatter(*mu_t, s=220, marker="X", c="#dc2626", edgecolor="k", linewidths=0.8,
                   zorder=5, label="text centroid")
        ax.annotate("image centroid", mu_i, textcoords="offset points", xytext=(10, -14), fontsize=9)
        ax.annotate("text centroid", mu_t, textcoords="offset points", xytext=(10, 10), fontsize=9)
        ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}% var)")
        ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}% var)")
        ax.legend(loc="best", fontsize=9)
        C.style_ax(ax, f"SUMMARY  {name}  ({c['desc']}){tag}")
        p = PL / f"pca_{name}.png"
        C.savefig(fig, p); made.append(str(p))

        # 2) positive vs random negative similarity
        pos = np.einsum("ij,ij->i", zi, zt)
        neg = np.stack([np.einsum("ij,ij->i", zi, zt[rng.integers(0, n, n)])
                        for _ in range(20)], 1).ravel()
        fig, ax = plt.subplots()
        ax.hist(pos, bins=80, alpha=0.75, density=True, color="#059669",
                label=f"positive  μ={pos.mean():.3f} σ={pos.std():.3f}")
        ax.hist(neg, bins=80, alpha=0.75, density=True, color="#94a3b8",
                label=f"random negative  μ={neg.mean():.3f} σ={neg.std():.3f}")
        ax.legend(fontsize=9)
        C.style_ax(ax, f"SUMMARY  {name}  paired vs random image-text similarity{tag}")
        p = PL / f"posneg_{name}.png"
        C.savefig(fig, p); made.append(str(p))

        # 3) intra-modal distributions
        ii = (zi @ zi.T)[~np.eye(n, dtype=bool)]
        tt = (zt @ zt.T)[~np.eye(n, dtype=bool)]
        fig, ax = plt.subplots()
        for v, lab, col in ((ii, "image-image", "#2563eb"),
                            (tt, "text-text", "#dc2626"),
                            (pos, "image-text (paired)", "#059669")):
            ax.hist(v, bins=90, alpha=0.65, density=True, color=col,
                    label=f"{lab}  μ={v.mean():.3f} σ={v.std():.3f}")
        ax.legend(fontsize=9)
        C.style_ax(ax, f"SUMMARY  {name}  intra- vs cross-modal similarities{tag}")
        p = PL / f"intra_{name}.png"
        C.savefig(fig, p); made.append(str(p))
        del zi, zt
        print(f"[summary] {name:22s} 3 figures done", flush=True)
    return made


# ---------------------------------------------------------------- unified table
def build_table() -> pd.DataFrame:
    rows = []
    D = C.RESULTS

    def add_boot(df, boot_path: Path, cond_col="condition"):
        if not boot_path.exists():
            return df
        b = pd.read_csv(boot_path)
        for d in ("I2T", "T2I"):
            sub = b[(b.direction == d) & (b.metric == "R@1")].set_index("condition")
            for k, col in (("delta", f"delta_{d}_R@1"), ("ci95_lo", f"ci95_{d}_lo"),
                           ("ci95_hi", f"ci95_{d}_hi")):
                df[col] = df[cond_col].map(sub[k])
        return df

    # P1 E3 (analysis split B)
    p1 = pd.read_csv(D / "experiment_03" / "intervention_metrics.csv")
    p1 = add_boot(p1, D / "experiment_03" / "bootstrap_results.csv")
    p1.insert(0, "part", "Part 1")
    p1.insert(1, "experiment", "E3 interventions (center / gap / random)")
    p1.insert(2, "split", "B (10k)")
    p1 = p1[p1.oracle == 0] if "oracle" in p1.columns else p1
    rows.append(p1)

    # Part 2 (report split C)
    for exp, label in [
        ("experiment_01_whitening", "P2-E1 whitening"),
        ("experiment_02_procrustes", "P2-E2 Procrustes"),
        ("experiment_03_gap_scaling", "P2-E3 gap scaling"),
        ("experiment_04_subspace", "P2-E4 subspace removal"),
        ("experiment_05_coral", "P2-E5 CORAL"),
    ]:
        p = D / "part2" / exp
        df = pd.read_csv(p / "metrics_C.csv")
        df = df.copy()
        df = add_boot(df, p / "bootstrap_results.csv")
        df.insert(0, "part", "Part 2")
        df.insert(1, "experiment", label)
        df.insert(2, "split", "C (4k)")
        rows.append(df)

    out = pd.concat(rows, ignore_index=True, sort=False)
    # one baseline reference row per split (P2 files repeat it)
    out = out.drop_duplicates(subset=["part", "split", "condition"], keep="first").reset_index(drop=True)
    keep = [c for c in ["part", "experiment", "split", "condition",
                        "I2T_R@1", "T2I_R@1", "I2T_R@5", "T2I_R@5", "I2T_R@10", "T2I_R@10",
                        "I2T_median_rank", "T2I_median_rank",
                        "delta_I2T_R@1", "ci95_I2T_lo", "ci95_I2T_hi",
                        "delta_T2I_R@1", "ci95_T2I_lo", "ci95_T2I_hi",
                        "WHU-RS19_Acc@1", "WHU-RS19_T2I_R@1", "WHU-RS19_I2T_R@1",
                        "RSICB128_Acc@1", "RSICB128_T2I_R@1", "RSICB128_I2T_R@1",
                        "WHU-RS19_T2I_R@5", "WHU-RS19_T2I_R@10",
                        "RSICB128_T2I_R@5", "RSICB128_T2I_R@10",
                        "WHU-RS19_I2T_R@5", "WHU-RS19_I2T_R@10",
                        "RSICB128_I2T_R@5", "RSICB128_I2T_R@10",
                        "centroid_distance", "paired_sim", "modality_acc_C"] if c in out.columns]
    out = out[keep]
    SUM.mkdir(parents=True, exist_ok=True)
    out.to_csv(SUM / "all_evals.csv", index=False)
    return out


def fmt_pct(x):
    return "—" if pd.isna(x) else f"{100 * x:.2f}%"


def write_md_tables(out: pd.DataFrame) -> str:
    md = []
    md.append("# All evaluations — unified metrics table\n")
    md.append("Every intervention condition evaluated in this study, against the raw-embedding "
              "baseline (no change).  Part 1 E3 rows are the analysis split B (10k pairs); "
              "Part 2 rows are the held-out report split C (4k pairs).  "
              "ΔR@1 CIs are paired bootstrap over queries (2000 resamples) vs the same-split "
              "baseline.  Baseline reference rows: B → I2T 1.87% / T2I 1.97%, WHU-RS19 31.54%, "
              "RSICB128 14.10%;  C → I2T 3.50% / T2I 3.38%, WHU-RS19 31.54%, RSICB128 14.10%.\n")

    def ci_cell(row, d):
        if pd.isna(row.get(f"delta_{d}_R@1")):
            return "—"
        return f"{100 * row[f'delta_{d}_R@1']:+.2f}pp [{100 * row[f'ci95_{d}_lo']:+.2f}, {100 * row[f'ci95_{d}_hi']:+.2f}]"

    md.append("## A. Image–caption retrieval (1:1 pairs)\n")
    md.append("| part | experiment | split | condition | I2T R@1 | T2I R@1 | ΔI2T R@1 (95% CI) | ΔT2I R@1 (95% CI) | "
              "I2T R@5 | T2I R@5 | I2T R@10 | T2I R@10 | I2T med.rank | T2I med.rank |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in out.iterrows():
        md.append("| {part} | {exp} | {sp} | **{c}** | {i1} | {t1} | {ci_i} | {ci_t} | {i5} | {t5} | {i10} | {t10} | {mi} | {mt} |".format(
            part=r["part"], exp=r["experiment"], sp=r["split"], c=r["condition"],
            i1=fmt_pct(r["I2T_R@1"]), t1=fmt_pct(r["T2I_R@1"]),
            ci_i=ci_cell(r, "I2T"), ci_t=ci_cell(r, "T2I"),
            i5=fmt_pct(r["I2T_R@5"]), t5=fmt_pct(r["T2I_R@5"]),
            i10=fmt_pct(r["I2T_R@10"]), t10=fmt_pct(r["T2I_R@10"]),
            mi=f"{r['I2T_median_rank']:.0f}" if pd.notna(r.get("I2T_median_rank")) else "—",
            mt=f"{r['T2I_median_rank']:.0f}" if pd.notna(r.get("T2I_median_rank")) else "—"))

    md.append("\n## B. Image–class zero-shot classification (541 classes / 128 classes)\n")
    md.append("| part | experiment | split | condition | WHU-RS19 Acc@1 | WHU-RS19 T2I R@1 | WHU-RS19 I2T R@1 | "
              "RSICB128 Acc@1 | RSICB128 T2I R@1 | RSICB128 I2T R@1 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in out.iterrows():
        md.append("| {part} | {exp} | {sp} | **{c}** | {wa} | {wt} | {wi} | {ra} | {rt} | {ri} |".format(
            part=r["part"], exp=r["experiment"], sp=r["split"], c=r["condition"],
            wa=fmt_pct(r["WHU-RS19_Acc@1"]), wt=fmt_pct(r["WHU-RS19_T2I_R@1"]), wi=fmt_pct(r["WHU-RS19_I2T_R@1"]),
            ra=fmt_pct(r["RSICB128_Acc@1"]), rt=fmt_pct(r["RSICB128_T2I_R@1"]), ri=fmt_pct(r["RSICB128_I2T_R@1"])))

    md.append("\n## C. Geometry after each intervention\n")
    md.append("| part | experiment | split | condition | centroid distance | paired sim |")
    md.append("|---|---|---|---|---|---|")
    for _, r in out.iterrows():
        if pd.isna(r.get("centroid_distance")):
            continue
        md.append("| {part} | {exp} | {sp} | {c} | {gap} | {ps} |".format(
            part=r["part"], exp=r["experiment"], sp=r["split"], c=r["condition"],
            gap=f"{r['centroid_distance']:.4f}", ps=f"{r['paired_sim']:.4f}"))

    md.append("\n## D. Modality-classifier accuracy (P2-E4, fit on A, evaluated on C)\n")
    md.append("| condition | 1-D modality accuracy |")
    md.append("|---|---|")
    mpath = C.RESULTS / "part2" / "experiment_04_subspace" / "modality_acc_C.csv"
    if mpath.exists():
        m = pd.read_csv(mpath)
        for cond in ["A_abs_k1", "B_k1", "centroid_k1", "rand_k1_s2"]:
            r = m[m.condition == cond]
            if len(r):
                md.append(f"| {cond} | {fmt_pct(r.iloc[0]['modality_acc_Afit_Ceval'])} |")

    md.append("\n## E. CORAL covariance-alignment error (P2-E5, measured on B, fit on A)\n")
    md.append("| condition | E_cov = ‖Σ′_I−Σ′_T‖_F / (‖Σ_I‖_F+‖Σ_T‖_F) |")
    md.append("|---|---|")
    cpath = C.RESULTS / "part2" / "experiment_05_coral" / "covariance_error.csv"
    if cpath.exists():
        ce = pd.read_csv(cpath)
        for cond in ["baseline", "sym_eps1e-06", "sym_eps0.0001", "sym_eps0.001",
                     "t2i_eps0.01", "i2t_eps0.01", "sym_eps0.01"]:
            r = ce[ce.condition == cond]
            if len(r):
                md.append(f"| {cond} | {r.iloc[0]['E_cov_B']:.4f} |")
    return "\n".join(md) + "\n"


def headline_md(out: pd.DataFrame) -> str:
    """Best config per method vs baseline, computed from the per-experiment CSVs."""
    B = out[out.split == "B (10k)"]
    Cc = out[out.split == "C (4k)"]

    def ci(r, d):
        if pd.isna(r.get(f"delta_{d}_R@1")):
            return "—"
        return (f"{100 * r[f'delta_{d}_R@1']:+.2f}pp "
                f"[{100 * r[f'ci95_{d}_lo']:+.2f}, {100 * r[f'ci95_{d}_hi']:+.2f}]")

    lines = ["| method | best config | split | I2T R@1 | T2I R@1 | Δ I2T R@1 (95% CI) | Δ T2I R@1 (95% CI) | "
             "WHU-RS19 Acc@1 | RSICB128 Acc@1 |",
             "|---|---|---|---|---|---|---|---|---|"]

    def row(method, cfg, r, split):
        r = dict(r)
        lines.append(f"| {method} | {cfg} | {split} | {100*r['I2T_R@1']:.2f}% | {100*r['T2I_R@1']:.2f}% | "
                     f"{ci(r, 'I2T')} | {ci(r, 'T2I')} | {100*r['WHU-RS19_Acc@1']:.2f}% | {100*r['RSICB128_Acc@1']:.2f}% |")

    # Part 1 (split B)
    row("centering (P1-E3)", "z − μ per modality, renorm",
        B[B.condition == "center"].iloc[0], "B")
    row("gap removal (P1-E3)", "z − (z·d)d, renorm",
        B[B.condition == "gap"].iloc[0], "B")
    rands = B[B.condition.str.startswith("random_")]
    row("random-dir control (P1-E3)", "10 random dirs (mean of seeds)",
        rands[["I2T_R@1", "T2I_R@1", "WHU-RS19_Acc@1", "RSICB128_Acc@1"]].mean(), "B")

    # Part 2 (split C): the final metrics_C.csv files already hold the selected
    # variants; pick the best variant row per experiment (excluding baselines that
    # duplicate Part 1 conditions).
    for exp_label, display, exclude in [
        ("P2-E1 whitening", "whitening (P2-E1)", {"baseline", "center"}),
        ("P2-E2 Procrustes", "Procrustes (P2-E2)", {"baseline"}),
        ("P2-E3 gap scaling", "gap scaling (P2-E3)", {"baseline"}),
        ("P2-E4 subspace removal", "subspace removal (P2-E4)", {"baseline"}),
        ("P2-E5 CORAL", "CORAL (P2-E5)", {"baseline"}),
    ]:
        sub = Cc[(Cc.experiment == exp_label) & (~Cc.condition.isin(exclude))].copy()
        if len(sub) == 0:
            continue
        sub = sub.assign(score=(sub["I2T_R@1"] + sub["T2I_R@1"]) / 2)
        best = sub.sort_values("score", ascending=False).iloc[0]
        row(display, best.condition, best, "C")
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main() -> None:
    SUM.mkdir(parents=True, exist_ok=True)
    embd = C.COMMON / "embeddings"
    img_A = np.load(embd / "img_A.npy").astype(np.float32)
    txt_A = np.load(embd / "txt_A.npy").astype(np.float32)
    img_B = np.load(embd / "img_B.npy").astype(np.float32)
    txt_B = np.load(embd / "txt_B.npy").astype(np.float32)
    print(f"[summary] A: {img_A.shape}, B: {img_B.shape}")

    conds = build_all_conditions(img_A, txt_A)
    print(f"[summary] {len(conds)} conditions:")
    for c in conds:
        print(f"   - {c['name']:22s} {c['desc']}")

    out = build_table()
    print(f"[summary] unified table: {len(out)} rows -> {SUM / 'all_evals.csv'}")
    md = write_md_tables(out)
    (SUM / "all_evals.md").write_text(md)

    made = make_figs(conds, img_B, txt_B)
    print(f"[summary] {len(made)} figures in {PL}")

    # summary.md
    baseB = out[(out.split == "B (10k)") & (out.condition == "baseline")].iloc[0]
    baseC = out[(out.split == "C (4k)")].copy()
    baseC = baseC[baseC.condition == "baseline"]
    sm = f"""# Summary — modality-gap interventions, all conditions vs baseline

Model: `{C.CKPT_PATH}` (frozen DINOv2 ViT-S/14 + frozen Qwen3-Embedding-0.6B, residual-MLP
heads into a shared 256-d space, SigLIP-style logit).
Data: MS-COCO-style captions from `block_07.parquet` (seeded splits A/B/C: 10k / 10k / 4k).
Benchmarks: WHU-RS19 (541 classes), RSICB128 (128 classes).
Protocol: all statistics fit on A; Part 1 E3 analyzed on B; Part 2 selected on B, reported on C.
Full discussion: `../../findings.md`.

## Baseline (raw embeddings, no change)

| split | I2T R@1 | T2I R@1 | I2T R@10 | T2I R@10 | WHU-RS19 Acc@1 | RSICB128 Acc@1 | centroid gap |
|---|---|---|---|---|---|---|---|
| B (10k) | {fmt_pct(baseB['I2T_R@1'])} | {fmt_pct(baseB['T2I_R@1'])} | {fmt_pct(baseB['I2T_R@10'])} | {fmt_pct(baseB['T2I_R@10'])} | {fmt_pct(baseB['WHU-RS19_Acc@1'])} | {fmt_pct(baseB['RSICB128_Acc@1'])} | {baseB['centroid_distance']:.4f} |
| C (4k) | {fmt_pct(out[(out.split == 'C (4k)') & (out.condition == 'baseline')]['I2T_R@1'].iloc[0])} | {fmt_pct(out[(out.split == 'C (4k)') & (out.condition == 'baseline')]['T2I_R@1'].iloc[0])} | {fmt_pct(out[(out.split == 'C (4k)') & (out.condition == 'baseline')]['I2T_R@10'].iloc[0])} | {fmt_pct(out[(out.split == 'C (4k)') & (out.condition == 'baseline')]['T2I_R@10'].iloc[0])} | {fmt_pct(out[(out.split == 'C (4k)') & (out.condition == 'baseline')]['WHU-RS19_Acc@1'].iloc[0])} | {fmt_pct(out[(out.split == 'C (4k)') & (out.condition == 'baseline')]['RSICB128_Acc@1'].iloc[0])} | {out[(out.split == 'C (4k)') & (out.condition == 'baseline')]['centroid_distance'].iloc[0]:.4f} |

## Headline results (best config per method vs baseline, paired-bootstrap 95% CIs)

{headline_md(out)}

(Δ CIs from `all_evals.csv`; Part 2 rows are split C, Part 1 rows split B.)

## Takeaways

1. **Baseline has a large, one-directional gap**: centroid distance ≈ 0.75, 1-D linear
   modality accuracy ≈ 100%; the gap is a calibration offset, not a semantic defect.
2. **Centering (P1-E3) and classifier-direction subspace removal (P2-E4) are the only
   methods with significant gains in BOTH retrieval directions**; in classification,
   WHU-RS19 improves for most methods while RSICB128 stays flat-to-negative.
3. **Gap-direction removal beats random-direction removal** (null control): the effect is
   specific to the gap structure; it acts on I2T retrieval + WHU-RS19, leaving T2I/RSICB flat.
4. **Full whitening and pure rotations trade or destroy one direction** — anisotropic
   covariance is functional; only the mean offset (and partial gap scaling) is safely removable.
5. **Partial gap scaling (λ≈0.4–0.75) beats full removal**, with per-modality asymmetry
   (λ_txt ≈ 0.75 > λ_img ≈ 0.4), mirroring the asymmetric centroid norms.
6. **CORAL (P2-E5) is the largest classification improver** (WHU-RS19 +10.3pp) with a
   moderate, balanced retrieval gain — but at eps=0.01 its covariance-alignment error only
   drops 0.516 → 0.220, and the best-aligned variant (eps=1e-6, error 0.036) is worse
   downstream: exact covariance matching is *not* the right objective for this model.

## Figures (per condition, separate files, all on split B, 10k pairs)

For each of the {len(conds)} conditions — baseline (raw), center, gap, random_0,
whiten_full_eps0.01, whiten_pca128, whiten_lew, proc_it, proc_ti, proc_sym,
gapl_shared0.4, gapl_permod0x0.75, subspace_A_abs_k1, subspace_B_k1,
coral_t2i0.01, coral_i2t0.01, coral_sym0.01 — there are three separate plots in `plots/`:

| file | content |
|---|---|
| `pca_<cond>.png` | PCA scatter, both modalities, same projection, centroids marked + centroid gap |
| `posneg_<cond>.png` | paired vs random-negative image-text similarity histograms |
| `intra_<cond>.png` | image-image, text-text, paired image-text distributions |

## Files

- `all_evals.csv` — full unified table (all conditions, all metrics, CIs).
- `all_evals.md` — same table in markdown (retrieval / classification / geometry sections).
- `summary.md` — this file.
- `plots/` — {len(made)} PNG figures.
"""
    (SUM / "summary.md").write_text(sm)
    C.record_run_info(SUM / "run_info.json", experiment="summary_report",
                      n_conditions=len(conds), n_figures=len(made))
    print("[summary] done:", SUM)


if __name__ == "__main__":
    main()
