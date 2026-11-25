"""Part 3: partial gap scaling z -> normalize(z - lambda (z.d) d), full evaluation.

Stages (all cached under /data/susanket/vlm/mod-gap/results/):
  1. fit_direction    - d = normalize(mu_img - mu_txt) on the D pool (500k block_07
                        pairs, seed 300, disjoint from A/B/C); compare with the 10k
                        A-pool direction from Part 2 E3.
  2. bench_embeddings - checkpoint heads on the backbone features of all 10
                        eval/eval.py benchmarks -> 256-d normalized embeddings.
  3. sweep            - lambda in [0, 1.5] step 0.05 (0 = no intervention),
                        shared lambda on both modalities, full + MRL(128/64)
                        metrics on every benchmark.
  4. bootstrap        - 95% CI of the best lambda vs baseline, paired over queries.
  5. plots / report   - figures + all tables.

Usage:
    python mgap/part3_gap_scaling_eval.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402
import part3_common as P3  # noqa: E402

LAMBDA_GRID = np.round(np.arange(0.0, 1.5001, 0.05), 2)  # 31 values, 0.0 = baseline
DIMS = [256, 128, 64]
BOOT = 2000

CLASS_METRICS = ["Acc@1", "Acc@5", "T2I_R@1", "T2I_R@5", "T2I_R@10",
                 "I2T_R@1", "I2T_R@5", "I2T_R@10"]
CAP_METRICS = ["I2T_R@1", "I2T_R@5", "I2T_R@10", "T2I_R@1", "T2I_R@5", "T2I_R@10",
               "I2T_median_rank", "T2I_median_rank", "I2T_MRR", "T2I_MRR"]


# ---------------------------------------------------------------- stage 1: fit d
def fit_direction() -> tuple[np.ndarray, dict]:
    cache = P3.p3_dir("fit")
    d_path = cache / "d.npy"
    if d_path.exists():
        d = np.load(d_path)
        info = json.loads((cache / "fit_info.json").read_text())
        return d, info

    import torch
    sub = dict(np.load(C.COMMON / "subsets.npz", allow_pickle=False))
    idx = np.sort(sub["D"])  # 500k rows of block_07 (sft_feat offsets)
    heads = C.load_head_state()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    heads["image_proj"] = heads["image_proj"].to(dev)
    heads["text_proj"] = heads["text_proj"].to(dev)

    img_f = np.load(f"{C.SFT_FEAT}/image.npy", mmap_mode="r")
    txt_f = np.load(f"{C.SFT_FEAT}/text.npy", mmap_mode="r")
    zimg, ztxt = [], []
    bs = 32768
    for c0 in range(0, len(idx), bs):
        c = idx[c0:c0 + bs]
        img = torch.from_numpy(np.asarray(img_f[c], dtype=np.float32)).to(dev)
        txt = torch.from_numpy(np.asarray(txt_f[c], dtype=np.float32)).to(dev)
        with torch.no_grad():
            a, b = C.apply_heads(img, txt, heads["image_proj"], heads["text_proj"])
        zimg.append(a.cpu().numpy())
        ztxt.append(b.cpu().numpy())
        del img, txt, a, b
    zimg = np.concatenate(zimg)
    ztxt = np.concatenate(ztxt)

    mu_i = zimg.mean(axis=0, dtype=np.float64)
    mu_t = ztxt.mean(axis=0, dtype=np.float64)
    d = (mu_i - mu_t)
    d = d / np.linalg.norm(d)

    # Part 2 E3 direction (A pool, 10k) for stability comparison
    a_img = np.load(C.COMMON / "embeddings/img_A.npy")
    a_txt = np.load(C.COMMON / "embeddings/txt_A.npy")
    d_a = np.asarray(a_img.mean(0) - a_txt.mean(0), dtype=np.float64)
    d_a = d_a / np.linalg.norm(d_a)

    info = {
        "n_fit": int(len(idx)), "seed": 300,
        "source": "block_07 rows (sft_feat offsets), D pool from common/subsets.npz, disjoint from A/B/C",
        "gap_norm": float(np.linalg.norm(mu_i - mu_t)),
        "angle_deg": float(np.degrees(np.arccos(np.clip(mu_i @ mu_t / (np.linalg.norm(mu_i) * np.linalg.norm(mu_t)), -1, 1)))),
        "cos_dA_dD": float(np.clip(d_a @ d, -1, 1)),
        "angle_dA_dD_deg": float(np.degrees(np.arccos(np.clip(d_a @ d, -1, 1)))),
        "d_top10_abs_components": {int(i): float(abs(d[i])) for i in np.argsort(-np.abs(d))[:10]},
        "paired_sim_fit": float(np.mean(np.einsum("ij,ij->i", zimg, ztxt))),
        "centroid_dist_fit": float(np.linalg.norm(mu_i - mu_t)),
    }
    np.save(d_path, d.astype(np.float64))
    np.save(cache / "d_A.npy", d_a.astype(np.float64))
    np.save(cache / "zimg_D.npy", zimg.astype(np.float32))
    np.save(cache / "ztxt_D.npy", ztxt.astype(np.float32))
    (cache / "fit_info.json").write_text(json.dumps(info, indent=2))
    print(f"[fit] n={info['n_fit']} gap={info['gap_norm']:.4f} angle={info['angle_deg']:.2f}deg "
          f"cos(d_A,d_D)={info['cos_dA_dD']:.4f}")
    return d, info


# ---------------------------------------------------------------- stage 2: bench embeddings
def bench_embeddings() -> dict:
    embd = P3.EMB_CACHE
    embd.mkdir(parents=True, exist_ok=True)
    import torch
    heads = C.load_head_state()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    heads["image_proj"] = heads["image_proj"].to(dev)
    heads["text_proj"] = heads["text_proj"].to(dev)

    out = {}
    for b in P3.ALL_BENCHES:
        ef = embd / f"{b}_img.npy"
        if ef.exists() and (embd / f"{b}_txt.npy").exists():
            out[b] = _load_bench_emb(b)
            continue
        bi = np.load(P3.BACKBONE_CACHE / f"{b}_img.npy")
        bt = np.load(P3.BACKBONE_CACHE / f"{b}_txt.npy")
        zi = torch.from_numpy(bi.astype(np.float32)).to(dev)
        zt = torch.from_numpy(bt.astype(np.float32)).to(dev)
        with torch.no_grad():
            a, bb = C.apply_heads(zi, zt, heads["image_proj"], heads["text_proj"])
        zi = P3.normalize_rows(a.cpu().numpy())
        zt = P3.normalize_rows(bb.cpu().numpy())
        np.save(embd / f"{b}_img.npy", zi)
        np.save(embd / f"{b}_txt.npy", zt)
        out[b] = _load_bench_emb(b)
        print(f"[emb] {b}: img {zi.shape} txt {zt.shape}")
    # sanity vs Part-1/2 cached bench embeddings (WHU-RS19, RSICB128)
    sanity = {}
    for b in ("WHU-RS19", "RSICB128"):
        old = np.load(C.COMMON / "bench_emb" / f"{b}_img.npy")
        new = out[b]["img"]
        cos = float((old * new).sum(1).mean())
        sanity[b] = cos
        print(f"[sanity] {b}: cosine(new256, old256) = {cos:.5f}")
    (embd / "sanity_vs_old_bench.json").write_text(json.dumps(sanity, indent=2))
    return out


def _load_bench_emb(b: str) -> dict:
    d = P3.EMB_CACHE
    img = np.load(d / f"{b}_img.npy")
    txt = np.load(d / f"{b}_txt.npy")
    # labels/classes live in the backbone cache (written by part3_extract.py)
    bb = P3.BACKBONE_CACHE
    labels = np.load(bb / f"{b}_labels.npy") if (bb / f"{b}_labels.npy").exists() else None
    classes = json.loads((bb / f"{b}_classes.json").read_text()) if (bb / f"{b}_classes.json").exists() else None
    return {"img": img, "txt": txt, "labels": labels, "classes": classes,
            "type": "class" if b in P3.BENCH_CLASS else "caption"}


# ---------------------------------------------------------------- stage 3: sweep
def primary_metric_row(bench: str, row: dict) -> float:
    if bench in P3.BENCH_CLASS:
        return row["Acc@1"]
    return 0.5 * (row["I2T_R@1"] + row["T2I_R@1"])


def sweep(d: np.ndarray, benches: dict) -> list[dict]:
    """Full lambda sweep on all benchmarks and dims."""
    rows = []
    for b, e in benches.items():
        img, txt, labels = e["img"], e["txt"], e["labels"]
        metrics = CLASS_METRICS if b in P3.BENCH_CLASS else CAP_METRICS
        for lam in LAMBDA_GRID:
            zi = P3.apply_gap(img, d, lam)
            zt = P3.apply_gap(txt, d, lam)
            for dim in DIMS:
                zi_d = zi if dim == 256 else P3.mrl(zi, dim)
                zt_d = zt if dim == 256 else P3.mrl(zt, dim)
                if b in P3.BENCH_CLASS:
                    sim = zt_d @ zi_d.T
                    m = P3.class_metrics(sim, labels)
                else:
                    sim = zt_d @ zi_d.T
                    m, ri, rt = P3.caption_metrics(sim)
                row = {"lambda": float(lam), "bench": b, "dim": dim}
                for k in metrics:
                    row[k] = m[k]
                rows.append(row)
        print(f"[sweep] {b}: done ({len(LAMBDA_GRID)} lambdas x {len(DIMS)} dims)")
    return rows


def pick_best_lambda(rows: list[dict]) -> float:
    df = pd.DataFrame(rows)
    df = df[df["dim"] == 256].copy()
    base = df[df["lambda"] == 0.0].set_index("bench")
    score = {}
    for lam in LAMBDA_GRID[1:]:
        s = 0.0
        for b in base.index:
            r = df[(df["lambda"] == lam) & (df["bench"] == b)].iloc[0]
            s += primary_metric_row(b, r.to_dict()) - primary_metric_row(b, base.loc[b].to_dict())
        score[float(lam)] = s / len(base.index)
    best = max(score, key=score.get)
    return float(best)


def bootstrap(best_lam: float, d: np.ndarray, benches: dict) -> list[dict]:
    out = []
    for b, e in benches.items():
        img, txt, labels = e["img"], e["txt"], e["labels"]
        res = {"bench": b, "lambda": best_lam}
        if b in P3.BENCH_CLASS:
            sim0 = txt @ img.T
            hitI0 = (np.argmax(sim0, axis=0) == labels)
            hitT0 = np.array([np.any(labels[np.argsort(-sim0[i])[:1]] == i) for i in range(len(txt))])
            zi = P3.apply_gap(img, d, best_lam)
            zt = P3.apply_gap(txt, d, best_lam)
            sim1 = zt @ zi.T
            hitI1 = (np.argmax(sim1, axis=0) == labels)
            hitT1 = np.array([np.any(labels[np.argsort(-sim1[i])[:1]] == i) for i in range(len(txt))])
            for name, h0, h1 in (("Acc@1(I2T)", hitI0, hitI1), ("T2I_R@1", hitT0, hitT1)):
                r = P3.bootstrap_diff(h1.astype(np.float64), h0.astype(np.float64), n_boot=BOOT)
                res.update({f"{name}_base": float(h0.mean()), f"{name}_cond": float(h1.mean()),
                            f"{name}_delta_pp": r["delta"] * 100,
                            f"{name}_ci_lo_pp": r["ci95_lo"] * 100, f"{name}_ci_hi_pp": r["ci95_hi"] * 100})
        else:
            sim0 = txt @ img.T
            diag0 = np.diag(sim0)
            rI0 = (sim0 > diag0[None, :]).sum(axis=0) + 1
            rT0 = (sim0 > diag0[:, None]).sum(axis=1) + 1
            zi = P3.apply_gap(img, d, best_lam)
            zt = P3.apply_gap(txt, d, best_lam)
            sim1 = zt @ zi.T
            diag1 = np.diag(sim1)
            rI1 = (sim1 > diag1[None, :]).sum(axis=0) + 1
            rT1 = (sim1 > diag1[:, None]).sum(axis=1) + 1
            for name, h0, h1 in (("I2T_R@1", (rI0 <= 1).astype(np.float64), (rI1 <= 1).astype(np.float64)),
                                 ("T2I_R@1", (rT0 <= 1).astype(np.float64), (rT1 <= 1).astype(np.float64))):
                r = P3.bootstrap_diff(h1, h0, n_boot=BOOT)
                res.update({f"{name}_base": float(h0.mean()), f"{name}_cond": float(h1.mean()),
                            f"{name}_delta_pp": r["delta"] * 100,
                            f"{name}_ci_lo_pp": r["ci95_lo"] * 100, f"{name}_ci_hi_pp": r["ci95_hi"] * 100})
        out.append(res)
        parts = []
        for k in res:
            if k.endswith("_delta_pp"):
                base_k = k.replace("_delta_pp", "")
                parts.append(f"{base_k}: {res[k]:+.2f}pp [{res[base_k + '_ci_lo_pp']:+.2f}, {res[base_k + '_ci_hi_pp']:+.2f}]")
        print(f"[bootstrap] {b}: " + "  ".join(parts))
    return out


# ---------------------------------------------------------------- stage 5: plots
def plots(d: np.ndarray, info: dict, rows: list[dict], best_lam: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = P3.p3_dir("plots")
    df = pd.DataFrame(rows)
    d256 = df[df["dim"] == 256]
    base = d256[d256["lambda"] == 0.0].set_index("bench")

    # 1. class Acc@1 vs lambda
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, b in zip(axes.ravel(), P3.BENCH_CLASS + [""] * 2):
        if b:
            sub = d256[d256["bench"] == b]
            ax.plot(sub["lambda"], sub["Acc@1"] * 100, "o-", ms=3, color="#2563eb")
            ax.axhline(base.loc[b, "Acc@1"] * 100, color="#94a3b8", lw=1, ls="--", label=f"baseline {base.loc[b,'Acc@1']*100:.2f}%")
            ax.axvline(best_lam, color="#f59e0b", lw=1, ls=":")
            ax.set_title(f"{b}  (Δ@λ*={100*(sub[sub['lambda']==best_lam]['Acc@1'].iloc[0]-base.loc[b,'Acc@1']):+.2f}pp)")
            ax.legend(fontsize=8)
        else:
            ax.axis("off")
    fig.suptitle("E3-follow-up: zero-shot accuracy vs partial gap scaling λ (256-d)", y=0.995, fontsize=13)
    fig.tight_layout()
    P3.savefig(fig, out / "p3_01_class_acc_vs_lambda.png")

    # 2. caption R@1 vs lambda
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, b in zip(axes, P3.BENCH_CAP):
        sub = d256[d256["bench"] == b]
        ax.plot(sub["lambda"], sub["I2T_R@1"] * 100, "o-", ms=3, label="I2T R@1", color="#2563eb")
        ax.plot(sub["lambda"], sub["T2I_R@1"] * 100, "s-", ms=3, label="T2I R@1", color="#dc2626")
        ax.axhline(base.loc[b, "I2T_R@1"] * 100, color="#2563eb", lw=1, ls="--", alpha=0.5)
        ax.axhline(base.loc[b, "T2I_R@1"] * 100, color="#dc2626", lw=1, ls="--", alpha=0.5)
        ax.axvline(best_lam, color="#f59e0b", lw=1, ls=":")
        ax.set_title(b)
        ax.legend(fontsize=8)
    fig.suptitle("Caption retrieval R@1 vs λ (256-d); dashed = baseline (λ=0)", y=1.02, fontsize=13)
    fig.tight_layout()
    P3.savefig(fig, out / "p3_02_caption_r1_vs_lambda.png")

    # 3. MRL dims vs lambda (macro over benches)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, benches_, metric in ((axes[0], P3.BENCH_CLASS, "Acc@1"), (axes[1], P3.BENCH_CAP, "I2T_R@1")):
        for dim, col in ((256, "#2563eb"), (128, "#059669"), (64, "#dc2626")):
            sub = df[df["dim"] == dim]
            g = sub[sub["bench"].isin(benches_)].groupby("lambda")[metric].mean() * 100
            ax.plot(g.index, g.values, "o-", ms=3, color=col, label=f"dim {dim}")
        ax.set_title(f"Macro-avg {metric} ({'class' if benches_ is P3.BENCH_CLASS else 'caption'})")
        ax.legend(fontsize=9)
    fig.suptitle("MRL truncation after gap scaling vs λ", fontsize=13)
    fig.tight_layout()
    P3.savefig(fig, out / "p3_03_mrl_vs_lambda.png")

    # 4. delta heatmap (256-d, all metrics)
    long = df[df["dim"] == 256].copy()
    piv = long.pivot(index="lambda", columns="bench", values="Acc@1") if False else None
    benches = P3.ALL_BENCHES
    cols = []
    for b in benches:
        m = "Acc@1" if b in P3.BENCH_CLASS else "I2T_R@1"
        cols.append((b, m))
    X = np.zeros((len(LAMBDA_GRID), len(benches)))
    for j, b in enumerate(benches):
        m = "Acc@1" if b in P3.BENCH_CLASS else "I2T_R@1"
        v = long[long["bench"] == b].set_index("lambda")[m].reindex(LAMBDA_GRID).to_numpy()
        X[:, j] = (v - v[0]) * 100
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(X, aspect="auto", cmap="RdBu_r", vmin=-X[1:].max(), vmax=X[1:].max())
    ax.set_yticks(range(len(LAMBDA_GRID)), [f"{l:.2f}" for l in LAMBDA_GRID])
    ax.set_xticks(range(len(benches)), [f"{b}\n{'Acc' if b in P3.BENCH_CLASS else 'I2T R@1'}" for b in benches], rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    for i in range(len(LAMBDA_GRID)):
        for j in range(len(benches)):
            if i == 0:
                continue
            ax.text(j, i, f"{X[i,j]:+.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(X[i, j]) > 0.4 * max(1e-9, X[1:].max()) else "#334155")
    fig.colorbar(im, ax=ax, label="Δ vs baseline (pp)")
    P3.style_ax(ax, "Δ primary metric vs baseline (λ=0), 256-d")
    P3.savefig(fig, out / "p3_04_delta_heatmap.png")

    # 5. geometry vs lambda on eval split B
    img = np.load(C.COMMON / "embeddings/img_B.npy")
    txt = np.load(C.COMMON / "embeddings/txt_B.npy")
    lam = LAMBDA_GRID
    gap = np.zeros(len(lam))
    ang = np.zeros(len(lam))
    psim = np.zeros(len(lam))
    for i, l in enumerate(lam):
        zi = P3.apply_gap(img, d, l)
        zt = P3.apply_gap(txt, d, l)
        mu_i = zi.mean(0, dtype=np.float64)
        mu_t = zt.mean(0, dtype=np.float64)
        gap[i] = np.linalg.norm(mu_i - mu_t)
        ang[i] = np.degrees(np.arccos(np.clip(mu_i @ mu_t / (np.linalg.norm(mu_i) * np.linalg.norm(mu_t)), -1, 1)))
        psim[i] = float(np.mean(zi * zt))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, v, t in ((axes[0], gap, "centroid distance"), (axes[1], ang, "angular separation (deg)"), (axes[2], psim, "paired similarity")):
        ax.plot(lam, v, "o-", ms=3, color="#2563eb")
        ax.set_title(t)
    fig.suptitle(f"Gap geometry vs λ on eval split B (d fitted on {info['n_fit']:,} pairs)", fontsize=13)
    fig.tight_layout()
    P3.savefig(fig, out / "p3_05_geometry_vs_lambda.png")

    # 6. d stability: A (10k) vs D (500k)
    dA = np.load(P3.p3_dir("fit") / "d_A.npy")
    dD = d
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(dA, dD, s=8, alpha=0.6, color="#2563eb")
    lim = max(abs(dA).max(), abs(dD).max()) * 1.1
    axes[0].plot([-lim, lim], [-lim, lim], "k--", lw=1)
    axes[0].set_xlabel("d_A component (fit n=10,000)")
    axes[0].set_ylabel("d_D component (fit n=500,000)")
    axes[0].set_title(f"cos(d_A, d_D) = {info['cos_dA_dD']:.4f}  (angle {info['angle_dA_dD_deg']:.2f}°)")
    axes[1].hist(dD, bins=50, alpha=0.7, color="#2563eb", label="d_D (500k)")
    axes[1].hist(dA, bins=50, alpha=0.7, color="#dc2626", label="d_A (10k)")
    axes[1].legend(fontsize=9)
    axes[1].set_xlabel("component value")
    axes[1].set_title("Distribution of gap-direction components")
    fig.tight_layout()
    P3.savefig(fig, out / "p3_06_d_stability.png")
    print(f"[plots] saved to {out}")


# ---------------------------------------------------------------- stage 6: report
def fmt(v: float) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if abs(v) >= 1:
        return f"{v*100:.2f}%" if v <= 1.5 and v >= 0 else f"{v:.4f}"
    return f"{v*100:.2f}%"


def report(d_info: dict, rows: list[dict], best_lam: float, boot: list[dict]) -> None:
    import pandas as pd
    out = P3.p3_dir()
    embs = _all_embs()
    df = pd.DataFrame(rows)
    d256 = df[df["dim"] == 256]
    base = d256[d256["lambda"] == 0.0].set_index("bench")

    lines = []
    lines.append("# Part 3 — Partial Gap Scaling, Full Evaluation (all eval/eval.py benchmarks)\n")
    n_img_total = sum(len(np.load(P3.EMB_CACHE / f"{b}_img.npy", mmap_mode='r')) for b in P3.ALL_BENCHES)
    n_txt_total = sum(len(np.load(P3.EMB_CACHE / f"{b}_txt.npy", mmap_mode='r')) for b in P3.ALL_BENCHES)
    lines.append(f"**Protocol.** Gap direction `d = normalize(μ_img − μ_txt)` fitted on the **D pool "
                 f"({d_info['n_fit']:,} block_07 pairs, seed 300, disjoint from A/B/C)** — 50× larger than the "
                 f"10k A pool of Part 2 E3. Direction stability: cos(d_A, d_D) = **{d_info['cos_dA_dD']:.4f}** "
                 f"(angle {d_info['angle_dA_dD_deg']:.2f}°). Transform `z → normalize(z − λ·(z·d)·d)` applied "
                 "symmetrically to both modalities with a shared λ, λ ∈ [0, 1.5] step 0.05; **λ = 0 is the "
                 "no-intervention baseline**. Benchmarks: 7 image-class + 3 image-caption suites from "
                 f"`eval/eval.py` (10 total, {n_img_total:,} images / {n_txt_total:,} texts), full 256-d plus "
                 "MRL-128/64 (truncate-then-renormalize, as in eval.py). Transform arithmetic in float64.\n")

    lines.append("## 1. Fit-set geometry (D pool, 500k)\n")
    lines.append("| quantity | value |\n|---|---|")
    lines.append(f"| centroid distance ‖μ_img − μ_txt‖ | **{d_info['gap_norm']:.4f}** |")
    lines.append(f"| angular separation | {d_info['angle_deg']:.2f}° |")
    lines.append(f"| paired similarity (mean) | {d_info['paired_sim_fit']:.4f} |")
    lines.append(f"| cos(d_A, d_D) — direction stability | {d_info['cos_dA_dD']:.4f} |")
    lines.append(f"| top-|d| components | {d_info['d_top10_abs_components']} |\n")

    lines.append("## 2. Baseline (λ = 0, no gap removal) — all metrics\n")
    hdr = ["benchmark", "type", "n_img", "Acc@1@256", "Acc@1@128", "Acc@1@64", "I2T R@1@256", "T2I R@1@256"]
    lines.append("| " + " | ".join(hdr) + " |\n|---|" + "---|" * (len(hdr) - 1))
    for b in P3.ALL_BENCHES:
        e = embs[b]
        r256 = d256[(d256["bench"] == b) & (d256["lambda"] == 0)].iloc[0]
        r128 = df[(df["bench"] == b) & (df["lambda"] == 0) & (df["dim"] == 128)].iloc[0]
        r64 = df[(df["bench"] == b) & (df["lambda"] == 0) & (df["dim"] == 64)].iloc[0]
        if b in P3.BENCH_CLASS:
            lines.append(f"| {b} | class | {len(e['img'])} | {r256['Acc@1']*100:.2f}% | {r128['Acc@1']*100:.2f}% | {r64['Acc@1']*100:.2f}% | – | – |")
        else:
            lines.append(f"| {b} | caption | {len(e['img'])} | – | – | – | {r256['I2T_R@1']*100:.2f}% | {r256['T2I_R@1']*100:.2f}% |")
    lines.append("")

    # headline wide table
    lines.append(f"## 3. Headline sweep (256-d, primary metric per benchmark, Δpp vs baseline)\n")
    hdr = ["λ"] + [f"{b}{'(Acc)' if b in P3.BENCH_CLASS else ''}" for b in P3.ALL_BENCHES]
    lines.append("| " + " | ".join(hdr) + " |\n|---|" + "---|" * len(hdr))
    for lam in LAMBDA_GRID:
        row = [f"{lam:.2f}"]
        for b in P3.ALL_BENCHES:
            m = "Acc@1" if b in P3.BENCH_CLASS else "I2T_R@1"
            v = d256[(d256["bench"] == b) & (d256["lambda"] == lam)].iloc[0][m]
            dv = (v - base.loc[b][m]) * 100
            star = " ★" if abs(lam - best_lam) < 1e-9 else ""
            row.append(f"{v*100:.2f}% ({dv:+.2f}pp){star}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append(f"\n★ best shared λ = **{best_lam:.2f}** (macro-avg primary-metric gain over baseline).\n")

    # per-bench full tables
    lines.append("## 4. Per-benchmark detail (all λ)\n")
    for b in P3.ALL_BENCHES:
        e = embs[b]
        metrics = CLASS_METRICS if b in P3.BENCH_CLASS else CAP_METRICS
        lines.append(f"### {b} — 256-d\n")
        hdr = ["λ"] + metrics + ["Δ" + metrics[0]]
        lines.append("| " + " | ".join(hdr) + " |\n|---|" + "---|" * len(hdr))
        b0 = d256[(d256["bench"] == b) & (d256["lambda"] == 0)].iloc[0]
        for lam in LAMBDA_GRID:
            r = d256[(d256["bench"] == b) & (d256["lambda"] == lam)].iloc[0]
            cells = [f"{lam:.2f}"]
            for m in metrics:
                cells.append(f"{r[m]*100:.2f}%" if m not in ("I2T_median_rank", "T2I_median_rank") else f"{r[m]:.0f}")
            d0 = (r[metrics[0]] - b0[metrics[0]]) * 100
            cells.append(f"{d0:+.2f}pp" if "median" not in metrics[0] else f"{d0:+.0f}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append(f"\n**{b} — MRL** (primary metric, Δpp vs baseline at same dim)\n")
        lines.append("| λ | " + " | ".join([f"{metrics[0]}@{dm}" for dm in (128, 64)]) +
                     " | Δpp@128 | Δpp@64 |\n|---|" + "---|" * 4)
        for lam in LAMBDA_GRID:
            r128 = df[(df["bench"] == b) & (df["lambda"] == lam) & (df["dim"] == 128)].iloc[0]
            r64 = df[(df["bench"] == b) & (df["lambda"] == lam) & (df["dim"] == 64)].iloc[0]
            b128 = df[(df["bench"] == b) & (df["lambda"] == 0) & (df["dim"] == 128)].iloc[0]
            b64 = df[(df["bench"] == b) & (df["lambda"] == 0) & (df["dim"] == 64)].iloc[0]
            lines.append(f"| {lam:.2f} | {r128[metrics[0]]*100:.2f}% | {r64[metrics[0]]*100:.2f}% | "
                         f"{(r128[metrics[0]]-b128[metrics[0]])*100:+.2f}pp | {(r64[metrics[0]]-b64[metrics[0]])*100:+.2f}pp |")
        lines.append("")

    lines.append(f"## 5. Bootstrap 95% CI of λ = {best_lam:.2f} vs baseline (paired over queries, {BOOT} resamples)\n")
    lines.append("| benchmark | metric | baseline | λ* | Δpp | 95% CI (pp) |")
    lines.append("|---|---|---|---|---|---|")
    for r in boot:
        for m in ("Acc@1(I2T)", "T2I_R@1", "I2T_R@1"):
            v = r.get(f"{m}_delta_pp")
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            lines.append(f"| {r['bench']} | {m} | {r[f'{m}_base']*100:.2f}% | {r[f'{m}_cond']*100:.2f}% | "
                         f"{r[f'{m}_delta_pp']:+.2f}pp | [{r[f'{m}_ci_lo_pp']:+.2f}, {r[f'{m}_ci_hi_pp']:+.2f}] |")
    lines.append("")

    lines.append("## 6. Figures\n")
    for f in sorted((P3.p3_dir('plots')).glob("*.png")):
        lines.append(f"1. `plots/{f.name}`")
    lines.append("\nRaw data: `lambda_sweep.csv` (long), `lambda_sweep_wide.csv`, `bootstrap_results.csv`, "
                 "`fit/fit_info.json`, `fit/d.npy`.\n")
    (out / "report.md").write_text("\n".join(lines))
    print(f"[report] {out/'report.md'}")


def _all_embs() -> dict:
    return {b: _load_bench_emb(b) for b in P3.ALL_BENCHES}


# ---------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    d, d_info = fit_direction()
    benches = bench_embeddings()
    rows = sweep(d, benches)
    P3.save_rows(rows, P3.p3_dir() / "lambda_sweep.csv")

    import pandas as pd
    df = pd.DataFrame(rows)
    # wide CSV: lambda x (bench, metric) at 256-d
    d256 = df[df["dim"] == 256]
    wide = d256.pivot(index="lambda", columns="bench")
    wide.columns = [f"{b}.{m}" for m, b in wide.columns[::-1]]
    wide = wide.reset_index().sort_values("lambda")
    wide.to_csv(P3.p3_dir() / "lambda_sweep_wide.csv", index=False)

    best_lam = pick_best_lambda(rows)
    print(f"[sweep] best shared lambda = {best_lam}")
    boot = bootstrap(best_lam, d, benches)
    P3.save_rows(boot, P3.p3_dir() / "bootstrap_results.csv")
    plots(d, d_info, rows, best_lam)
    report(d_info, rows, best_lam, boot)
    P3.save_json({"best_lambda": best_lam, "fit": d_info}, P3.p3_dir() / "selected.json")
    P3.record(P3.p3_dir(), best_lambda=best_lam, n_benches=len(P3.ALL_BENCHES),
              seconds=round(time.time() - t0, 1))
    print(f"[done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
