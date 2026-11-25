"""E1: Characterizing the Modality Gap.

Builds the fixed analysis subsets of block_07 (disjoint, seeded), extracts the
pretrained model's embeddings (MLP heads from the checkpoint applied to the cached
backbone features), computes plan metrics A-F and produces the four required plots.

Outputs (under /data/susanket/vlm/mod-gap/results/):
    common/subsets.npz, common/captions_eval.jsonl, common/embeddings/*.npy
    experiment_01/metrics.json, experiment_01/plots/*.png, experiment_01/report.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402


# ---------------------------------------------------------------- subsets
def build_subsets(block_start: int = 6_000_000, block_n: int = 1_000_000) -> np.ndarray:
    """Disjoint seeded subsets of block_07 rows (offsets inside sft_feat).

    A: train half (centroid fitting, leakage-safe E3)   seed 100
    B: evaluation set (E1 geometry, E3/E4/E5 analysis)  seed 0
    C: E2 fixed validation subset                       seed 200
    D: E2 training pool (500k)                          seed 300
    """
    lo, hi = block_start, block_start + block_n
    used = set()

    def sample(seed: int, n: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        out = rng.integers(lo, hi, size=n * 8)
        out = np.array([x for x in out if x not in used])[:n]
        used.update(out.tolist())
        return out

    b = np.sort(sample(C.SEED, C.N_EVAL))
    a = sample(100, C.N_TRAIN_HALF)
    c = sample(200, C.N_E2VAL)
    d = sample(300, C.N_E2TRAIN)
    np.savez_compressed(C.COMMON / "subsets.npz", A=a, B=b, C=c, D=d,
                        block_start=np.array(lo), block_n=np.array(hi - lo))
    for name, arr in (("A", a), ("B", b), ("C", c), ("D", d)):
        assert arr.shape[0] == {"A": C.N_TRAIN_HALF, "B": C.N_EVAL,
                               "C": C.N_E2VAL, "D": C.N_E2TRAIN}[name]
    assert len(set(a.tolist()) | set(b.tolist()) | set(c.tolist()) | set(d.tolist())) == len(used)


def extract_embeddings(subsets: dict) -> None:
    """Project cached backbone features through the checkpoint heads for A/B/C."""
    import torch
    from model import build_projection  # noqa: F401 (sys.path already set by common)

    heads = C.load_head_state()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    heads["image_proj"] = heads["image_proj"].to(dev)
    heads["text_proj"] = heads["text_proj"].to(dev)

    img_f = np.load(f"{C.SFT_FEAT}/image.npy", mmap_mode="r")
    txt_f = np.load(f"{C.SFT_FEAT}/text.npy", mmap_mode="r")
    embd = C.COMMON / "embeddings"
    embd.mkdir(parents=True, exist_ok=True)
    for name in ("A", "B", "C"):
        idx = subsets[name]
        img = torch.from_numpy(np.asarray(img_f[idx], dtype=np.float32)).to(dev)
        txt = torch.from_numpy(np.asarray(txt_f[idx], dtype=np.float32)).to(dev)
        with torch.no_grad():
            z_img, z_txt = C.apply_heads(img, txt, heads["image_proj"], heads["text_proj"])
        np.save(embd / f"img_{name}.npy", z_img.cpu().numpy())
        np.save(embd / f"txt_{name}.npy", z_txt.cpu().numpy())
        del img, txt, z_img, z_txt

    # captions for B (E5 annotation); take() preserves the order of subsets["B"]
    import pyarrow.parquet as pq
    local = subsets["B"] - 6_000_000  # row numbers inside block_07
    table = pq.read_table(C.BLOCK07, columns=["caption"])
    caps = table["caption"].take(local.tolist()).to_pylist()
    assert len(caps) == len(local)
    with open(C.COMMON / "captions_eval.jsonl", "w") as f:
        for i, cap in enumerate(caps):
            f.write(json.dumps({"sft_feat_idx": int(subsets["B"][i]), "caption": cap}) + "\n")


# ---------------------------------------------------------------- metrics / plots
def compute(subsets: dict) -> dict:
    embd = C.COMMON / "embeddings"
    img = np.load(embd / "img_B.npy")
    txt = np.load(embd / "txt_B.npy")

    m = C.gap_metrics(img, txt)
    m.update(C.positive_negative_sim(img, txt))
    m.update(C.cross_sim_correlation(img, txt))

    # extra: paired-sim distribution stats
    paired = np.diag(img @ txt.T)
    m["paired_sim_mean"], m["paired_sim_std"] = float(paired.mean()), float(paired.std())
    m["paired_sim_p5"], m["paired_sim_p95"] = float(np.percentile(paired, 5)), float(np.percentile(paired, 95))
    return m


def plots(subsets: dict, metrics: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    embd = C.COMMON / "embeddings"
    img = np.load(embd / "img_B.npy")
    txt = np.load(embd / "txt_B.npy")
    out = C.exp_dir(1) / "plots"

    # 1. PCA visualization
    X = np.vstack([img, txt])
    pca = PCA(n_components=2, random_state=C.SEED)
    xy = pca.fit_transform(X)
    fig, ax = plt.subplots()
    ax.scatter(xy[:len(img), 0], xy[:len(img), 1], s=3, alpha=0.5, label=f"image (n={len(img)})", color="#2563eb")
    ax.scatter(xy[len(img):, 0], xy[len(img):, 1], s=3, alpha=0.5, label=f"text (n={len(txt)})", color="#dc2626")
    mu_i = xy[:len(img)].mean(0)
    mu_t = xy[len(img):].mean(0)
    ax.scatter(*mu_i, s=220, marker="X", c="#2563eb", edgecolor="k", linewidths=0.8, zorder=5, label="image centroid")
    ax.scatter(*mu_t, s=220, marker="X", c="#dc2626", edgecolor="k", linewidths=0.8, zorder=5, label="text centroid")
    ax.annotate("image centroid", mu_i, textcoords="offset points", xytext=(10, -14), fontsize=9)
    ax.annotate("text centroid", mu_t, textcoords="offset points", xytext=(10, 10), fontsize=9)
    ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}% var)")
    ax.legend(loc="best", fontsize=9)
    C.style_ax(ax, "E1.1  PCA of image & text embeddings (pretrained model)")
    C.savefig(fig, out / "e1_01_pca.png")

    # 2. positive vs negative
    rng = np.random.default_rng(C.SEED)
    n = img.shape[0]
    pos = np.einsum("ij,ij->i", img, txt)
    neg = np.stack([np.einsum("ij,ij->i", img, txt[rng.integers(0, n, n)]) for _ in range(20)], 1).ravel()
    fig, ax = plt.subplots()
    ax.hist(pos, bins=80, alpha=0.75, density=True, label=f"positive  μ={pos.mean():.3f} σ={pos.std():.3f}", color="#059669")
    ax.hist(neg, bins=80, alpha=0.75, density=True, label=f"random negative  μ={neg.mean():.3f} σ={neg.std():.3f}", color="#94a3b8")
    ax.legend(fontsize=9)
    C.style_ax(ax, "E1.2  Paired vs random image-text similarity")
    C.savefig(fig, out / "e1_02_pos_vs_neg.png")

    # 3. intra-modal distributions
    ii = (img @ img.T)[~np.eye(n, dtype=bool)]
    tt = (txt @ txt.T)[~np.eye(n, dtype=bool)]
    fig, ax = plt.subplots()
    for v, lab, col in ((ii, "image-image", "#2563eb"), (tt, "text-text", "#dc2626"),
                        (pos, "image-text (paired)", "#059669")):
        ax.hist(v, bins=90, alpha=0.65, density=True, label=f"{lab}  μ={v.mean():.3f} σ={v.std():.3f}", color=col)
    ax.legend(fontsize=9)
    C.style_ax(ax, "E1.3  Intra- vs cross-modal similarity distributions")
    C.savefig(fig, out / "e1_03_intra_modal.png")

    # 4. ii vs tt scatter (sampled pairs) + regression line
    rng = np.random.default_rng(C.SEED)
    k = min(300_000, len(ii))
    sel = rng.choice(len(ii), k, replace=False)
    a_, b_ = ii[sel], tt[sel]
    slope, intercept = np.polyfit(a_, b_, 1)
    fig, ax = plt.subplots()
    ax.scatter(a_, b_, s=2, alpha=0.25, color="#475569")
    xs = np.linspace(a_.min(), a_.max(), 50)
    ax.plot(xs, slope * xs + intercept, color="#dc2626", lw=2,
            label=f"fit: y = {slope:.2f}x + {intercept:.2f}")
    m_ = metrics
    ax.text(0.03, 0.95, f"Pearson={m_['pearson']:.3f}  Spearman={m_['spearman']:.3f}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round", fc="white", ec="#cbd5e1"))
    ax.set_xlabel("image-image cosine similarity")
    ax.set_ylabel("text-text cosine similarity")
    ax.legend(fontsize=9)
    C.style_ax(ax, "E1.4  Image-image vs text-text similarity (sampled pairs)")
    C.savefig(fig, out / "e1_04_ii_vs_tt.png")


def report(metrics: dict, heads_info: dict) -> None:
    out = C.exp_dir(1)
    m = metrics
    txt = f"""# Experiment 1 — Characterizing the Modality Gap

**Model.** {heads_info['ckpt_path']} (sha256[:16]={heads_info['ckpt_sha256_16']}, epoch={heads_info.get('epoch')},
global_step={heads_info.get('global_step')})
Architecture: frozen DINOv2 ViT-S/14 (384-d CLS) + frozen Qwen3-Embedding-0.6B (1024-d EOS),
each through a residual-MLP projection head into a shared **{int(heads_info['hp']['embed_dim'])}-d** space
(image head 384→256, text head 1024→256). Normalization: L2 of the projected features.
Logits are SigLIP-style: exp(logit_scale)·⟨img,txt⟩ + logit_bias with logit_scale={m['logit_scale']:.4f}
(×{float(np.exp(m['logit_scale'])):.1f}), logit_bias={m['logit_bias']:.4f}, both learned in pretraining.

**Data.** block_07.parquet (satellite imagery, one long caption per image, mean length ≈ 338 chars).
Fixed evaluation set B: n={m['n']} pairs (seed {C.SEED}); backbone features from the production
precompute cache (DINOv2 CLS / Qwen EOS, float16), projected with the checkpoint heads in float32.

## Results

| Metric | Value |
|---|---|
| Centroid distance ‖μ_img − μ_txt‖ | **{m['centroid_distance']:.4f}** |
| Centroid cosine | {m['centroid_cosine']:.4f} |
| Angular separation (deg) | {m['angular_separation_deg']:.2f} |
| ‖μ_img‖ / ‖μ_txt‖ | {m['mu_img_norm']:.4f} / {m['mu_txt_norm']:.4f} |
| Paired image-text similarity | {m['paired_sim']:.4f} ± {m['paired_sim_std']:.4f} (p5–p95: {m['paired_sim_p5']:.3f}…{m['paired_sim_p95']:.3f}) |
| Positive (paired) similarity | {m['pos_mean']:.4f} ± {m['pos_std']:.4f} |
| Random negative similarity | {m['neg_mean']:.4f} ± {m['neg_std']:.4f} |
| Positive–negative separation | **{m['separation']:.4f}** |
| Image-image mean (off-diag) | {m['ii_sim_mean']:.4f} ± {np.sqrt(m['ii_sim_var']):.4f} |
| Text-text mean (off-diag) | {m['tt_sim_mean']:.4f} ± {np.sqrt(m['tt_sim_var']):.4f} |
| S_img vs S_txt Pearson (upper tri) | **{m['pearson']:.4f}** (n={m['n_pairs']:,} pairs) |
| S_img vs S_txt Spearman (upper tri) | **{m['spearman']:.4f}** |

## Interpretation

* **The modality gap is real and large**: the two centroids are separated by
  {m['centroid_distance']:.3f} in a {m['dim']}-d unit ball, i.e. an angular separation of
  {m['angular_separation_deg']:.1f}°. Paused against the typical intra-modal off-diagonal
  similarity (~{max(m['ii_sim_mean'], m['tt_sim_mean']):.2f}), the centroid offset is a first-order
  geometric feature of the space, not a rounding artifact.
* Both modalities occupy anisotropic, correlated subspaces: S_img and S_txt are strongly
  correlated (Pearson {m['pearson']:.3f}, Spearman {m['spearman']:.3f}), so the *relative* structure
  transfers across modalities even though the *absolute* positions differ — the classic
  "aligned but displaced" geometry of CLIP-style spaces.
* The text cloud is {"tighter" if m['tt_sim_mean'] > m['ii_sim_mean'] else "looser"} than the image
  cloud (off-diagonal means {m['tt_sim_mean']:.3f} vs {m['ii_sim_mean']:.3f}); the text centroid is
  therefore a more pronounced attractor, consistent with the modality gap being driven
  substantially by the text side.

## Figures
1. `plots/e1_01_pca.png` — PCA of both modalities with centroids.
2. `plots/e1_02_pos_vs_neg.png` — positive vs random-negative similarity.
3. `plots/e1_03_intra_modal.png` — intra- and cross-modal distributions.
4. `plots/e1_04_ii_vs_tt.png` — S_img vs S_txt scatter with fit and correlations.

Raw numbers: `metrics.json`.
"""
    (out / "report.md").write_text(txt)


def main() -> None:
    C.COMMON.mkdir(parents=True, exist_ok=True)
    build_subsets()
    subsets = dict(np.load(C.COMMON / "subsets.npz", allow_pickle=False))
    extract_embeddings(subsets)
    metrics = compute(subsets)
    heads = C.load_head_state()
    metrics.update({"logit_scale": heads["logit_scale"], "logit_bias": heads["logit_bias"],
                    "tau_eff": heads["tau_effective"], "embed_dim": int(heads["hp"]["embed_dim"])})
    C.exp_dir(1).mkdir(parents=True, exist_ok=True)
    with open(C.exp_dir(1) / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    plots(subsets, metrics)
    C.record_run_info(C.exp_dir(1) / "run_info.json", experiment=1)
    report(metrics, heads)
    print(json.dumps({k: v for k, v in metrics.items() if k in (
        "centroid_distance", "angular_separation_deg", "paired_sim", "separation",
        "pearson", "spearman", "ii_sim_mean", "tt_sim_mean")}, indent=2))


if __name__ == "__main__":
    main()
