"""Shared infrastructure for the modality-gap study.

Everything here is deliberately backbone-agnostic: the study works on (a) the frozen
backbone features cached in ``/data/susanket/vlm/sft_feat`` (DINOv2-vits14 CLS states and
Qwen3-Embedding-0.6B EOS states, float16) and (b) the two trainable MLP projection heads
stored in the checkpoint ``/data/susanket/vlm/checkpoints/256dim_3454epoch_15mil.ckpt``.

The model under study (per checkpoint hyper-parameters) is::

    image: DINOv2 ViT-S/14 (frozen, 384-d) -> ResidualMLPProjection(384 -> 256)
    text : Qwen3-Embedding-0.6B (frozen, 1024-d) -> ResidualMLPProjection(1024 -> 256)
    logits = exp(logit_scale) * <img, txt> + logit_bias      (SigLIP style)

Both towers are frozen in the checkpoint, so applying the heads to the cached backbone
features is exactly equivalent to running the full model.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

# All repo code sets CUDA_VISIBLE_DEVICES via setdefault; pin all 4 GPUs first.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")
os.environ.setdefault("HF_HOME", "/data/susanket/.cache/huggingface")
os.environ.setdefault("TORCH_HOME", "/data/susanket/.cache/torch")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent          # modality-gap/
REPO = ROOT.parent                                      # esri-vlm/
SRC = REPO / "src"
for _p in (str(REPO), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------- constants
CKPT_PATH = "/data/susanket/vlm/checkpoints/256dim_3454epoch_15mil.ckpt"
SFT_FEAT = "/data/susanket/vlm/sft_feat"
BLOCK07 = "/data/susanket/vlm/sft/block_07.parquet"
BENCH_ROOT = "/data/susanket/vlm/eval/image-class"
BENCHES = ["WHU-RS19", "RSICB128"]
DINOV2_REPO = "facebookresearch/dinov2"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
RESULTS = Path("/data/susanket/vlm/mod-gap/results")
COMMON = RESULTS / "common"

SEED = 0
EMBED_DIM = 256

# Subsets of block_07 (all disjoint, fixed seeds).  Sizes follow the plan's
# 10k-20k guidance for controlled comparisons.
N_TRAIN_HALF = 10_000   # A: used only to estimate centroids for the leakage-safe E3 transforms
N_EVAL = 10_000         # B: the fixed evaluation set (E1 geometry, E3/E4/E5 analysis)
N_E2VAL = 4_000         # C: fixed E2 validation subset
N_E2TRAIN = 500_000     # E2 training pool (drawn from block_07, excluding A/B/C)
E2_STEPS = 20_000
E2_BATCH = 512          # per GPU, in-batch negatives (no cross-rank gather)
E2_LR = 5e-4            # matches the production pretraining optimizer (hp.learning_rate)
E2_WD = 0.1             # hp.weight_decay
E2_WARMUP = 2000        # hp.warmup_steps
E2_MIN_LR_RATIO = 0.02  # src/main.py cosine floor
TAUS = [0.01, 0.03, 0.05, 0.07, 0.10, 0.20]
PROGRESS_POINTS = [0, 1, 5, 10, 25, 50, 75, 100]  # % of E2_STEPS
RANDOM_SEEDS = 10       # Condition D random directions (plan: "preferably 10")


def exp_dir(n: int) -> Path:
    d = RESULTS / f"experiment_0{n}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- checkpoint heads
def _sha256(path: str, limit: int = 64 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(limit))
    return h.hexdigest()[:16]


def load_head_state(ckpt_path: str = CKPT_PATH) -> Dict:
    """Load the two MLP projection heads + logit scale/bias + recorded hyper-parameters."""
    from model import build_projection  # src/model.py (no backbone is constructed)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = dict(ckpt.get("hyper_parameters", {}))
    state = {k[len("model."):] if k.startswith("model.") else k: v
             for k, v in ckpt["state_dict"].items()}

    proj_type = hp.get("projection_type", "linear_probe")
    head_kw = dict(
        projection_type=proj_type,
        dropout=float(hp.get("projection_dropout", 0.0)),
        num_layers=int(hp.get("projection_num_layers", 1)),
        num_heads=int(hp.get("projection_num_heads", 8)),
        ff_dim=int(hp.get("projection_ff_dim", 1024)),
    )
    embed_dim = int(hp.get("embed_dim", 512))
    img_proj = build_projection(384, embed_dim, **head_kw)
    txt_proj = build_projection(1024, embed_dim, **head_kw)
    img_proj.load_state_dict({k[len("visual.proj."):]: v
                              for k, v in state.items() if k.startswith("visual.proj.")})
    txt_proj.load_state_dict({k[len("transformer.proj."):]: v
                              for k, v in state.items() if k.startswith("transformer.proj.")})
    logit_scale = float(state["logit_scale"].item())
    logit_bias = float(state["logit_bias"].item()) if state.get("logit_bias") is not None else None

    return {
        "image_proj": img_proj,
        "text_proj": txt_proj,
        "logit_scale": logit_scale,
        "logit_bias": logit_bias,
        "tau_effective": float(np.exp(-logit_scale)) if logit_bias is None else None,
        "hp": hp,
        "ckpt_path": ckpt_path,
        "ckpt_sha256_16": _sha256(ckpt_path),
        "epoch": ckpt.get("epoch"),
        "global_step": ckpt.get("global_step"),
    }


@torch.no_grad()
def apply_heads(img_feat: torch.Tensor, txt_feat: torch.Tensor,
                image_proj: torch.nn.Module, text_proj: torch.nn.Module
                ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project backbone features into the shared space and L2-normalise (float32 out)."""
    img = F.normalize(image_proj(img_feat.float()), dim=-1)
    txt = F.normalize(text_proj(txt_feat.float()), dim=-1)
    return img, txt


@torch.no_grad()
def project_one(x: torch.Tensor, proj: torch.nn.Module) -> torch.Tensor:
    """Project + L2-normalize a single feature set."""
    return F.normalize(proj(x.float()), dim=-1)


# ---------------------------------------------------------------- precomputed features
def feat_arrays() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = np.load(f"{SFT_FEAT}/image.npy", mmap_mode="r")
    txt = np.load(f"{SFT_FEAT}/text.npy", mmap_mode="r")
    valid = np.load(f"{SFT_FEAT}/valid.npy", mmap_mode="r")
    return img, txt, valid


# ---------------------------------------------------------------- metrics
def gap_metrics(img: np.ndarray, txt: np.ndarray,
                max_pairs: int = 2_000_000, seed: int = SEED) -> Dict[str, float]:
    """A-F geometry metrics from plan E1 (intra-modal means use sampled off-diagonal pairs)."""
    mu_img = img.mean(axis=0)
    mu_txt = txt.mean(axis=0)
    gap = float(np.linalg.norm(mu_img - mu_txt))
    cos_cent = float(np.dot(mu_img, mu_txt) / (np.linalg.norm(mu_img) * np.linalg.norm(mu_txt)))
    angle = float(np.degrees(np.arccos(np.clip(cos_cent, -1.0, 1.0))))
    paired = float(np.diag(img @ txt.T).mean()) if img.shape[0] == txt.shape[0] else None

    def offdiag_stats(z: np.ndarray, n: int) -> Tuple[float, float]:
        m = z.shape[0]
        if m < 2:
            return float("nan"), float("nan")
        i = np.repeat(np.arange(m), m)
        j = np.tile(np.arange(m), m)
        mask = i != j
        i, j = i[mask], j[mask]
        rng = np.random.default_rng(seed)
        k = min(n, len(i))
        sel = rng.choice(len(i), size=k, replace=False)
        v = (z[i[sel]] * z[j[sel]]).sum(-1)
        return float(v.mean()), float(v.var())

    ii_mean, ii_var = offdiag_stats(img, max_pairs)
    tt_mean, tt_var = offdiag_stats(txt, max_pairs)
    return {
        "n": int(img.shape[0]),
        "dim": int(img.shape[1]),
        "centroid_distance": gap,
        "centroid_cosine": cos_cent,
        "angular_separation_deg": angle,
        "paired_sim": paired,
        "ii_sim_mean": ii_mean, "ii_sim_var": ii_var,
        "tt_sim_mean": tt_mean, "tt_sim_var": tt_var,
        "mu_img_norm": float(np.linalg.norm(mu_img)),
        "mu_txt_norm": float(np.linalg.norm(mu_txt)),
    }


def positive_negative_sim(img: np.ndarray, txt: np.ndarray, n_neg_per_pos: int = 20,
                          seed: int = SEED) -> Dict[str, float]:
    n = min(img.shape[0], txt.shape[0])
    rng = np.random.default_rng(seed)
    pos = np.einsum("ij,ij->i", img[:n], txt[:n])
    neg = np.empty((n, n_neg_per_pos))
    for k in range(n_neg_per_pos):
        j = rng.integers(0, n, size=n)
        neg[:, k] = np.einsum("ij,ij->i", img[:n], txt[j])
    return {
        "pos_mean": float(pos.mean()), "pos_std": float(pos.std()),
        "neg_mean": float(neg.mean()), "neg_std": float(neg.std()),
        "separation": float(pos.mean() - neg.mean()),
    }


def cross_sim_correlation(img: np.ndarray, txt: np.ndarray) -> Dict[str, float]:
    """F: Pearson + Spearman between upper-triangular entries of S_img and S_txt."""
    S_i = img @ img.T
    S_t = txt @ txt.T
    iu = np.triu_indices(S_i.shape[0], k=1)
    a = S_i[iu]
    b = S_t[iu]
    pearson = float(np.corrcoef(a, b)[0, 1])
    from scipy.stats import rankdata
    ra, rb = rankdata(a), rankdata(b)
    spearman = float(np.corrcoef(ra, rb)[0, 1])
    return {"pearson": pearson, "spearman": spearman, "n_pairs": int(len(a))}


def retrieval_metrics(sim: np.ndarray) -> Dict[str, float]:
    """sim: (n_text, n_img) with 1-to-1 alignment (row i <-> col i).

    T2I: for text i, rank of its positive image i among all images.
    I2T: for image j, rank of its positive text j among all texts.
    (Matches the reference eval.py: positive is the diagonal entry sim[i, i].)
    """
    out = {}
    diag = np.diag(sim)
    ranks_i2t = (sim > diag[None, :]).sum(axis=0) + 1
    ranks_t2i = (sim > diag[:, None]).sum(axis=1) + 1
    for name, r in (("T2I", ranks_t2i), ("I2T", ranks_i2t)):
        for k in (1, 5, 10):
            out[f"{name}_R@{k}"] = float((r <= k).mean())
        out[f"{name}_median_rank"] = float(np.median(r))
    return out


def classify_metrics(txt_cls: np.ndarray, img: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Zero-shot style classification: txt_cls (C, D) class embeddings, img (N, D)."""
    sim = txt_cls @ img.T  # (C, N)
    C, N = sim.shape
    out = {}
    for k in (1, 5, 10):
        kk = min(k, N)
        hit = np.any(labels[np.argsort(-sim, axis=1)[:, :kk]] == np.arange(C)[:, None], axis=1)
        out[f"Acc@{k}"] = float(hit.mean())
    acc1 = float((np.argmax(sim, axis=1) == labels).mean())
    out["Acc@1_argmax"] = acc1
    return out


def bootstrap_ci(fn, n_boot: int = 500, seed: int = SEED, **kw) -> Dict[str, float]:
    """Paired bootstrap over query indices for the mean of fn(indices)."""
    rng = np.random.default_rng(seed)
    n = kw.pop("n_queries")
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = fn(idx, **kw)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"mean": float(vals.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


# ---------------------------------------------------------------- plotting
def style_ax(ax, title: Optional[str] = None):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 150, "axes.grid": True,
        "grid.alpha": 0.3, "figure.constrained_layout.use": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10,
    })
    if title:
        ax.set_title(title)
    return ax


def savefig(fig, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def record_run_info(path: Path, **extra) -> None:
    """Record software versions + model/data identifiers for reproducibility."""
    import platform, subprocess
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "ngpu": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "ckpt": CKPT_PATH,
        "ckpt_sha256_16": _sha256(CKPT_PATH),
        "data": BLOCK07,
        "data_sha256_16": _sha256(BLOCK07),
        "sft_feat": SFT_FEAT,
        "sft_feat_sha256_16": _sha256(f"{SFT_FEAT}/meta.json"),
        "seed": SEED,
        "git": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                              capture_output=True, text=True).stdout.strip()[:12],
    }
    info.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(info, f, indent=2, default=str)
