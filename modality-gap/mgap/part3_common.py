"""Part 3 shared infrastructure: full-benchmark gap-scaling evaluation.

Protocol (user request, 2026-11-24):
  - Fit the gap direction d = normalize(mu_img - mu_txt) on a LARGER fit subset:
    the D pool of block_07 (500k pairs, seed 300, disjoint from A/B/C), vs the
    10k A pool used in Part 2 E3.
  - Apply the shared gap scaling z -> normalize(z - lambda (z.d) d) to ALL
    downstream tasks in eval/eval.py:
      image-class: CLRS, NWPU_images, Optimal31, RSC11, RSICB128, RSSCN7, WHU-RS19
      image-cap:   RSICD, RSITMD, UCM
  - Sweep lambda in [0, 1.5] step 0.05 (lambda=0 is the no-intervention baseline),
    reporting full + MRL (128/64) metrics for every lambda against the baseline.

Conventions:
  - Backbone features: DINOv2 ViT-S/14 x_norm_clstoken (384-d) and
    Qwen3-Embedding-0.6B last-token hidden state (1024-d), exactly as in
    sft/precompute.py (224px direct resize, /255, ImageNet mean/std, fp16).
  - Embeddings = checkpoint heads applied to backbone features, L2-normalized.
  - Transform in 256-d, then MRL truncation (first k dims, re-normalize) for
    dim-128 / dim-64 evaluation, mirroring eval/eval.py's MRL protocol.
  - float64 for the transform arithmetic; float32 for storage/evaluation.
"""
from __future__ import annotations

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

P3 = C.RESULTS / "part3" / "gap_scaling_full_eval"

BENCH_ROOT = Path("/data/susanket/vlm/eval")
BENCH_CLASS = ["CLRS", "NWPU_images", "Optimal31", "RSC11", "RSICB128", "RSSCN7", "WHU-RS19"]
BENCH_CAP = ["RSICD", "RSITMD", "UCM"]
ALL_BENCHES = BENCH_CLASS + BENCH_CAP

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

BACKBONE_CACHE = C.COMMON / "bench_all_backbone"  # raw 384/1024-d features per bench
EMB_CACHE = C.COMMON / "bench_all_emb"             # 256-d normalized embeddings per bench


def p3_dir(name: str | None = None) -> Path:
    d = P3 if name is None else P3 / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- image decoding
# (identical conventions to sft/precompute.py)
def _cpu_decode(raw: bytes) -> Optional[np.ndarray]:
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(raw))
        img.draft("RGB", (SIZE * 2, SIZE * 2))
        img = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32)
    except Exception:
        return None


def _cpu_decode_file(path: str) -> Optional[np.ndarray]:
    from PIL import Image
    try:
        img = Image.open(path)
        img = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32)
    except Exception:
        return None


def decode_bytes_batch(raws: List[bytes], device, n_threads: int = 16) -> List[Optional[np.ndarray]]:
    """GPU JPEG fast path + CPU fallback (as in sft/precompute.py)."""
    import torch
    import torch.nn.functional as F
    from torchvision.io import ImageReadMode, decode_jpeg

    out: List[Optional[np.ndarray]] = [None] * len(raws)
    is_cuda = device.type == "cuda"
    jpg = [i for i, b in enumerate(raws) if is_cuda and isinstance(b, (bytes, bytearray)) and b[:2] == b"\xff\xd8"]
    if jpg:
        datas = [torch.frombuffer(raws[i], dtype=torch.uint8) for i in jpg]
        try:
            decoded = decode_jpeg(datas, device=device, mode=ImageReadMode.RGB)
            for i, im in zip(jpg, decoded):
                im = F.interpolate(im.unsqueeze(0).float(), size=(SIZE, SIZE),
                                   mode="bilinear", antialias=True, align_corners=False)[0]
                out[i] = im.transpose(1, 2, 0).cpu().numpy()
        except Exception:
            for i, d in zip(jpg, datas):
                try:
                    im = F.interpolate(d.unsqueeze(0).float(), size=(SIZE, SIZE),
                                       mode="bilinear", antialias=True, align_corners=False)[0]
                    out[i] = im.transpose(1, 2, 0).cpu().numpy()
                except Exception:
                    pass
    rest = [i for i in range(len(raws)) if out[i] is None]
    if rest:
        with ThreadPoolExecutor(n_threads) as pool:
            for i, t in zip(rest, pool.map(_cpu_decode, [raws[i] for i in rest])):
                out[i] = t
    return out


def decode_files_batch(paths: List[str], n_threads: int = 16) -> List[Optional[np.ndarray]]:
    with ThreadPoolExecutor(n_threads) as pool:
        return list(pool.map(_cpu_decode_file, paths))


def normalize_tensor(x: np.ndarray, device, dtype) -> object:
    """x: (N, H, W, 3) float32 in [0, 255] -> CHW normalized tensor on device."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2).copy()))
    t = t.to(device, non_blocking=True).div_(255.0)
    mean = torch.tensor(MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    t = ((t - mean) / std).to(dtype)
    return t


# ---------------------------------------------------------------- towers
def load_towers(device, dtype):
    import torch
    from transformers import AutoModel, AutoTokenizer

    try:
        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
    except TypeError:
        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    dino = dino.eval().to(device, dtype)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    text_model = AutoModel.from_pretrained(
        "Qwen/Qwen3-Embedding-0.6B", torch_dtype=dtype, attn_implementation="sdpa").to(device).eval()
    return dino, tokenizer, text_model


def embed_images_batch(raws, dino, device, dtype, n_threads: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """raws: list of decoded RGB float arrays (H,W,C in [0,255]) or None.
    Returns (feats (N,384) float32, valid (N,) bool)."""
    import torch
    N = len(raws)
    valid = np.array([r is not None for r in raws], dtype=bool)
    keep = [i for i in range(N) if valid[i]]
    feats = np.zeros((N, 384), dtype=np.float32)
    if not keep:
        return feats, valid
    x = np.stack([raws[i] for i in keep])
    xt = normalize_tensor(x, device, dtype)
    with torch.inference_mode():
        out = dino.forward_features(xt)
        cls = out["x_norm_clstoken"].float().cpu().numpy()
    feats[keep] = cls
    return feats, valid


def embed_texts_batch(texts: List[str], tokenizer, model, device,
                      context_length: int = 256) -> np.ndarray:
    import torch
    enc = tokenizer(texts, padding=True, truncation=True, max_length=context_length,
                    return_tensors="pt")
    enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()
           if k in ("input_ids", "attention_mask")}
    with torch.inference_mode():
        hidden = model(**enc).last_hidden_state
        e = hidden[:, -1]  # padding_side == "left"
    return e.float().cpu().numpy()


# ---------------------------------------------------------------- transforms
def normalize_rows(z: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(z, axis=1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    return (z / n).astype(np.float32)


def apply_gap(z: np.ndarray, d: np.ndarray, lam: float) -> np.ndarray:
    """z' = normalize(z - lam (z.d) d); float64 arithmetic."""
    z64 = np.asarray(z, dtype=np.float64)
    d64 = np.asarray(d, dtype=np.float64)
    g = z64 @ d64
    return normalize_rows(z64 - float(lam) * g[:, None] * d64[None, :])


def mrl(z: np.ndarray, k: int) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)[:, :k]
    return normalize_rows(z)


# ---------------------------------------------------------------- metrics (eval/eval.py semantics)
def class_metrics(sim: np.ndarray, labels: np.ndarray) -> dict:
    """sim: (n_classes, n_images); labels: (n_images,) class index.
    Acc@1/5 + T2I/I2T R@1/5/10 (multi-image-per-class, eval.py semantics)."""
    C_, N = sim.shape
    out = {}
    rt = np.argsort(-sim, axis=1)
    for k in (1, 5, 10):
        kk = min(k, N)
        out[f"T2I_R@{k}"] = float(np.any(labels[rt[:, :kk]] == np.arange(C_)[:, None], axis=1).mean())
    ri = np.argsort(-sim, axis=0)
    for k in (1, 5, 10):
        kk = min(k, C_)
        out[f"I2T_R@{k}"] = float(np.any(labels[None, :] == ri[:kk, :], axis=0).mean())
    out["Acc@1"] = float((np.argmax(sim, axis=0) == labels).mean())
    top5 = ri[:5, :]  # (min(5,C), N): top-5 classes for every image
    out["Acc@5"] = float(np.any(labels[None, :] == top5, axis=0).mean())
    return out


def caption_metrics(sim: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    """sim: (n_txt, n_img) 1:1. R@K both directions, median rank, MRR + per-query ranks."""
    n = sim.shape[0]
    diag = np.diag(sim)
    ranks_i2t = (sim > diag[None, :]).sum(axis=0) + 1
    ranks_t2i = (sim > diag[:, None]).sum(axis=1) + 1
    out = {}
    for k in (1, 5, 10):
        out[f"I2T_R@{k}"] = float((ranks_i2t <= k).mean())
        out[f"T2I_R@{k}"] = float((ranks_t2i <= k).mean())
    out["I2T_median_rank"] = float(np.median(ranks_i2t))
    out["T2I_median_rank"] = float(np.median(ranks_t2i))
    out["I2T_MRR"] = float((1.0 / ranks_i2t).mean())
    out["T2I_MRR"] = float((1.0 / ranks_t2i).mean())
    return out, ranks_i2t, ranks_t2i


def bench_row(name: str, img: np.ndarray, txt: np.ndarray, labels: np.ndarray, dim: int) -> dict:
    """Metrics for one benchmark at one dimension (transform already applied)."""
    if name in BENCH_CLASS:
        sim = txt @ img.T
        m = class_metrics(sim, labels)
    else:
        sim = txt @ img.T
        m, _, _ = caption_metrics(sim)
    row = {"bench": name, "dim": dim}
    for k, v in m.items():
        row[f"{k}"] = v
    return row


def bootstrap_diff(hit_cond: np.ndarray, hit_base: np.ndarray,
                   n_boot: int = 2000, seed: int = C.SEED) -> dict:
    """Paired bootstrap over queries: 95% CI of mean(hit_cond) - mean(hit_base)."""
    rng = np.random.default_rng(seed)
    n = len(hit_cond)
    idx = rng.integers(0, n, size=(n_boot, n))
    diff = hit_cond[idx].mean(axis=1) - hit_base[idx].mean(axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"delta": float(diff.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


def save_rows(rows: list[dict], path: Path) -> None:
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def record(out: Path, **extra) -> None:
    C.record_run_info(out / "run_info.json", experiment="part3_gap_scaling_full_eval", **extra)


# ---------------------------------------------------------------- plotting
def style_ax(ax, title: str) -> None:
    C.style_ax(ax, title)


def savefig(fig, path: Path) -> None:
    C.savefig(fig, path)
