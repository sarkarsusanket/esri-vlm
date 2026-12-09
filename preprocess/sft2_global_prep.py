#!/usr/bin/env python3
"""Precompute DINOv2-CLS + Qwen3-EOS embeddings for the sft2 global caption dataset.

Input: /data/susanket/vlm/sft2/test2.parquet
    columns: image (bytes), caption (str)   [dataset_type = class|caption]
    ~81,674 (image 128-600px RGB/RGBA, short class label or full caption) pairs.

For the GLOBAL image<->caption CLIP objective (image CLS token <-> caption, in-batch
negatives) we only need, per sample:
    cls_emb   (384,)   DINOv2 ViT-S/14 CLS token (image resized to 224x224, ImageNet norm)
    txt_emb   (1024,)  Qwen3-Embedding-0.6B EOS hidden state (last token)

Outputs (one big array per split, .npy) to <out>/:
    train_cls_emb.npy  (N, 384)  float16
    train_txt_emb.npy  (N, 1024) float16
    train_captions.json [str, ...]
    (and the same for val)

A random 90/10 train/val split is made by row. Uses only the local model caches
(DINOv2 hub + Qwen3-Embedding-0.6B); no network. Run on one free GPU
(CUDA_VISIBLE_DEVICES picks the physical GPU).
"""
from __future__ import annotations
import argparse, json, os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import io
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_dino(device, dtype):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    return model.eval().to(device, dtype)


def load_qwen(device):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
    model = AutoModel.from_pretrained(
        "Qwen/Qwen3-Embedding-0.6B", torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to(device).eval()
    return model, tok


def _clean(cap: str) -> str:
    # strip stray leading/trailing whitespace, dots and numbering artefacts some rows carry
    cap = (cap or "").strip()
    cap = cap.strip(". ").strip()
    return cap if cap else "scene"


@torch.inference_mode()
def dino_cls(dino, pil_imgs, mean, std, device, dtype):
    """list of PIL images -> (len, 384) fp32 CLS tokens on CPU."""
    x = torch.stack([
        torch.from_numpy(np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)).copy())
        .permute(2, 0, 1).float() for im in pil_imgs
    ]).to(device).div_(255)
    x = ((x - mean) / std).to(dtype)
    out = dino.forward_features(x)
    return out["x_norm_clstoken"].float().cpu().numpy()


@torch.inference_mode()
def qwen_eos(qwen, tok, captions, device, bs=256, max_length=256) -> np.ndarray:
    """captions: list[str] -> (len, 1024) fp32 EOS hidden states."""
    dim = qwen.config.hidden_size
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    out = np.zeros((len(captions), dim), dtype=np.float32)
    for s in range(0, len(captions), bs):
        chunk = captions[s:s + bs]
        ids = tok(chunk, add_special_tokens=False, truncation=True,
                  max_length=max_length - 1)["input_ids"]
        ids = [x + [eos_id] for x in ids]
        L = max(len(x) for x in ids); B = len(ids)
        arr = np.full((B, L), pad_id, dtype=np.int64)
        mask = np.zeros((B, L), dtype=np.int64)
        lens = np.empty(B, dtype=np.int64)
        for r, x in enumerate(ids):
            l = len(x); arr[r, :l], mask[r, :l], lens[r] = x, 1, l
        xt = torch.from_numpy(arr).to(device); mt = torch.from_numpy(mask).to(device)
        h = qwen(input_ids=xt, attention_mask=mt).last_hidden_state
        last = torch.from_numpy(lens - 1).to(device)
        out[s:s + B] = h[torch.arange(B, device=device), last].float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="/data/susanket/vlm/sft2/test2.parquet")
    ap.add_argument("--out", default="/data/susanket/vlm/sft2-global")
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--dino_bs", type=int, default=256)
    ap.add_argument("--qwen_bs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only first N rows")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    device = torch.device("cuda:0")
    print(f"[sft2-global] loading DINOv2 + Qwen on {device}")
    dino = load_dino(device, torch.float16)
    qwen, tok = load_qwen(device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    # ---- read (image bytes, caption) ----
    md = pq.ParquetFile(a.parquet)
    tbl = md.read(columns=["image", "caption"])
    N = a.limit if (a.limit and a.limit < tbl.num_rows) else tbl.num_rows
    print(f"[sft2-global] {N} samples from {a.parquet}")

    images = tbl["image"].to_pylist()[:N]
    captions = [_clean(c) for c in tbl["caption"].to_pylist()[:N]]

    # ---- drop rows with empty / undecodable images (keeps image+caption aligned) ----
    keep = []
    for i in range(N):
        b = images[i]
        if not b:
            continue
        try:
            Image.open(io.BytesIO(b))  # header check (raises on unidentifiable/empty)
        except Exception:
            continue
        keep.append(i)
    if len(keep) < N:
        print(f"[sft2-global] dropped {N - len(keep)} rows with empty/undecodable images")
    images = [images[i] for i in keep]
    captions = [captions[i] for i in keep]
    N = len(keep)

    # ---- DINOv2 CLS (all rows, in chunks) ----
    cls = np.zeros((N, 384), dtype=np.float32)
    for s in range(0, N, a.dino_bs):
        hi = min(N, s + a.dino_bs)
        pil = [Image.open(io.BytesIO(images[i])) for i in range(s, hi)]
        cls[s:hi] = dino_cls(dino, pil, mean, std, device, torch.float16)
        if s % (a.dino_bs * 8) == 0 or hi >= N:
            print(f"[sft2-global]   dino {hi}/{N}")
    del images

    # ---- Qwen EOS (all rows) ----
    txt = qwen_eos(qwen, tok, captions, device, bs=a.qwen_bs)

    # ---- random train/val split by row ----
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(N)
    n_val = max(1, int(round(N * a.val_frac)))
    val_idx = set(perm[:n_val].tolist()); train_idx = [i for i in range(N) if i not in val_idx]
    val_idx = [i for i in range(N) if i in val_idx]
    print(f"[sft2-global] split: train={len(train_idx)} val={len(val_idx)}")

    for tag, idx in (("train", train_idx), ("val", val_idx)):
        cls_t = np.asarray(cls[idx], dtype=np.float16)
        txt_t = np.asarray(txt[idx], dtype=np.float16)
        cap_t = [captions[i] for i in idx]
        np.save(f"{a.out}/{tag}_cls_emb.npy", cls_t)
        np.save(f"{a.out}/{tag}_txt_emb.npy", txt_t)
        with open(f"{a.out}/{tag}_captions.json", "w") as f:
            json.dump(cap_t, f)
        print(f"[sft2-global] {tag} saved: cls {cls_t.shape} | txt {txt_t.shape} | captions {len(cap_t)}")

    print("[sft2-global] DONE")


if __name__ == "__main__":
    main()
