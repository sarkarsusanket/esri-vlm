#!/usr/bin/env python3
"""Precompute everything needed to fine-tune the esri-vlm MLP heads on RISBench.

RISBench (guneetmutreja/RISBench) gives, per sample:
    image  : PIL RGB 512x512
    mask   : PIL L   512x512  (binary referring mask)
    phrase : str      (referring expression)

For the region-only CLIP objective (masked patches <-> phrase, in-batch negatives) we need,
per sample:
    image_emb   (257, 384)  DINOv2 ViT-S/14 [CLS + 256 patches], image resized to 224x224
                           (ImageNet norm) — exactly the stage-1 image embedding format
    region_cov  (16, 16)    fraction of each 16x16 patch inside the mask
                           (= avg_pool of the 512x512 mask by 32 -> 16x16)
    phrase_emb  (1024,)     Qwen3-Embedding-0.6B EOS hidden state (last token)

Outputs (one big array per split, in RAM-friendly .npy):
    <out>/train_image_emb.npy   (N, 257, 384) float16
    <out>/train_region_cov.npy  (N, 16, 16)   float32
    <out>/train_phrase_emb.npy  (N, 1024)     float16
    <out>/train_phrases.json    [str, ...]
    (and the same for val)

Uses only the local model caches (DINOv2 hub + Qwen3-Embedding-0.6B); no network.
Run on one free GPU (defaults to cuda:0; set CUDA_VISIBLE_DEVICES to pick the physical GPU).
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DS_NAME = "guneetmutreja/RISBench"
SPLITS = [("train", "train"), ("validation", "val")]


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


@torch.inference_mode()
def dino_embed(dino, images, mean, std, device, dtype):
    """images: list of PIL RGB -> (len, 257, 384) fp16 on CPU."""
    x = torch.stack([
        torch.from_numpy(np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)).copy())
        .permute(2, 0, 1).float()
        for im in images
    ]).to(device).div_(255)
    x = ((x - mean) / std).to(dtype)
    out = dino.forward_features(x)
    emb = torch.cat([out["x_norm_clstoken"].unsqueeze(1), out["x_norm_patchtokens"]], dim=1)
    return emb.float().cpu().numpy()


@torch.inference_mode()
def mask_to_cov(mask_pil) -> np.ndarray:
    """PIL L 512x512 -> (16,16) float32 patch coverage."""
    mf = torch.from_numpy(np.asarray(mask_pil.convert("L")).astype(np.float32) / 255.0)
    mf = mf.view(1, 1, 512, 512)
    return F.avg_pool2d(mf, 32).view(16, 16).numpy()


@torch.inference_mode()
def qwen_eos(qwen, tok, phrases, device, bs=256, max_length=256) -> np.ndarray:
    """phrases: list[str] -> (len, 1024) float32 EOS hidden states."""
    dim = qwen.config.hidden_size
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    out = np.zeros((len(phrases), dim), dtype=np.float32)
    for s in range(0, len(phrases), bs):
        chunk = phrases[s:s + bs]
        # tokenize without special tokens, then append an explicit EOS (the pooled token)
        ids = tok(chunk, add_special_tokens=False, truncation=True,
                  max_length=max_length - 1)["input_ids"]
        ids = [x + [eos_id] for x in ids]
        L = max(len(x) for x in ids)
        B = len(ids)
        arr = np.full((B, L), pad_id, dtype=np.int64)
        mask = np.zeros((B, L), dtype=np.int64)
        lens = np.empty(B, dtype=np.int64)
        for r, x in enumerate(ids):
            l = len(x)
            arr[r, :l], mask[r, :l], lens[r] = x, 1, l
        x = torch.from_numpy(arr).to(device)
        m = torch.from_numpy(mask).to(device)
        h = qwen(input_ids=x, attention_mask=m).last_hidden_state
        last = torch.from_numpy(lens - 1).to(device)
        e = h[torch.arange(B, device=device), last].float()
        out[s:s + B] = e.cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/susanket/vlm/risbench")
    ap.add_argument("--dino_bs", type=int, default=128)
    ap.add_argument("--qwen_bs", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="Only first N rows per split (smoke test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    device = torch.device("cuda:0")
    print(f"[risbench] loading DINOv2 + Qwen on {device}")
    dino = load_dino(device, torch.float16)
    qwen, tok = load_qwen(device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    import datasets
    for hf_split, tag in SPLITS:
        ds = datasets.load_dataset(DS_NAME, split=hf_split)
        N = a.limit if (a.limit and a.limit < len(ds)) else len(ds)
        print(f"[risbench] {tag}: {N} samples")

        img_path = f"{a.out}/{tag}_image_emb.npy"
        cov_path = f"{a.out}/{tag}_region_cov.npy"
        txt_path = f"{a.out}/{tag}_phrase_emb.npy"
        phr_path = f"{a.out}/{tag}_phrases.json"

        # --- image emb + region cov -------------------------------------------------
        img_out = np.zeros((N, 257, 384), dtype=np.float16)
        cov_out = np.zeros((N, 16, 16), dtype=np.float32)
        phrases = []
        for s in range(0, N, a.dino_bs):
            hi = min(N, s + a.dino_bs)
            examples = [ds[i] for i in range(s, hi)]   # list of {image,mask,phrase} dicts
            b = len(examples)
            ims = [ex["image"] for ex in examples]
            img_out[s:s + b] = dino_embed(dino, ims, mean, std, device, torch.float16)
            for i, ex in enumerate(examples):
                cov_out[s + i] = mask_to_cov(ex["mask"])
                phrases.append(ex["phrase"])
            if s % (a.dino_bs * 8) == 0 or hi >= N:
                print(f"[risbench]   {tag} dino/cov {hi}/{N}")

        # --- phrase EOS embeddings --------------------------------------------------
        txt_out = qwen_eos(qwen, tok, phrases, device, bs=a.qwen_bs)

        # --- persist ----------------------------------------------------------------
        np.save(img_path, img_out)
        np.save(cov_path, cov_out)
        np.save(txt_path, txt_out.astype(np.float16))
        with open(phr_path, "w") as f:
            json.dump(phrases, f)
        print(f"[risbench] {tag} saved: {img_path} {img_out.shape} | "
              f"{cov_path} {cov_out.shape} | {txt_path} {txt_out.shape}")
        del img_out, cov_out, txt_out

    print("[risbench] DONE")


if __name__ == "__main__":
    main()
