#!/usr/bin/env python3
"""Full-gallery region<->phrase retrieval R@K on the RISBench val split.

For every val sample we encode its masked region (pooled DINOv2 patches) and its phrase
through the (frozen) tower projections, then rank each region among ALL val phrases and each
phrase among ALL val regions. This is the retrieval task the region-CLIP objective trains for,
measured over the full 10k gallery (harder and more meaningful than in-batch R@1).

Usage:
    python eval_risbench_r1.py --ckpt <path.ckpt> [--label NAME]
Compare the stage-1 baseline against final-stage2-patch to see the fine-tune's effect.
"""
from __future__ import annotations
import argparse
import torch
import torch.nn.functional as F

from train_risbench import region_only_cfg
from main import CLIPLightningModule, _load_weights_into_model
import numpy as np

DEVICE = "cuda:0"
BS = 2048


def load_val(root: str):
    img = np.load(f"{root}/val_image_emb.npy", mmap_mode="r")
    cov = np.load(f"{root}/val_region_cov.npy", mmap_mode="r")
    txt = np.load(f"{root}/val_phrase_emb.npy", mmap_mode="r")
    return img, cov, txt


def encode(model, img, cov, txt, bs=BS):
    """Return (regions (N,D) unit-norm, phrases (N,D) unit-norm)."""
    R, T = [], []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(img), bs):
            x = torch.from_numpy(np.ascontiguousarray(img[s:s + bs])).to(DEVICE)
            c = torch.from_numpy(np.ascontiguousarray(cov[s:s + bs])).to(DEVICE).unsqueeze(1)
            t = torch.from_numpy(np.ascontiguousarray(txt[s:s + bs])).to(DEVICE)
            _, patches = model.model.encode_image(x, return_patches=True)
            r_emb, visible = model._region_embeddings(patches, c)
            R.append(r_emb.reshape(r_emb.shape[0], -1).float().cpu())
            T.append(F.normalize(model.model.encode_text_emb(t), dim=-1).float().cpu())
    return torch.cat(R), torch.cat(T)


@torch.no_grad()
def retrieval(r, t):
    s = r @ t.t()  # (N, N) cosine
    N = r.shape[0]
    ar = torch.arange(N, device=r.device)
    r_i2t = (s > s[ar, ar].unsqueeze(1)).sum(1) + 1  # rank of correct phrase for each region
    r_t2i = (s > s[ar, ar].unsqueeze(0)).sum(1) + 1  # rank of correct region for each phrase
    out = {}
    for k in (1, 5, 10, 50):
        out[f"i2t@{k}"] = float((r_i2t <= k).float().mean())
        out[f"t2i@{k}"] = float((r_t2i <= k).float().mean())
    out["i2t_rank"] = float(r_i2t.float().mean())
    out["t2i_rank"] = float(r_t2i.float().mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--data_root", default="/data/susanket/vlm/risbench")
    a = ap.parse_args()

    model = CLIPLightningModule(**region_only_cfg(lr=5e-5, warmup=20, weight_decay=0.1))
    _load_weights_into_model(model, a.ckpt)
    model.to(DEVICE)
    img, cov, txt = load_val(a.data_root)
    r, t = encode(model, img, cov, txt)
    res = retrieval(r, t)
    name = a.label or a.ckpt.split("/")[-1]
    print(f"\n=== {name}  (val N={r.shape[0]}) ===")
    print(f"  region->phrase  R@1={res['i2t@1']:.4f}  R@5={res['i2t@5']:.4f}  R@10={res['i2t@10']:.4f}  "
          f"R@50={res['i2t@50']:.4f}  mean_rank={res['i2t_rank']:.1f}")
    print(f"  phrase->region  R@1={res['t2i@1']:.4f}  R@5={res['t2i@5']:.4f}  R@10={res['t2i@10']:.4f}  "
          f"R@50={res['t2i@50']:.4f}  mean_rank={res['t2i_rank']:.1f}")


if __name__ == "__main__":
    main()
