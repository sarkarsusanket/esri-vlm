#!/usr/bin/env python3
"""Full-gallery image<->caption retrieval R@K on the sft2-global val split.

For every val sample we encode its image CLS and its caption through the (frozen) tower
projections, then rank each image among ALL val captions and each caption among ALL val
images. This is the global retrieval task the ``w_global`` objective trains for, measured
over the full val gallery.

Usage:  python eval_global_r1.py --ckpt <path.ckpt> [--label NAME]
"""
from __future__ import annotations
import argparse, torch, numpy as np, torch.nn.functional as F
from train_global import global_cfg
from main import CLIPLightningModule, _load_weights_into_model

DEVICE = "cuda:0"
BS = 4096


def load_val(root: str):
    cls = np.load(f"{root}/val_cls_emb.npy", mmap_mode="r")  # (N,384)
    txt = np.load(f"{root}/val_txt_emb.npy", mmap_mode="r")  # (N,1024)
    return cls, txt


def encode(model, cls, txt, bs=BS):
    model.eval()
    IMG, TXT = [], []
    with torch.no_grad():
        for s in range(0, len(cls), bs):
            x = torch.from_numpy(np.ascontiguousarray(cls[s:s + bs])).to(DEVICE)
            t = torch.from_numpy(np.ascontiguousarray(txt[s:s + bs])).to(DEVICE)
            c = F.normalize(model.model.encode_image(x), dim=-1).float().cpu()
            e = F.normalize(model.model.encode_text_emb(t), dim=-1).float().cpu()
            IMG.append(c); TXT.append(e)
    return torch.cat(IMG), torch.cat(TXT)


@torch.no_grad()
def retrieval(img, txt):
    s = img @ txt.t()
    N = img.shape[0]
    ar = torch.arange(N, device=img.device)
    r_i2t = (s > s[ar, ar].unsqueeze(1)).sum(1) + 1
    r_t2i = (s > s[ar, ar].unsqueeze(0)).sum(1) + 1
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
    ap.add_argument("--data_root", default="/data/susanket/vlm/sft2-global")
    a = ap.parse_args()
    model = CLIPLightningModule(**global_cfg(lr=5e-5, warmup=20, weight_decay=0.1))
    _load_weights_into_model(model, a.ckpt)
    model.to(DEVICE)
    cls, txt = load_val(a.data_root)
    img, e = encode(model, cls, txt)
    res = retrieval(img, e)
    name = a.label or a.ckpt.split("/")[-1]
    print(f"\n=== {name}  (val N={img.shape[0]}) ===")
    print(f"  image->caption  R@1={res['i2t@1']:.4f}  R@5={res['i2t@5']:.4f}  R@10={res['i2t@10']:.4f}  "
          f"R@50={res['i2t@50']:.4f}  mean_rank={res['i2t_rank']:.1f}")
    print(f"  caption->image  R@1={res['t2i@1']:.4f}  R@5={res['t2i@5']:.4f}  R@10={res['t2i@10']:.4f}  "
          f"R@50={res['t2i@50']:.4f}  mean_rank={res['t2i_rank']:.1f}")


if __name__ == "__main__":
    main()
