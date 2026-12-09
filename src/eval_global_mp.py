#!/usr/bin/env python3
"""Caption-group-aware full-gallery retrieval R@K for the sft2-global val split.

The sft2 val set has 8,167 images but only ~1,673 *distinct* captions (one caption like
"desert" is shared by hundreds of images). A naive diagonal-positive metric (the earlier
``eval_global_r1.py``) is degenerate on this data. This script measures the task the data
actually defines, in both directions:

  image  -> caption : each image is ranked against the DISTINCT captions; its own caption
                      is the single positive (well defined).
  caption-> image   : each DISTINCT caption is a query; its positive set is *all* val images
                      that carry that caption (multi-positive). R@K = any positive in top-K;
                      rank = the best (min) rank over its positives.

Usage:  python eval_global_mp.py --ckpt <path.ckpt> [--label NAME]
"""
from __future__ import annotations
import argparse, json, torch, numpy as np, torch.nn.functional as F
from train_global import global_cfg
from main import CLIPLightningModule, _load_weights_into_model

DEVICE = "cuda:0"
BS = 4096


def load_val(root: str):
    cls = np.load(f"{root}/val_cls_emb.npy", mmap_mode="r")
    txt = np.load(f"{root}/val_txt_emb.npy", mmap_mode="r")
    with open(f"{root}/val_captions.json") as f:
        caps = json.load(f)
    return cls, txt, caps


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


def retrieval(IMG, TXT, caps):
    N, D = IMG.shape
    # distinct captions (preserve first-seen order) + representative text row per caption
    distinct: list[str] = []
    cap2col: dict[str, int] = {}
    rep: list[int] = []
    for i, c in enumerate(caps):
        if c not in cap2col:
            cap2col[c] = len(distinct)
            distinct.append(c)
            rep.append(i)
    C = len(distinct)
    DTXT = TXT[torch.tensor(rep, device=TXT.device)]  # (C, D) one row per distinct caption

    out = {}
    # ---- image -> distinct caption (single positive per image) ----
    S = IMG @ DTXT.t()                                   # (N, C)
    pos_col = torch.tensor([cap2col[c] for c in caps], device=S.device)  # (N,)
    ar = torch.arange(N, device=S.device)
    r_i2t = (S > S[ar, pos_col].unsqueeze(1)).sum(1) + 1
    for k in (1, 5, 10, 50):
        out[f"i2t@{k}"] = float((r_i2t <= k).float().mean())
    out["i2t_rank"] = float(r_i2t.float().mean())

    # ---- distinct caption -> image (multi-positive: all images with that caption) ----
    S2 = DTXT @ IMG.t()                                  # (C, N) == S.t()
    best = torch.full((C,), N + 1, dtype=torch.long, device=S2.device)
    # for every (caption, its-positive-image) pair, compute the rank and keep the min per caption
    for r in range(C):
        pos_rows = (torch.tensor([cap2col[c] for c in caps], device=S2.device) == r)  # (N,) bool
        if not bool(pos_rows.any()):
            continue
        cols = pos_rows.nonzero(as_tuple=True)[0]
        ranks = (S2[r] > S2[r, cols].min()).sum() + 1     # best rank = #images beating the best positive
        best[r] = ranks
    for k in (1, 5, 10, 50):
        out[f"t2i@{k}"] = float((best <= k).float().mean())
    out["t2i_rank"] = float(best.float().mean())
    out["num_distinct"] = C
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
    cls, txt, caps = load_val(a.data_root)
    IMG, TXT = encode(model, cls, txt)
    res = retrieval(IMG, TXT, caps)
    name = a.label or a.ckpt.split("/")[-1]
    print(f"\n=== {name}  (val N={IMG.shape[0]}, distinct captions={res['num_distinct']}) ===")
    print(f"  image->caption  R@1={res['i2t@1']:.4f}  R@5={res['i2t@5']:.4f}  "
          f"R@10={res['i2t@10']:.4f}  R@50={res['i2t@50']:.4f}  mean_rank={res['i2t_rank']:.1f}")
    print(f"  caption->image  R@1={res['t2i@1']:.4f}  R@5={res['t2i@5']:.4f}  "
          f"R@10={res['t2i@10']:.4f}  R@50={res['t2i@50']:.4f}  mean_rank={res['t2i_rank']:.1f}")


if __name__ == "__main__":
    main()
