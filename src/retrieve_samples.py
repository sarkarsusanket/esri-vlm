"""Zero-shot retrieval demo: encode brand-new phrases (never seen in training) and
retrieve the best-matching before/after change pairs from the held-out test set.

Uses the trained spatio-temporal encoder (best change-st checkpoint) + the frozen
Qwen3-Embedding text tower, exactly as at training time.

    cd src && CUDA_VISIBLE_DEVICES=2 python retrieve_samples.py \
        --ckpt ../esri-vlm/change-st-v2/checkpoints/epoch=9-step=4320.ckpt --k 5
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from change_model import ChangeCLIP
from data_change import ChangePairDataset
from model import CLIP

INIT = "/home/susanket/esri-vlm/esri-vlm/6M-model-sam+osm/checkpoints/epoch=101-step=179622.ckpt"
EMB = "/data/susanket/vlm/data-change-v2/emb"
TEST_JSONL = "/data/susanket/vlm/data-change-v2/captions/captions_test.jsonl"

PHRASES = [
    "new building",
    "deforestation",
    "new parking lot",
    "new road",
    "new water body",
    "new field",
    "building removed",
    "trees planted",
]


def build_model(ckpt: str) -> ChangeCLIP:
    base = CLIP(
        embed_dim=256, image_resolution=224,
        text_model_name="Qwen/Qwen3-Embedding-0.6B", image_model_name="dinov2_vits14",
        text_pooling="last_eos", context_length=256,
        freeze_text_tower=True, freeze_image_tower=True,
        precomputed_image=True, precomputed_text=True, load_text_backbone=False,
        projection_type="transformer_image", projection_num_layers=2,
        projection_num_heads=8, projection_ff_dim=1024,
        logit_scale_init=math.log(10.0), use_logit_bias=True, logit_bias_init=-10.0,
    )
    st = torch.load(INIT, map_location="cpu", weights_only=False)["state_dict"]
    st = {k[len("model."):] if k.startswith("model.") else k: v for k, v in st.items()}
    base.load_state_dict(st, strict=True)
    m = ChangeCLIP(base, num_layers=4, n_heads=8, ff_dim=1024, dropout=0.0, theta=10000.0)
    cs = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    cs = {k[len("model."):] if k.startswith("model.") else k: v for k, v in cs.items()}
    m.load_state_dict(cs, strict=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="/home/susanket/esri-vlm/viz/v2_retrieval.png")
    a = ap.parse_args()

    dev = "cuda"
    m = build_model(a.ckpt).to(dev).eval()
    print(f"[init] loaded {a.ckpt}", flush=True)

    ds = ChangePairDataset(EMB, "test")
    n = len(ds)
    rows = [json.loads(l) for l in open(TEST_JSONL)]
    assert n == len(rows), f"test npy rows {n} != jsonl rows {len(rows)}"
    print(f"[test] {n} pairs", flush=True)

    # encode all test pairs (before, after) -> image embedding
    chunk = 256
    imgs = []
    with torch.no_grad():
        for i in range(0, n, chunk):
            idx = range(i, min(i + chunk, n))
            b = torch.stack([ds[j]["before"] for j in idx]).to(dev, torch.float32)
            af = torch.stack([ds[j]["after"] for j in idx]).to(dev, torch.float32)
            e = F.normalize(m.encode_pair(b, af).float(), dim=-1)
            imgs.append(e.cpu())
    img = torch.cat(imgs)  # (n, 256)
    del imgs
    torch.cuda.empty_cache()
    print(f"[encode] pairs done -> {tuple(img.shape)}", flush=True)

    # encode new phrases with the frozen Qwen text tower
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tm = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", torch_dtype=torch.bfloat16).to(dev).eval()
    with torch.no_grad():
        enc = tok(PHRASES, padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
        raw = tm(**enc).last_hidden_state[:, -1]
        txt = F.normalize(m.encode_caption(raw.float()).float(), dim=-1)  # (K, 256)

    sim = txt @ img.to(dev).t()  # (K, n)
    topk = sim.topk(a.k, dim=-1).indices  # (K, k)
    sim = sim.cpu(); del img
    torch.cuda.empty_cache()

    # print + montage
    from PIL import Image, ImageDraw, ImageFont
    F_ = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    f_head = ImageFont.truetype(FB, 16)
    f_cap = ImageFont.truetype(F_, 12)
    f_meta = ImageFont.truetype(F_, 11)
    COLW, IMGH = 460, 230
    results = []
    for ki, phrase in enumerate(PHRASES):
        print(f"\n### QUERY: {phrase!r}")
        hits = []
        for rank, j in enumerate(topk[ki].tolist()):
            r = rows[j]
            s = float(sim[ki, j])
            print(f"  {rank+1}. sim={s:.3f}  [{r['type']}·{r['direction']}|{r['region_id']}|{r['before_year']}->{r['after_year']}]")
            print(f"     cap: {r['caption'][:150]}")
            hits.append((r, s))
        results.append((phrase, hits))

    # montage: one row per phrase, top-3 pairs
    import textwrap
    nph = len(PHRASES); per = 3
    cellw = COLW + 12; cellh = IMGH + 92
    W = 20 + per * cellw + 10
    H = 40 + nph * cellh + 10
    M = Image.new("RGB", (W, H), (246, 246, 246))
    d = ImageDraw.Draw(M)
    d.text((20, 12), "v2 spatio-temporal change model — retrieval with SIMPLE captions (test set, top-3)  [ckpt: epoch 9]", font=f_head, fill=(10, 10, 10))
    for ki, (phrase, hits) in enumerate(results):
        y = 40 + ki * cellh
        d.text((20, y), f"Q: {phrase}", font=f_head, fill=(150, 30, 30))
        for j, (r, s) in enumerate(hits[:per]):
            x = 20 + j * cellw
            b = Image.open(r["before"]).convert("RGB")
            af = Image.open(r["after"]).convert("RGB")
            combo = Image.new("RGB", (b.width + af.width + 6, max(b.height, af.height)), (220, 30, 30))
            combo.paste(b, (0, 0)); combo.paste(af, (b.width + 6, 0))
            combo = combo.resize((COLW, IMGH))
            M.paste(combo, (x, y + 26))
            d.text((x + 2, y + IMGH + 30), f"sim={s:.3f}  {r['type']}·{r['direction']}  {r['region_id']}", font=f_meta, fill=(90, 90, 90))
            ty = y + IMGH + 48
            for line in textwrap.wrap(r["caption"], 66)[:2]:
                d.text((x + 2, ty), line, font=f_cap, fill=(20, 20, 20)); ty += 15
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    M.save(a.out)
    print(f"\n[montage] saved {a.out}")


if __name__ == "__main__":
    main()
