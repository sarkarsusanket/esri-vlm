"""
Ths is to check the geometry of teh text vs patch vs image of vlm models.
PCA plot of the esri-vlm shared embedding space (same theme as the open-CLIP
clip_cls_patch_eos_pca / clip_cls_vs_eos_pca figures):

  * one color per file (tab20)
  * star (*)       = image CLS token             -> image projection head
  * circle (o)     = K random image patch tokens -> image projection head
  * diamond (D)    = text [EOS] token            -> text projection head
  * panel 1: CLS + sampled patches + EOS  (vlm_cls_patch_eos_pca.png)
  * panel 2: CLS vs EOS only              (vlm_cls_vs_eos_pca.png)
  * panel 3: CLS + EOS + the union of all keywords from the sampled rows'
             `key_elements` lists — no per-file colors, keywords are one colour
             (vlm_cls_eos_keywords_pca.png)
  * panel 4: CLS vs patches only (image tower in isolation)
             (vlm_cls_patch_pca.png)

The model is an esri-vlm checkpoint: frozen DINOv2 ViT-S/14 image tower + frozen
Qwen3-Embedding-0.6B text tower, each with a trained projection head into the
shared space (256-d for the lax2unwh checkpoints; the dimension is read from the
checkpoint, not hardcoded, so the "512-d" labels of the CLIP version adapt).

Run with the `myenv` python (has torch/transformers/sklearn/matplotlib):

    /data/ssarkar/miniconda3/envs/myenv/bin/python scripts/pca-plot.py

    # other checkpoint / more files / more patches / interactive window
    /data/ssarkar/miniconda3/envs/myenv/bin/python scripts/pca-plot.py \
        --ckpt_path /data/ssarkar/vlm/weights/lax2unwh/checkpoints/epoch=98-step=584793.ckpt \
        --n_images 50 --patches_per_file 8 --show
"""
from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

# Env must be set before importing torch / transformers / the repo code.
os.environ.setdefault("HF_HOME", "/data/ssarkar/hf_cache")   # team HF cache
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4,5,7")       # project GPUs (same as src/)

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from PIL import Image

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "eval"), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from main import CLIPLightningModule  # noqa: E402
from model import DINOV2_REPO         # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_CKPT = "/data/ssarkar/vlm/weights/lax2unwh/checkpoints/epoch=142-step=844701.ckpt"
DEFAULT_IMAGE_PARQUET = "/data/ssarkar/vlm/datav1/image-00.parquet"
DEFAULT_CAPTION_PARQUET = "/data/ssarkar/vlm/datav1/caption-00.parquet"
CAPTION_COL_CANDIDATES = ["caption", "summary", "text", "description", "dense_caption"]


# ==========================================
# Checkpoint loading (mirrors eval/eval.py)
# ==========================================

def load_vlm(ckpt_path: str, device: torch.device):
    """Rebuild the esri-vlm CLIP (DINOv2 + Qwen towers) from a training checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    try:
        from eval import is_sft_checkpoint, load_sft_clip
    except ImportError:
        is_sft_checkpoint = lambda c: False
        load_sft_clip = None

    if is_sft_checkpoint(ckpt):
        model, tokenizer = load_sft_clip(ckpt, device)
        return model.eval(), tokenizer

    if "hyper_parameters" not in ckpt:
        raise RuntimeError(f"{ckpt_path}: no hyper_parameters and no SFT metadata found; "
                           "cannot rebuild the model from this file.")

    for key in ("eval_downstream", "air_temp_data_path", "election_data_path", "_instantiator"):
        ckpt["hyper_parameters"].pop(key, None)
    model_hp = dict(ckpt["hyper_parameters"])
    model_hp["load_text_backbone"] = True
    lightning_model = CLIPLightningModule(**model_hp).to(device)
    lightning_model.load_state_dict(ckpt["state_dict"])
    lightning_model.eval()
    return lightning_model.model, lightning_model.tokenizer


# ==========================================
# Data
# ==========================================

def decode_image(raw) -> Image.Image:
    if isinstance(raw, dict):
        raw = raw.get("bytes")
    img = Image.open(io.BytesIO(bytes(raw))).convert("RGB")
    img.load()
    return img


def load_data(image_parquet: str, caption_parquet: str, join_col: str, image_col: str,
              caption_col: str, keywords_col: str | None, n_images: int, seed: int):
    """Join image/caption parquets and return (images, captions, filenames, kw_lists).

    ``kw_lists`` is a per-row list of keyword strings (``[]`` when the column is
    absent or the row has none).
    """
    cap_cols = [join_col, caption_col] + ([keywords_col] if keywords_col else [])
    cap_df = pd.read_parquet(caption_parquet, columns=cap_cols)
    cap_df[join_col] = cap_df[join_col].astype(str)
    cap_df = cap_df.dropna(subset=[join_col, caption_col]).drop_duplicates(subset=[join_col])
    if keywords_col:
        cap_df[keywords_col] = cap_df[keywords_col].map(
            lambda v: [str(k).strip() for k in v if str(k).strip()]
            if v is not None and len(v) else [])
    else:
        cap_df["__kw__"] = []

    img_names = pq.read_table(image_parquet, columns=[join_col]).to_pandas()
    img_names[join_col] = img_names[join_col].astype(str)
    merged = img_names.merge(cap_df, on=join_col, how="inner")
    if len(merged) == 0:
        raise RuntimeError(f"Inner join on '{join_col}' produced 0 rows between "
                           f"{image_parquet} and {caption_parquet}.")

    sample = merged.sample(n=min(n_images, len(merged)), random_state=seed).reset_index(drop=True)

    # Pull only the bytes for the sampled files (the image parquet is multi-GB).
    wanted = sorted(sample[join_col].astype(str).unique())
    bytes_df = ds.dataset(image_parquet, format="parquet").to_table(
        columns=[join_col, image_col],
        filter=pc.field(join_col).isin(wanted),
    ).to_pandas()
    bytes_df[join_col] = bytes_df[join_col].astype(str)
    bytes_df = bytes_df.dropna(subset=[image_col]).drop_duplicates(subset=[join_col])

    sample = sample.merge(bytes_df, on=join_col, how="left").dropna(subset=[image_col])
    sample = sample.reset_index(drop=True)
    if len(sample) == 0:
        raise RuntimeError("No rows survived the byte lookup; check file_name values.")

    filenames = sample[join_col].astype(str).tolist()
    captions = sample[caption_col].astype(str).tolist()
    kw_col = keywords_col if keywords_col else "__kw__"
    kw_lists = sample[kw_col].tolist()
    images = [decode_image(b) for b in sample[image_col]]
    return images, captions, filenames, kw_lists


# ==========================================
# Encoding
# ==========================================

def to_tensor(img: Image.Image, resolution: int) -> torch.Tensor:
    """Resize shorter side to `resolution`, center-crop, ImageNet-normalize -> CHW float32."""
    w, h = img.size
    scale = resolution / min(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - resolution) // 2, (nh - resolution) // 2
    img = img.crop((left, top, left + resolution, top + resolution))
    x = torch.from_numpy(np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, batch_size):
    """Encode a list of strings through the text tower -> (len(texts), D)."""
    ctx = int(getattr(model.transformer, "context_length", 256))
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                        max_length=ctx, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        out.append(model.encode_text(enc).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def encode_vlm(model, tokenizer, images, captions, keywords, device, batch_size):
    """Returns (cls (N,D), patches (N,P,D), eos (N,D), kw (M,D)) in the shared space."""
    dino = None
    if getattr(model.visual, "backbone", None) is None:
        # precomputed-image checkpoint: the DINOv2 backbone is not part of the checkpoint,
        # so run the frozen backbone ourselves and feed [CLS + patches] tokens into the
        # tower's projection head (same trick as eval/eval.py).
        try:
            dino = torch.hub.load(DINOV2_REPO, model.visual.model_name, trust_repo=True)
        except TypeError:  # older torch without trust_repo
            dino = torch.hub.load(DINOV2_REPO, model.visual.model_name)
        dino = dino.eval().to(device)

    n = len(images)
    resolution = int(getattr(model.visual, "image_resolution", 224))

    cls_all, patch_all = [], []
    for i in range(0, n, batch_size):
        xb = torch.stack([to_tensor(im, resolution) for im in images[i:i + batch_size]]).to(device)
        if dino is not None:
            feats = dino.forward_features(xb)
            tokens = torch.cat([feats["x_norm_clstoken"].unsqueeze(1),
                                feats["x_norm_patchtokens"]], dim=1)
            cls_t, patch_t = model.encode_image(tokens, return_patches=True)
        else:
            cls_t, patch_t = model.encode_image(xb, return_patches=True)
        cls_all.append(cls_t.cpu().numpy())
        patch_all.append(patch_t.cpu().numpy())

    eos = encode_texts(model, tokenizer, captions, device, batch_size)
    kw = encode_texts(model, tokenizer, keywords, device, batch_size) if keywords else None
    return (np.concatenate(cls_all, axis=0),
            np.concatenate(patch_all, axis=0),
            eos, kw)


# ==========================================
# Plots (same theme as the reference open-CLIP script)
# ==========================================

def add_file_legend(ax, filenames, colors, actual_n):
    from matplotlib.lines import Line2D
    if actual_n <= 20:
        file_handles = [
            Line2D([0], [0], marker="s", color="w",
                   label=(fn[-28:] if len(fn) > 28 else fn),
                   markerfacecolor=colors[i], markersize=9, linestyle="None")
            for i, fn in enumerate(filenames)
        ]
        ax.legend(handles=file_handles, loc="lower right", title="File (file_name)",
                  ncol=2 if actual_n > 8 else 1, fontsize=8, frameon=True)


def shape_legend(ax, handles):
    from matplotlib.lines import Line2D
    hs = [Line2D([0], [0], color="w", linestyle="None", **h) for h in handles]
    leg = ax.legend(handles=hs, loc="upper right", title="Representation", frameon=True)
    ax.add_artist(leg)


def plot_cls_patch_eos(img_cls, patches_sampled, txt_eos, filenames, colors,
                       k_img, dim, seed, path):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=seed).fit(
        np.vstack([img_cls, patches_sampled.reshape(-1, dim), txt_eos]))
    p_cls = pca.transform(img_cls)
    p_patch = pca.transform(patches_sampled.reshape(-1, dim)).reshape(img_cls.shape[0], k_img, 2)
    p_eos = pca.transform(txt_eos)
    evr = pca.explained_variance_ratio_ * 100
    actual_n = img_cls.shape[0]

    fig, ax = plt.subplots(figsize=(12, 8.5))
    for i in range(actual_n):
        c = colors[i]
        # Sampled image patches: circle (o)
        ax.scatter(p_patch[i, :, 0], p_patch[i, :, 1], color=c, marker="o", s=40,
                   alpha=0.55, edgecolors="white", linewidths=0.3, zorder=3)
        # Image CLS: star (*)
        ax.scatter(p_cls[i, 0], p_cls[i, 1], color=c, marker="*", s=260, alpha=0.98,
                   edgecolors="black", linewidths=0.9, zorder=6)
        # Text EOS: diamond (D)
        ax.scatter(p_eos[i, 0], p_eos[i, 1], color=c, marker="D", s=120, alpha=0.95,
                   edgecolors="black", linewidths=0.8, zorder=5)

    shape_legend(ax, [
        dict(marker="*", label=f"Image CLS ({dim}-d)", markerfacecolor="gray",
             markeredgecolor="black", markersize=14),
        dict(marker="o", label=f"Image Patch ({k_img}/file, {dim}-d)", markerfacecolor="gray",
             markeredgecolor="white", markersize=8),
        dict(marker="D", label=f"Text EOS ({dim}-d)", markerfacecolor="gray",
             markeredgecolor="black", markersize=10),
    ])
    add_file_legend(ax, filenames, colors, actual_n)

    ax.set_title(f"PCA ({dim}-d): Image CLS (*) & {k_img} Patches/File (o) + Text EOS (D) — [Ours]"
                 f"{actual_n} Files")
    ax.set_xlabel(f"PC1 ({evr[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1]:.1f}% variance)")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def plot_cls_vs_eos(img_cls, txt_eos, filenames, colors, dim, seed, path):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=seed).fit(np.vstack([img_cls, txt_eos]))
    p_cls = pca.transform(img_cls)
    p_eos = pca.transform(txt_eos)
    evr = pca.explained_variance_ratio_ * 100
    actual_n = img_cls.shape[0]

    fig, ax = plt.subplots(figsize=(11, 8))
    for i in range(actual_n):
        c = colors[i]
        ax.scatter(p_cls[i, 0], p_cls[i, 1], color=c, marker="*", s=270, alpha=0.98,
                   edgecolors="black", linewidths=0.9, zorder=5)
        ax.scatter(p_eos[i, 0], p_eos[i, 1], color=c, marker="D", s=125, alpha=0.95,
                   edgecolors="black", linewidths=0.8, zorder=4)

    shape_legend(ax, [
        dict(marker="*", label=f"Image CLS ({dim}-d)", markerfacecolor="gray",
             markeredgecolor="black", markersize=14),
        dict(marker="D", label=f"Text EOS ({dim}-d)", markerfacecolor="gray",
             markeredgecolor="black", markersize=10),
    ])
    add_file_legend(ax, filenames, colors, actual_n)

    ax.set_title(f"PCA ({dim}-d): Image CLS (*) vs. Text EOS (D) — {actual_n} Files")
    ax.set_xlabel(f"PC1 ({evr[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1]:.1f}% variance)")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def plot_cls_eos_keywords(img_cls, txt_eos, kw_emb, kw_names, dim, seed, path):
    """CLS + EOS + the union of all keywords across the sampled rows (single colour, no
    per-file theming)."""
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=seed).fit(np.vstack([img_cls, txt_eos, kw_emb]))
    p_cls = pca.transform(img_cls)
    p_eos = pca.transform(txt_eos)
    p_kw = pca.transform(kw_emb)
    evr = pca.explained_variance_ratio_ * 100
    actual_n = img_cls.shape[0]

    fig, ax = plt.subplots(figsize=(11, 8))

    # Keywords: one neutral colour, no per-file theming
    ax.scatter(p_kw[:, 0], p_kw[:, 1], color="0.35", marker="o", s=35, alpha=0.45,
               edgecolors="white", linewidths=0.2, zorder=2)
    for i in range(actual_n):
        ax.scatter(p_cls[i, 0], p_cls[i, 1], color="0.60", marker="*", s=270, alpha=0.98,
                   edgecolors="black", linewidths=0.9, zorder=5)
        ax.scatter(p_eos[i, 0], p_eos[i, 1], color="0.60", marker="D", s=125, alpha=0.95,
                   edgecolors="black", linewidths=0.8, zorder=4)

    shape_legend(ax, [
        dict(marker="*", label=f"Image CLS ({dim}-d)", markerfacecolor="gray",
             markeredgecolor="black", markersize=14),
        dict(marker="D", label=f"Text EOS ({dim}-d)", markerfacecolor="gray",
             markeredgecolor="black", markersize=10),
        dict(marker="o", label=f"Keyword ({len(kw_names)} unique)", markerfacecolor="gray",
             markeredgecolor="white", markersize=8),
    ])

    ax.set_title(f"PCA ({dim}-d): Image CLS (*), Text EOS (D) + {len(kw_names)} Keywords (o) — Ours"
                 f"{actual_n} Files")
    ax.set_xlabel(f"PC1 ({evr[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1]:.1f}% variance)")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def plot_cls_patch(img_cls, patches_sampled, filenames, colors, k_img, dim, seed, path):
    """CLS vs sampled patches only (image tower in isolation, no text tokens)."""
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=seed).fit(
        np.vstack([img_cls, patches_sampled.reshape(-1, dim)]))
    p_cls = pca.transform(img_cls)
    p_patch = pca.transform(patches_sampled.reshape(-1, dim)).reshape(img_cls.shape[0], k_img, 2)
    evr = pca.explained_variance_ratio_ * 100
    actual_n = img_cls.shape[0]

    fig, ax = plt.subplots(figsize=(11, 8))
    for i in range(actual_n):
        c = colors[i]
        # Sampled image patches: circle (o)
        ax.scatter(p_patch[i, :, 0], p_patch[i, :, 1], color=c, marker="o", s=40,
                   alpha=0.55, edgecolors="white", linewidths=0.3, zorder=3)
        # Image CLS: star (*)
        ax.scatter(p_cls[i, 0], p_cls[i, 1], color=c, marker="*", s=270, alpha=0.98,
                   edgecolors="black", linewidths=0.9, zorder=5)

    shape_legend(ax, [
        dict(marker="*", label=f"Image CLS ({dim}-d)", markerfacecolor="gray",
             markeredgecolor="black", markersize=14),
        dict(marker="o", label=f"Image Patch ({k_img}/file, {dim}-d)", markerfacecolor="gray",
             markeredgecolor="white", markersize=8),
    ])
    add_file_legend(ax, filenames, colors, actual_n)

    ax.set_title(f"PCA ({dim}-d): Image CLS (*) vs. {k_img} Patches/File (o) [Ours] — {actual_n} Files")
    ax.set_xlabel(f"PC1 ({evr[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1]:.1f}% variance)")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


# ==========================================
# Main
# ==========================================

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt_path", default=DEFAULT_CKPT, help="esri-vlm .ckpt checkpoint")
    ap.add_argument("--image_parquet", default=DEFAULT_IMAGE_PARQUET)
    ap.add_argument("--caption_parquet", default=DEFAULT_CAPTION_PARQUET)
    ap.add_argument("--join_col", default="file_name")
    ap.add_argument("--image_col", default="image_bytes")
    ap.add_argument("--caption_col", default=None,
                    help="default: first of %s present in the caption parquet" % CAPTION_COL_CANDIDATES)
    ap.add_argument("--keywords_col", default=None,
                    help="keyword list column (default: 'key_elements' if present)")
    ap.add_argument("--n_images", type=int, default=1000, help="files to sample (modest: per-file colors stay distinct)")
    ap.add_argument("--patches_per_file", type=int, default=5, help="random image patches sampled per file (out of 256)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", default=".", help="where the PNGs are written")
    ap.add_argument("--plot1", default="vlm_cls_patch_eos_pca.png")
    ap.add_argument("--plot2", default="vlm_cls_vs_eos_pca.png")
    ap.add_argument("--plot3", default="vlm_cls_eos_keywords_pca.png")
    ap.add_argument("--plot4", default="vlm_cls_patch_pca.png")
    ap.add_argument("--show", action="store_true", help="open an interactive window (also saves)")
    args = ap.parse_args()

    if not args.show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device(args.device if args.device.startswith("cuda")
                          and torch.cuda.is_available() else "cpu")

    # ---- data ----------------------------------------------------------------
    cap_cols = list(pq.read_schema(args.caption_parquet).names)
    caption_col = args.caption_col or next(
        (c for c in CAPTION_COL_CANDIDATES if c in cap_cols), None)
    if caption_col is None:
        raise ValueError(f"Could not find a caption column in {args.caption_parquet}. "
                         f"Available columns: {list(cap_cols)}")
    if args.join_col not in cap_cols:
        raise ValueError(f"Join column '{args.join_col}' not found in caption parquet. "
                         f"Available columns: {list(cap_cols)}")
    keywords_col = args.keywords_col or next(
        (c for c in ("key_elements", "keywords") if c in cap_cols), None)

    print(f"[data] image   : {args.image_parquet}")
    print(f"[data] caption : {args.caption_parquet} (column='{caption_col}', join='{args.join_col}')")
    images, captions, filenames, kw_lists = load_data(
        args.image_parquet, args.caption_parquet, args.join_col, args.image_col,
        caption_col, keywords_col, args.n_images, args.seed)
    actual_n = len(images)
    print(f"[data] sampled {actual_n} files")

    # Union of every keyword appearing in the sampled rows (plot 3)
    kw_set = sorted({kw for kws in kw_lists if kws for kw in kws})
    if kw_set:
        n_rows_kw = sum(1 for kws in kw_lists if kws)
        print(f"[data] keywords: {n_rows_kw}/{actual_n} rows have keywords, "
              f"{len(kw_set)} unique in the union")
    else:
        print(f"[data] keywords: none found (column={keywords_col!r}); plot 3 skipped")

    # ---- model ----------------------------------------------------------------
    print(f"[model] checkpoint: {args.ckpt_path}")
    model, tokenizer = load_vlm(args.ckpt_path, device)
    model.eval()
    dim = int(model.visual.proj.in_proj.weight.shape[0])
    n_patches = int((model.visual.image_resolution // 14) ** 2)
    print(f"[model] embed_dim={dim} image={getattr(model.visual, 'model_name', '?')} "
          f"text={getattr(model.transformer, 'model_name', '?')} patches/image={n_patches}")

    # ---- encode ----------------------------------------------------------------
    img_cls, img_patch, txt_eos, kw_emb = encode_vlm(model, tokenizer, images, captions,
                                                      kw_set, device, args.batch_size)
    print(f"[model] CLS {img_cls.shape} | patches {img_patch.shape} | EOS {txt_eos.shape} "
          f"| KW {None if kw_emb is None else kw_emb.shape}")

    # ---- sample K patches per file ---------------------------------------------
    k_img = min(args.patches_per_file, img_patch.shape[1])
    rng = np.random.default_rng(args.seed)
    sampled = np.empty((actual_n, k_img, dim), dtype=img_patch.dtype)
    for i in range(actual_n):
        idx = rng.choice(img_patch.shape[1], size=k_img, replace=False)
        sampled[i] = img_patch[i, idx]

    # ---- colors ----------------------------------------------------------------
    cmap = plt.get_cmap("tab20" if actual_n > 10 else "tab10")
    colors = [cmap(i % cmap.N) for i in range(actual_n)]

    # ---- plots -----------------------------------------------------------------
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p1 = out / args.plot1
    p2 = out / args.plot2
    plot_cls_patch_eos(img_cls, sampled, txt_eos, filenames, colors, k_img, dim,
                       args.seed, str(p1))
    plot_cls_vs_eos(img_cls, txt_eos, filenames, colors, dim, args.seed, str(p2))
    p3 = None
    if kw_emb is not None:
        p3 = out / args.plot3
        plot_cls_eos_keywords(img_cls, txt_eos, kw_emb, kw_set, dim, args.seed, str(p3))
    p4 = out / args.plot4
    plot_cls_patch(img_cls, sampled, filenames, colors, k_img, dim, args.seed, str(p4))

    # ---- summary ----------------------------------------------------------------
    cos = ((img_cls * txt_eos).sum(1)
           / (np.linalg.norm(img_cls, axis=1) * np.linalg.norm(txt_eos, axis=1) + 1e-9))
    order = np.argsort(-cos)
    print(f"\n[summary] image-CLS <-> text-EOS cosine: "
          f"mean={cos.mean():.3f}  min={cos.min():.3f}  max={cos.max():.3f}")
    print(f"[summary] top    : " + ", ".join(f"{filenames[i]}={cos[i]:.3f}" for i in order[:3]))
    print(f"[summary] bottom : " + ", ".join(f"{filenames[i]}={cos[i]:.3f}" for i in order[-3:]))
    if kw_emb is not None:
        cls_n = img_cls / np.linalg.norm(img_cls, axis=1, keepdims=True)
        kw_n = kw_emb / np.linalg.norm(kw_emb, axis=1, keepdims=True)
        kw_mean = (kw_n @ cls_n.T).mean(1)  # mean cosine of each keyword vs all CLS
        top, bot = np.argsort(-kw_mean)[:3], np.argsort(kw_mean)[:3]
        print(f"[summary] keyword<->CLS (mean over {actual_n} files) top    : "
              + ", ".join(f"'{kw_set[i]}'={kw_mean[i]:.3f}" for i in top))
        print(f"[summary] keyword<->CLS (mean over {actual_n} files) bottom : "
              + ", ".join(f"'{kw_set[i]}'={kw_mean[i]:.3f}" for i in bot))
    print(f"\nSaved {p1.resolve()}")
    print(f"Saved {p2.resolve()}")
    if p3 is not None:
        print(f"Saved {p3.resolve()}")
    print(f"Saved {p4.resolve()}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
