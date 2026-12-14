"""
Image-Text Cross-Modal Evaluation Script (Class-based Folders + Parquet Caption + Segmentation Datasets with MRL Support)

Supports THREE checkpoint families (auto-detected from the checkpoint layout):

3. **full CLIP fine-tune** (trained by `src/train.py`, openai/clip-vit-large-patch14):
    top-level `model` key holding the HF CLIP state dict (`model.vision_model.*`,
    `model.text_model.*`, `model.visual_projection`, `model.text_projection`,
    `model.logit_scale`) plus a `config` dict. One shared 768-d L2-normalised space:
    image CLS + 256 patch tokens, and EOS-pooled text.

1. **Qwen-PEFT-LoRA** (trained by `src/finetune_lora.py`):

    * **DINOv2-ViT-L/14** (fine-tuned blocks, weights taken from the ckpt) -> (B, 257, 1024)
    * **Qwen3-Embedding-0.6B** (frozen base + LoRA on q/k/v/o, from the ckpt) -> (N, 1024) EOS states
    * trained heads:
        - image : img_in_proj (1024->512) + 2-layer transformer over the 257 tokens
        - text  : a single text_proj (1024->512) over the EOS state (the old TextMLP is gone)
    * state_dict keys carry the `img_tower.` / `qwen.` / `text_proj.` / `dino.` prefixes.

2. **original simplified SigLIP** (frozen DINO + frozen Qwen + trained `CLIP` head):
    state_dict keys carry the `model.` prefix (model.img_in_proj / model.text_in_proj /
    model.image_head / model.text_head / model.logit_scale / model.logit_bias).

In both cases `encode_image` / `encode_text` return **L2-normalised** vectors, so all
similarities below are plain cosines (no logit scale/bias, no modality-gap removal).

Evaluation categories (all under BENCHMARK_ROOT=/data/susanket/vlm/eval):
  1. image-class/   class subfolders           -> Acc@1/5, T2I/I2T retrieval
  2. image-cap/     *.parquet (image+caption)  -> 1:1 T2I/I2T retrieval
  3. image-seg/     *.parquet (image+mask+caption)
                    -> patch-level segmentation via patch-token similarity:
                       threshold sweep (top-k% patches, per-image midpoint) scored with
                       IoU -> mIoU / mIoU@threshold / F1, plus hallucination metrics for
                       negative queries.

The segmentation datasets are prepared by `eval/prepare_seg_data.py` from
  - earth-insights/OVEarth-Bench            (open-vocabulary + referring + reasoning, incl. negatives)
  - ibm-esa-geospatial/TerraMesh-Masks val  (binary masks + class captions)

Usage:
    python eval/eval.py --ckpt_path <ckpt> --output <eval.html> --mrl_dims 64 128 256
    python eval/eval.py --ckpt_path <ckpt> --skip_class --skip_cap          # segmentation only
    python eval/eval.py --ckpt_path <ckpt> --seg_percentiles 2 5 10 20 40   # threshold sweep
"""
import os
# Pin the HF cache (Qwen3-Embedding-0.6B) and stay offline. MUST be set before
# `transformers` is imported below. (setdefault: an explicit HF_HOME env var wins.)
os.environ.setdefault("HF_HOME", "/data/ssarkar/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2,4,5,7")


import argparse
import io
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(_REPO_ROOT / "src"))
sys.path.append(str(_REPO_ROOT))
from model import CLIP as CLIPFineTuned    # new full-fine-tune wrapper (src/model.py, HF CLIP)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

BENCHMARK_ROOT = rf"/data/ssarkar/vlm/eval"

# Frozen backbones (must match the precomputed training features exactly)
DINOV2_REPO = "facebookresearch/dinov2"
DINOV2_NAME = "dinov2_vitl14"                                   # CLS + 256 patches, 1024-d
DINO_WEIGHTS = str(Path.home() / ".cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth")
TEXT_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"                    # EOS-state text tower
TEXT_MAX_LENGTH = 256                                            # prompt tokens (explicit EOS appended on top)


# ==========================================
# Legacy trained heads (inlined from the pre-refactor src/model.py)
#
# The trainers for families 1-2 were removed from src/ when it was refactored for the
# CLIP full fine-tune; eval.py keeps these head definitions self-contained so those old
# checkpoints remain evaluable. `CLIPHead` is the old `CLIP` class.
# ==========================================

class TextMLP(nn.Module):
    """Two-layer MLP with a residual skip around the whole block.

    ``x (N, D) -> (N, D)``  :  ``x + fc2(gelu(fc1(x)))``.
    """

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(x)))


class ImageTransformer(nn.Module):
    """Two transformer layers (pre-norm self-attention + FFN) over the CLS + patch tokens.

    ``x (B, T, D) -> (B, T, D)`` where ``T = 1 (CLS) + P (patches)``, with a learnable
    position embedding added before the stack.
    """

    def __init__(self, dim: int, nhead: int, num_layers: int, ff_dim: int, num_tokens: int):
        super().__init__()
        self.num_tokens = num_tokens
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=ff_dim,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.num_tokens:
            raise ValueError(f"expected {self.num_tokens} tokens, got {x.shape[1]}")
        x = x + self.pos_embed
        return self.encoder(x)


class CLIPHead(nn.Module):
    """Old simplified-SigLIP head (pre-refactor `CLIP`): in-projs + residual heads.

    Everything L2-normalised, so a dot product is a cosine similarity.
    """

    def __init__(
        self,
        in_dim: int = 1024,
        embed_dim: int = 1024,
        img_nhead: int = 16,
        img_layers: int = 2,
        img_ff: int = 4096,
        img_tokens: int = 257,   # 1 CLS + 256 DINOv2-L/14 patches (16x16 grid)
        text_hidden: int = 2048,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.img_in_proj = nn.Linear(in_dim, embed_dim)
        self.text_in_proj = nn.Linear(in_dim, embed_dim)
        self.image_head = ImageTransformer(embed_dim, img_nhead, img_layers, img_ff, img_tokens)
        self.text_head = TextMLP(embed_dim, text_hidden)

    def encode_image(self, dino: torch.Tensor):
        """dino (B, 1 + P, in_dim) -> (cls (B, D), patches (B, P, D)), both L2-normalised."""
        dino = self.img_in_proj(dino)
        out = self.image_head(dino)
        cls = F.normalize(out[:, 0], dim=-1)
        patches = F.normalize(out[:, 1:], dim=-1)
        return cls, patches

    def encode_text(self, emb: torch.Tensor) -> torch.Tensor:
        """emb (N, in_dim) precomputed EOS states -> (N, D) L2-normalised."""
        emb = self.text_in_proj(emb)
        return F.normalize(self.text_head(emb), dim=-1)


# ==========================================
# Model loading (new simplified SigLIP + frozen backbones)
# ==========================================

class VLM:
    """New simplified SigLIP: frozen DINOv2-ViT-L/14 + frozen Qwen3-0.6B + trained CLIP head.

    Exposes the `encode_image(pixels, return_patches=...)` / `encode_text(texts)` signatures the
    eval pipeline uses, so the metric + report code is unchanged. Both encoders return
    L2-normalised vectors (dot == cosine).
    """

    def __init__(self, clip_head: CLIPHead, dino, text_model, tokenizer, device: torch.device):
        self.clip_head = clip_head
        self.dino = dino
        self.text_model = text_model
        self.tokenizer = tokenizer
        self.device = device
        self.embed_dim = int(clip_head.embed_dim)
        self.in_dim = int(clip_head.in_dim)
        self.eos_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # ------------------------------------------------------------------ image
    def _dino_feats(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) ImageNet-normalised pixels -> (B, 1+P, in_dim) DINOv2 CLS+patch features."""
        x = pixels.to(self.device, torch.float16)
        out = self.dino.forward_features(x)
        return torch.cat([out["x_norm_clstoken"].unsqueeze(1), out["x_norm_patchtokens"]], dim=1)

    @torch.inference_mode()
    def encode_image(self, pixels: torch.Tensor, return_patches: bool = False):
        """pixels (B,3,H,W) -> cls (B,D) [and patches (B,P,D) when return_patches], both normalised."""
        feats = self._dino_feats(pixels)
        cls, patches = self.clip_head.encode_image(feats.float())
        if return_patches:
            return cls, patches
        return cls

    # ------------------------------------------------------------------- text
    @torch.inference_mode()
    def encode_text(self, texts: List[str], batch_size: int = 256) -> torch.Tensor:
        """list[str] -> (N, D) normalised embeddings via Qwen3 EOS state + trained text head.

        Matches the precompute convention: tokens without special tokens + an explicit EOS,
        right-padded, hidden state gathered at the EOS position.
        """
        outs: List[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[i:i + batch_size]]
            ids = self.tokenizer(
                batch, add_special_tokens=False, truncation=True,
                max_length=TEXT_MAX_LENGTH - 1,
            )["input_ids"]
            ids = [x + [self.eos_id] for x in ids]
            L = max(len(x) for x in ids)
            input_ids = torch.full((len(ids), L), self.pad_id, dtype=torch.long)
            attn = torch.zeros((len(ids), L), dtype=torch.long)
            for r, x in enumerate(ids):
                input_ids[r, :len(x)] = torch.tensor(x, dtype=torch.long)
                attn[r, :len(x)] = 1
            input_ids, attn = input_ids.to(self.device), attn.to(self.device)
            h = self.text_model(input_ids=input_ids, attention_mask=attn).last_hidden_state
            last = attn.sum(dim=1) - 1                                  # EOS position (right pad)
            eos = h[torch.arange(len(ids), device=self.device), last].float()
            outs.append(self.clip_head.encode_text(eos))
        return torch.cat(outs, dim=0)


def load_dino_vitl14(device: torch.device):
    """Frozen DINOv2-ViT-L/14 from the local torch-hub cache + local weights (offline-friendly)."""
    try:
        dino = torch.hub.load(DINOV2_REPO, DINOV2_NAME, pretrained=True, trust_repo=True)
    except Exception:
        dino = torch.hub.load(DINOV2_REPO, DINOV2_NAME, pretrained=False, trust_repo=True)
        dino.load_state_dict(torch.load(DINO_WEIGHTS, map_location="cpu", weights_only=True))
    return dino.eval().to(device, torch.float16)


# ==========================================
# Qwen-PEFT-LoRA checkpoints (src/finetune_lora.py)
#
#   text  : Qwen3-0.6B (frozen base + LoRA on q/k/v/o)  -> EOS state -> text_proj (1024->512)
#   image : DINOv2-L (fine-tuned blocks, from ckpt)     -> 257 tokens -> img_in_proj + ImageTransformer
#   loss  : SigLIP global (logit_scale/logit_bias are NOT used for eval; plain cosine)
#
# Lightning ckpt layout (GlobalModule): state_dict keys prefixed with
#   img_tower. / qwen. (PeftModel) / text_proj. / dino.  + hyper_parameters (in_dim, embed_dim,
#   lora_r, lora_alpha, lora_dropout, ...).
# ==========================================

class ImageTowerHead(nn.Module):
    """Image side of a finetune_lora checkpoint: in-proj + 2-layer transformer over 257 tokens."""

    def __init__(self, in_dim: int = 1024, embed_dim: int = 512, nhead: int = 16,
                 layers: int = 2, ff: int = 4096, tokens: int = 257):
        super().__init__()
        self.img_in_proj = nn.Linear(in_dim, embed_dim)
        self.image_head = ImageTransformer(embed_dim, nhead, layers, ff, tokens)

    def forward(self, tokens: torch.Tensor):
        return self.image_head(self.img_in_proj(tokens))


class VLM_LoRA:
    """Qwen3-0.6B + PEFT-LoRA text tower + fine-tuned DINOv2-L image tower (finetune_lora.py).

    Exposes the same `encode_image(pixels, return_patches=...)` / `encode_text(texts)` interface
    as `VLM`, so the metric + report code is unchanged. Both encoders return L2-normalised
    vectors (dot == cosine).
    """

    def __init__(self, image_tower: ImageTowerHead, text_proj: nn.Linear, qwen, dino,
                 tokenizer, device: torch.device):
        self.image_tower = image_tower
        self.text_proj = text_proj
        self.qwen = qwen
        self.dino = dino
        self.tokenizer = tokenizer
        self.device = device
        self.embed_dim = int(image_tower.img_in_proj.out_features)
        self.in_dim = int(image_tower.img_in_proj.in_features)
        self.eos_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # ------------------------------------------------------------------ image
    @torch.inference_mode()
    def encode_image(self, pixels: torch.Tensor, return_patches: bool = False):
        """pixels (B,3,H,W) -> cls (B,D) [and patches (B,P,D) when return_patches], both normalised."""
        x = pixels.to(self.device, torch.float16)
        out = self.dino.forward_features(x)
        feats = torch.cat([out["x_norm_clstoken"].unsqueeze(1), out["x_norm_patchtokens"]], dim=1)
        if feats.dtype != self.image_tower.img_in_proj.weight.dtype:
            feats = feats.to(self.image_tower.img_in_proj.weight.dtype)
        toks = self.image_tower(feats)
        cls = F.normalize(toks[:, 0], dim=-1)
        if return_patches:
            return cls, F.normalize(toks[:, 1:], dim=-1)
        return cls

    # ------------------------------------------------------------------- text
    @torch.inference_mode()
    def encode_text(self, texts: List[str], batch_size: int = 256) -> torch.Tensor:
        """list[str] -> (N, D) normalised embeddings via LoRA'd Qwen3 EOS state + text_proj.

        Matches the training convention: tokens without special tokens + an explicit EOS,
        right-padded, hidden state gathered at the EOS position.
        """
        outs: List[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[i:i + batch_size]]
            ids = self.tokenizer(
                batch, add_special_tokens=False, truncation=True,
                max_length=TEXT_MAX_LENGTH - 1,
            )["input_ids"]
            ids = [x + [self.eos_id] for x in ids]
            L = max(len(x) for x in ids)
            input_ids = torch.full((len(ids), L), self.pad_id, dtype=torch.long)
            attn = torch.zeros((len(ids), L), dtype=torch.long)
            for r, x in enumerate(ids):
                input_ids[r, :len(x)] = torch.tensor(x, dtype=torch.long)
                attn[r, :len(x)] = 1
            input_ids, attn = input_ids.to(self.device), attn.to(self.device)
            h = self.qwen(input_ids=input_ids, attention_mask=attn).last_hidden_state
            last = attn.sum(dim=1) - 1                                  # EOS position (right pad)
            eos = h[torch.arange(len(ids), device=self.device), last]
            if eos.dtype != self.text_proj.weight.dtype:
                eos = eos.to(self.text_proj.weight.dtype)
            outs.append(F.normalize(self.text_proj(eos), dim=-1))
        return torch.cat(outs, dim=0)


def load_vlm_lora(ckpt: dict, ckpt_path: str, device: torch.device) -> VLM_LoRA:
    """Build the VLM from a Lightning checkpoint of the Qwen-PEFT-LoRA model (finetune_lora.py)."""
    from peft import LoraConfig, get_peft_model

    hp = dict(ckpt.get("hyper_parameters", {}))
    in_dim = int(hp.get("in_dim", 1024))
    embed_dim = int(hp.get("embed_dim", 512))
    lora_r = int(hp.get("lora_r", 8))
    lora_alpha = float(hp.get("lora_alpha", 16.0))
    lora_dropout = float(hp.get("lora_dropout", 0.05))
    print(f"  hparams: in_dim={in_dim} embed_dim={embed_dim} "
          f"lora r={lora_r} alpha={lora_alpha} dropout={lora_dropout}")

    state = ckpt["state_dict"]

    # ---- image tower (img_in_proj + image_head; logit_scale/logit_bias not used for eval)
    image_tower = ImageTowerHead(in_dim, embed_dim)
    tower_state = {k[len("img_tower."):]: v for k, v in state.items()
                   if k.startswith("img_tower.")
                   and not k.startswith(("img_tower.logit_scale", "img_tower.logit_bias"))}
    missing, unexpected = image_tower.load_state_dict(tower_state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected image-tower keys in {ckpt_path}: {unexpected[:6]}")
    if missing:
        raise ValueError(f"missing image-tower keys in {ckpt_path}: {missing[:6]}")
    print(f"  loaded {len(tower_state)} image-tower tensors from {Path(ckpt_path).name}")
    image_tower = image_tower.to(device).eval()

    # ---- text bridge: EOS (1024) -> embed_dim (random-init Linear in training)
    text_proj = nn.Linear(in_dim, embed_dim)
    tp_state = {k[len("text_proj."):]: v for k, v in state.items() if k.startswith("text_proj.")}
    text_proj.load_state_dict(tp_state, strict=True)
    print(f"  loaded text_proj {tuple(text_proj.weight.shape)} from {Path(ckpt_path).name}")
    text_proj = text_proj.to(device).eval()

    # ---- Qwen base (frozen) + PEFT LoRA adapters from the ckpt
    print("  loading Qwen3-Embedding-0.6B + PEFT-LoRA ...")
    base = AutoModel.from_pretrained(
        TEXT_MODEL_NAME, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    base.config.use_cache = False
    lora_cfg = LoraConfig(task_type=None,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                          r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none")
    qwen = get_peft_model(base, lora_cfg)
    lora_state = {k[len("qwen."):]: v for k, v in state.items()
                  if k.startswith("qwen.") and (".lora_A." in k or ".lora_B." in k)}
    n_pairs = sum(1 for k in lora_state if ".lora_A." in k)
    qwen.load_state_dict(lora_state, strict=False)
    if n_pairs == 0:
        raise ValueError(f"no LoRA adapter weights found in {ckpt_path} (expected 28 layers x 4)")
    print(f"  loaded {len(lora_state)} LoRA tensors ({n_pairs} q/k/v/o pairs) into {Path(ckpt_path).name}")
    qwen = qwen.to(device).eval()

    # ---- DINO: full weights from the ckpt (includes the fine-tuned blocks)
    print("  loading DINOv2-ViT-L/14 weights from checkpoint ...")
    dino = torch.hub.load(DINOV2_REPO, DINOV2_NAME, pretrained=False, trust_repo=True)
    dino_state = {k[len("dino."):]: v for k, v in state.items() if k.startswith("dino.")}
    if len(dino_state) < 100:
        raise ValueError(f"checkpoint has no full DINO state dict ({len(dino_state)} 'dino.*' keys) "
                         f"- cannot reconstruct the fine-tuned image backbone")
    missing, unexpected = dino.load_state_dict(dino_state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected dino keys in {ckpt_path}: {unexpected[:6]}")
    if missing:
        print(f"  WARNING: {len(missing)} dino keys left at random init, e.g. {missing[:6]}")
    dino = dino.eval().to(device, torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    vlm = VLM_LoRA(image_tower, text_proj, qwen, dino, tokenizer, device)
    print(f"  VLM ready (LoRA) | embed_dim={vlm.embed_dim} | dino={DINOV2_NAME} | text={TEXT_MODEL_NAME}")
    return vlm


def load_vlm_legacy(ckpt: dict, ckpt_path: str, device: torch.device) -> VLM:
    """Build the VLM from a Lightning checkpoint of the original simplified SigLIP model
    (frozen DINO + frozen Qwen + trained CLIP head with the `model.` key prefix)."""
    hp = dict(ckpt.get("hyper_parameters", {}))
    in_dim = int(hp.get("in_dim", 1024))
    embed_dim = int(hp.get("embed_dim", 512))
    print(f"  hparams: in_dim={in_dim} embed_dim={embed_dim} mrl_dims={hp.get('mrl_dims')}")

    clip_head = CLIPHead(in_dim=in_dim, embed_dim=embed_dim)
    state = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    missing, unexpected = clip_head.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected keys in {ckpt_path}: {unexpected[:6]}")
    if missing:
        print(f"  WARNING: {len(missing)} missing keys, e.g. {missing[:6]}")
    clip_head = clip_head.to(device).eval()
    print(f"  loaded {len(state)} head tensors from {Path(ckpt_path).name}")

    print("  loading frozen DINOv2-ViT-L/14 + Qwen3-Embedding-0.6B ...")
    dino = load_dino_vitl14(device)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    text_model = AutoModel.from_pretrained(
        TEXT_MODEL_NAME, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    vlm = VLM(clip_head, dino, text_model, tokenizer, device)
    print(f"  VLM ready | embed_dim={vlm.embed_dim} | dino={DINOV2_NAME} | text={TEXT_MODEL_NAME}")
    return vlm


# ==========================================
# Full CLIP fine-tune checkpoints (src/train.py)
#
#   model : openai/clip-vit-large-patch14, both towers fully fine-tuned
#   space : one shared 768-d L2-normalised space (projection_dim):
#             image CLS + 256 patch tokens  (post_layernorm -> visual_projection)
#             text, EOS-pooled              (text_model -> text_projection)
#   ckpt  : top-level "model" = HF CLIP state dict, plus "config" / "step" / "optimizer"
# ==========================================

class VLM_CLIP:
    """Full-fine-tuned CLIP-L/14 (src/train.py) behind the shared eval interface.

    `encode_image(pixels, return_patches=...)` / `encode_text(texts)` return L2-normalised
    vectors computed exactly as at training time (bf16 autocast on CUDA; text pooled at
    the EOS token with the same BOS/EOS tokenisation as `src/data.py`).
    """

    def __init__(self, clip: CLIPFineTuned, tokenizer, device: torch.device):
        self.clip = clip
        self.tokenizer = tokenizer
        self.device = device
        self.embed_dim = int(clip.embed_dim)
        self.in_dim = 1024
        self._use_autocast = (device.type == "cuda")

    # ------------------------------------------------------------------ image
    @torch.inference_mode()
    def encode_image(self, pixels: torch.Tensor, return_patches: bool = False):
        """pixels (B,3,H,W) -> cls (B,D) [and patches (B,P,D) when return_patches], normalised."""
        pixels = pixels.to(self.device)
        if self._use_autocast:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cls, patches = self.clip.images(pixels)
        else:
            cls, patches = self.clip.images(pixels)
        cls = cls.float()
        if return_patches:
            return cls, patches.float()
        return cls

    # ------------------------------------------------------------------- text
    @torch.inference_mode()
    def encode_text(self, texts: List[str], batch_size: int = 256) -> torch.Tensor:
        """list[str] -> (N, D) normalised embeddings (same tokenisation as training)."""
        outs: List[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[i:i + batch_size]]
            ids = torch.tensor(
                self.tokenizer(
                    batch, add_special_tokens=True, truncation=True,
                    max_length=77, padding="max_length",
                )["input_ids"],
                dtype=torch.long,
            ).to(self.device)
            if self._use_autocast:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    emb = self.clip.text(ids)
            else:
                emb = self.clip.text(ids)
            outs.append(emb.float())
        return torch.cat(outs, dim=0)


def load_vlm_clip(ckpt: dict, ckpt_path: str, device: torch.device) -> VLM_CLIP:
    """Build the VLM from a src/train.py checkpoint (full CLIP fine-tune)."""
    model_name = ckpt.get("config", {}).get("model_name", "openai/clip-vit-large-patch14")
    print(f"  loading {model_name} ...")
    clip = CLIPFineTuned(model_name)
    clip.load_state_dict(ckpt["model"], strict=True)   # wrapper state dict keys = "model.*"
    clip = clip.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"  loaded {len(ckpt['model'])} tensors (strict) from {Path(ckpt_path).name} "
          f"| step={ckpt.get('step')} | embed_dim={clip.embed_dim} | patches={clip.num_patches}")
    vlm = VLM_CLIP(clip, tokenizer, device)
    print(f"  VLM ready (CLIP-L/14 full fine-tune) | embed_dim={vlm.embed_dim}")
    return vlm


def load_vlm(ckpt_path: str, device: torch.device):
    """Auto-detect the checkpoint type and build the matching VLM.

    * full CLIP fine-tune (src/train.py): top-level `model` + `config` keys
    * Qwen-PEFT-LoRA checkpoint (src/finetune_lora.py)  -> `VLM_LoRA`
    * original simplified SigLIP checkpoint (`model.*` keys) -> `VLM`
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # full CLIP fine-tune: weights under "model" (no "state_dict"), HF CLIP keys
    if "model" in ckpt and "state_dict" not in ckpt:
        if any(k.startswith("model.vision_model.") for k in ckpt["model"]):
            print("  detected full-CLIP fine-tune checkpoint (src/train.py format)")
            return load_vlm_clip(ckpt, ckpt_path, device)
    keys = list(ckpt["state_dict"].keys())
    if any(".lora_A." in k or ".lora_B." in k for k in keys):
        print("  detected Qwen-PEFT-LoRA checkpoint (finetune_lora.py format)")
        return load_vlm_lora(ckpt, ckpt_path, device)
    if any(k.startswith("model.") for k in keys):
        print("  detected original simplified-SigLIP checkpoint")
        return load_vlm_legacy(ckpt, ckpt_path, device)
    raise ValueError(f"unrecognised checkpoint format, first keys: {keys[:8]}")


# ==========================================
# Datasets
# ==========================================

class ImageFolderFlat(Dataset):
    """Loads images from class subfolders in image-class/ directory."""

    def __init__(self, root: str, image_size: int = 224):
        self.root = Path(root)
        self.image_size = image_size

        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        self.samples: List[Tuple[Path, str]] = []
        self.class_names: List[str] = sorted([
            d.name for d in self.root.iterdir() if d.is_dir()
        ])
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        for cls_name in self.class_names:
            cls_dir = self.root / cls_name
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}:
                    self.samples.append((img_path, cls_name))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, cls_name = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (self.image_size, self.image_size))
        image = self.transform(image)
        return image, self.class_to_idx[cls_name]


class ParquetCaptionDataset(Dataset):
    """Loads image-caption pairs directly from a Parquet file containing image bytes and text."""

    def __init__(self, parquet_path: str, image_size: int = 224):
        self.df = pd.read_parquet(parquet_path)
        self.image_size = image_size

        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        caption = str(row["caption"])
        img_bytes = row["image"]

        try:
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            image = Image.new("RGB", (self.image_size, self.image_size))

        image = self.transform(image)
        return image, caption


class ParquetSegDataset(Dataset):
    """Loads (image, mask, caption) rows from a segmentation Parquet (see prepare_seg_data.py).

    The ground-truth mask is transformed with exactly the same geometry as the image
    (Resize(image_size) + CenterCrop(image_size)) so that patch cells line up with the
    mask pixels at evaluation time.
    """

    def __init__(self, parquet_path: str, image_size: int = 224):
        self.df = pd.read_parquet(parquet_path)
        self.image_size = image_size

        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.df)

    def _transform_mask(self, mask: np.ndarray) -> np.ndarray:
        """Applies the image transform geometry (Resize + CenterCrop) to a (H, W) binary mask."""
        S = self.image_size
        h, w = mask.shape
        # torchvision Resize(int size): short edge -> exactly `size`, long edge rounded
        if h > w:
            new_w, new_h = int(round(w * S / h)), S
        else:
            new_h, new_w = int(round(h * S / w)), S
        mimg = Image.fromarray((mask > 0).astype(np.uint8) * 255)
        mimg = mimg.resize((new_w, new_h), Image.NEAREST)
        # torchvision CenterCrop
        left = (new_w - S) // 2
        top = (new_h - S) // 2
        mimg = mimg.crop((left, top, left + S, top + S))
        return np.asarray(mimg, dtype=np.float32) > 127

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            image = Image.open(io.BytesIO(row["image"])).convert("RGB")
        except Exception:
            image = Image.new("RGB", (self.image_size, self.image_size))
        mask = np.asarray(Image.open(io.BytesIO(row["mask"])))

        return (
            self.transform(image),
            self._transform_mask(mask),
            str(row["caption"]),
            bool(row["negative"]) if "negative" in row.index else False,
        )


# ==========================================
# Feature Extraction Helpers
# ==========================================

def encode_images_in_batches(vlm: VLM, dataloader: DataLoader, device: torch.device) -> Tuple[np.ndarray, list]:
    """Computes normalised image (CLS) embeddings for a (image, target) dataloader."""
    all_embeddings, all_targets = [], []

    with torch.inference_mode():
        for images, targets in dataloader:
            images = images.to(device)
            embeddings = vlm.encode_image(images)          # (B, D), already L2-normalised
            all_embeddings.append(embeddings.float().cpu().numpy())

            if isinstance(targets, torch.Tensor):
                all_targets.append(targets.numpy())
            else:
                all_targets.extend(targets)

    if len(all_targets) > 0 and isinstance(all_targets[0], np.ndarray):
        all_targets = np.concatenate(all_targets, axis=0)

    return np.concatenate(all_embeddings, axis=0), all_targets


def encode_prompts(vlm: VLM, prompts: List[str], device: torch.device, batch_size: int = 256) -> np.ndarray:
    """Computes normalised text embeddings for a list of prompt strings."""
    return vlm.encode_text(prompts, batch_size=batch_size).float().cpu().numpy()


def encode_seg_in_batches(vlm: VLM, dataloader: DataLoader, device: torch.device,
                          dims: List[int]) -> Tuple[Dict[int, np.ndarray], np.ndarray, List[str], np.ndarray]:
    """Per-patch cosine similarity between image patch tokens and the prompt, for each dim.

    Returns ``sims`` (dim -> (N, P) array of patch similarities), the (N, S, S) masks,
    the captions and the negative flags.
    """
    all_sims = {dim: [] for dim in dims}
    all_masks, all_captions, all_negatives = [], [], []

    with torch.inference_mode():
        for images, masks, captions, negatives in dataloader:
            images = images.to(device)
            _, patches = vlm.encode_image(images, return_patches=True)   # (B, P, D), normalised

            text = vlm.encode_text(list(captions))                        # (B, D), normalised

            for dim in dims:
                p = F.normalize(patches[..., :dim], dim=-1)
                t = F.normalize(text[..., :dim], dim=-1)
                all_sims[dim].append((p * t.unsqueeze(1)).sum(-1).float().cpu().numpy())

            all_masks.append(masks.numpy() if isinstance(masks, torch.Tensor) else np.stack(masks))
            all_captions.extend(captions)
            if not isinstance(negatives, torch.Tensor):
                negatives = torch.tensor(negatives, dtype=torch.bool)
            all_negatives.append(negatives.cpu().numpy())

    sims = {dim: np.concatenate(v, axis=0) for dim, v in all_sims.items()}
    return sims, np.concatenate(all_masks, axis=0), all_captions, np.concatenate(all_negatives, axis=0)


# ==========================================
# Metrics Computation
# ==========================================

def compute_retrieval_metrics(sim_matrix: np.ndarray, is_1to1: bool = False, img_labels: np.ndarray = None):
    n_text, n_img = sim_matrix.shape

    # 1. Text-to-Image (T2I)
    t2i_r1, t2i_r5, t2i_r10 = 0.0, 0.0, 0.0
    for i in range(n_text):
        ranks = np.argsort(-sim_matrix[i, :])
        matched = (ranks == i) if is_1to1 else (img_labels[ranks] == i)

        hit_ranks = np.where(matched)[0]
        if len(hit_ranks) > 0:
            first_hit = hit_ranks[0]
            if first_hit < 1: t2i_r1 += 1.0
            if first_hit < 5: t2i_r5 += 1.0
            if first_hit < 10: t2i_r10 += 1.0

    t2i_res = {
        "T2I_R@1": t2i_r1 / n_text,
        "T2I_R@5": t2i_r5 / n_text,
        "T2I_R@10": t2i_r10 / n_text,
    }

    # 2. Image-to-Text (I2T)
    i2t_r1, i2t_r5, i2t_r10 = 0.0, 0.0, 0.0
    for j in range(n_img):
        ranks = np.argsort(-sim_matrix[:, j])
        matched = (ranks == j) if is_1to1 else (ranks == img_labels[j])

        hit_ranks = np.where(matched)[0]
        if len(hit_ranks) > 0:
            first_hit = hit_ranks[0]
            if first_hit < 1: i2t_r1 += 1.0
            if first_hit < 5: i2t_r5 += 1.0
            if first_hit < 10: i2t_r10 += 1.0

    i2t_res = {
        "I2T_R@1": i2t_r1 / n_img,
        "I2T_R@5": i2t_r5 / n_img,
        "I2T_R@10": i2t_r10 / n_img,
    }

    return {**t2i_res, **i2t_res}


def compute_classification_accuracy(sim_matrix: np.ndarray, img_labels: np.ndarray) -> Dict[str, float]:
    logits = sim_matrix.T
    probs = F.softmax(torch.tensor(logits), dim=-1).numpy()

    top1_correct = 0
    top5_correct = 0
    n_samples = len(img_labels)

    for i in range(n_samples):
        ranking = np.argsort(-probs[i])
        target = img_labels[i]

        if target == ranking[0]:
            top1_correct += 1
        if target in ranking[:5]:
            top5_correct += 1

    return {
        "Acc@1": top1_correct / n_samples,
        "Acc@5": top5_correct / min(5, probs.shape[1]) if probs.shape[1] >= 5 else top1_correct / n_samples
    }


def compute_seg_metrics(sims: np.ndarray, masks: np.ndarray, negatives: np.ndarray,
                        percentiles: List[int], image_size: int) -> Dict:
    """Threshold-sweep segmentation metrics from patch-token similarities.

    Two thresholding schemes are evaluated (the patch similarities are cosine values in
    a margin-trained space, so no absolute scale is calibrated):

      top-k% sweep   : the top-k% most similar patches of each image are predicted as
                       foreground -> mIoU@p{k} / F1@p{k}
      per-image mid  : threshold = (min + max) / 2 of the image's own similarity
                       distribution -> mIoU@mid / F1@mid (adaptive to object size)

    Headline metrics:
      mIoU / F1@best : best value across all thresholds (the "IoU@threshold")
      best_threshold : which threshold won ("p{k}" or "mid")

    Negatives (no target present) are scored via their confidence:
      Pos_maxSim / Neg_maxSim : mean best patch similarity (lower Neg = better)
      Neg_Halluc_Rate         : fraction of negatives as confident as the 75th percentile
                                of positives (lower = better hallucination suppression)
    """
    N, P = sims.shape
    G = image_size // 14  # DINOv2 patch grid side (patch size 14)
    cell = image_size // G
    assert G * G == P, f"expected {G * G} patches for image_size={image_size}, got {P}"

    pos = ~negatives
    max_sim = sims.max(axis=1)
    res: Dict = {}
    res["num_negative"] = float((~pos).sum())

    if pos.any():
        gt = (masks > 0.5)[pos]
        gt_area = gt.sum(axis=(1, 2))
        s_pos = sims[pos]
        best_iou, best_f1, best_name = -1.0, -1.0, None

        def rasterize(patch_pred: np.ndarray) -> np.ndarray:
            pred = patch_pred.reshape(-1, G, G)
            return np.repeat(np.repeat(pred, cell, axis=2), cell, axis=1) > 0.5

        def score(pred: np.ndarray):
            inter = np.logical_and(pred, gt).sum(axis=(1, 2))
            union = np.logical_or(pred, gt).sum(axis=(1, 2))
            iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
            f1 = 2.0 * inter / np.maximum(pred.sum(axis=(1, 2)) + gt_area, 1)
            return float(iou.mean()), float(f1.mean())

        def update(name: str, iou_m: float, f1_m: float):
            nonlocal best_iou, best_f1, best_name
            if iou_m > best_iou:
                best_iou, best_f1, best_name = iou_m, f1_m, name

        # 1) global top-k% threshold sweep
        for k in percentiles:
            thr = np.percentile(s_pos, 100.0 - k, axis=1, keepdims=True)
            iou_m, f1_m = score(rasterize(s_pos >= thr))
            res[f"mIoU@p{k}"] = iou_m
            res[f"F1@p{k}"] = f1_m
            update(f"p{k}", iou_m, f1_m)

        # 2) per-image adaptive threshold: midpoint of the similarity range
        mid = (s_pos.max(axis=1, keepdims=True) + s_pos.min(axis=1, keepdims=True)) / 2.0
        iou_m, f1_m = score(rasterize(s_pos >= mid))
        res["mIoU@mid"] = iou_m
        res["F1@mid"] = f1_m
        update("mid", iou_m, f1_m)

        res["mIoU"] = max(best_iou, 0.0)
        res["best_threshold"] = best_name
        res["F1@best"] = max(best_f1, 0.0)
        res["Pos_maxSim"] = float(max_sim[pos].mean())

    if (~pos).any():
        res["Neg_maxSim"] = float(max_sim[~pos].mean())
        if pos.any():
            thr = np.percentile(max_sim[pos], 75)
            res["Neg_Halluc_Rate"] = float((max_sim[~pos] > thr).mean())

    return res


# ==========================================
# Evaluation Processors (with MRL breakdown)
# ==========================================

def evaluate_mrl_metrics(txt_emb_full: np.ndarray, img_emb_full: np.ndarray, mrl_dims: List[int], is_1to1: bool, img_labels: np.ndarray = None, evaluate_cls: bool = False) -> Dict[int, Dict]:
    mrl_results = {}
    max_dim = txt_emb_full.shape[1]

    for dim in mrl_dims:
        if dim > max_dim:
            continue

        txt_sub = txt_emb_full[:, :dim]
        img_sub = img_emb_full[:, :dim]

        txt_sub = txt_sub / np.linalg.norm(txt_sub, axis=-1, keepdims=True)
        img_sub = img_sub / np.linalg.norm(img_sub, axis=-1, keepdims=True)

        sim_matrix = txt_sub @ img_sub.T
        retrieval_metrics = compute_retrieval_metrics(sim_matrix, is_1to1=is_1to1, img_labels=img_labels)

        dim_res = {**retrieval_metrics}
        if evaluate_cls and img_labels is not None:
            cls_metrics = compute_classification_accuracy(sim_matrix, img_labels)
            dim_res.update(cls_metrics)

        mrl_results[dim] = dim_res

    return mrl_results


def evaluate_image_class(vlm: VLM, dataset_dir: Path, device: torch.device, batch_size: int, image_size: int, mrl_dims: List[int]) -> Dict:
    dataset = ImageFolderFlat(str(dataset_dir), image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    img_emb, img_labels = encode_images_in_batches(vlm, loader, device)

    prompts = [f"{cls.replace('_', ' ')}" for cls in dataset.class_names]
    txt_emb = encode_prompts(vlm, prompts, device)

    sim_matrix_full = txt_emb @ img_emb.T
    retrieval_metrics_full = compute_retrieval_metrics(sim_matrix_full, is_1to1=False, img_labels=img_labels)
    cls_metrics_full = compute_classification_accuracy(sim_matrix_full, img_labels)

    mrl_metrics = evaluate_mrl_metrics(txt_emb, img_emb, mrl_dims, is_1to1=False, img_labels=img_labels, evaluate_cls=True)

    return {
        "num_images": len(dataset),
        "num_classes": len(dataset.class_names),
        **retrieval_metrics_full,
        **cls_metrics_full,
        "mrl_metrics": mrl_metrics
    }


def evaluate_image_cap(vlm: VLM, parquet_path: Path, device: torch.device, batch_size: int, image_size: int, mrl_dims: List[int]) -> Dict:
    dataset = ParquetCaptionDataset(str(parquet_path), image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    img_emb, captions = encode_images_in_batches(vlm, loader, device)
    txt_emb = encode_prompts(vlm, list(captions), device)

    sim_matrix_full = txt_emb @ img_emb.T
    retrieval_metrics_full = compute_retrieval_metrics(sim_matrix_full, is_1to1=True)

    mrl_metrics = evaluate_mrl_metrics(txt_emb, img_emb, mrl_dims, is_1to1=True, evaluate_cls=False)

    return {
        "num_images": len(dataset),
        "T2I_R@1": retrieval_metrics_full["T2I_R@1"],
        "I2T_R@1": retrieval_metrics_full["I2T_R@1"],
        "mrl_metrics": mrl_metrics
    }


def evaluate_image_seg(vlm: VLM, parquet_path: Path, device: torch.device,
                       batch_size: int, image_size: int, mrl_dims: List[int],
                       percentiles: List[int]) -> Dict:
    dataset = ParquetSegDataset(str(parquet_path), image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # the full embedding dimension is known directly from the trained head
    full_dim = int(vlm.embed_dim)
    dims = sorted({full_dim} | {int(d) for d in mrl_dims if int(d) <= full_dim})

    sims, masks, captions, negatives = encode_seg_in_batches(vlm, loader, device, dims)

    full_metrics = compute_seg_metrics(sims[full_dim], masks, negatives, percentiles, image_size)
    mrl_metrics = {
        dim: compute_seg_metrics(sims[dim], masks, negatives, percentiles, image_size)
        for dim in dims
    }

    return {
        "num_samples": len(dataset),
        **full_metrics,
        "mrl_metrics": mrl_metrics
    }


# ==========================================
# Report Generation
# ==========================================

def generate_html_report(
    checkpoint_path: str,
    benchmark_root: str,
    class_results: Dict[str, Dict],
    cap_results: Dict[str, Dict],
    seg_results: Dict[str, Dict],
    seg_percentiles: List[int],
    mrl_dims: List[int],
    output_path: str,
):
    ckpt_name = Path(checkpoint_path).name

    # Helper function to build rows for a given dataset results dict and dimension type (full or MRL dim)
    def build_class_rows(get_metrics_fn):
        rows_html = ""
        for ds_name, r in sorted(class_results.items()):
            m = get_metrics_fn(r)
            if not m: continue
            rows_html += f"""
            <tr>
                <td class="ds-name">{ds_name}</td>
                <td>{r['num_images']:,}</td>
                <td>{r['num_classes']}</td>
                <td class="metric-highlight">{m.get('Acc@1', 0)*100:.2f}%</td>
                <td>{m.get('Acc@5', 0)*100:.2f}%</td>
                <td>{m.get('T2I_R@1', 0)*100:.2f}%</td>
                <td>{m.get('T2I_R@5', 0)*100:.2f}%</td>
                <td>{m.get('T2I_R@10', 0)*100:.2f}%</td>
                <td>{m.get('I2T_R@1', 0)*100:.2f}%</td>
                <td>{m.get('I2T_R@5', 0)*100:.2f}%</td>
                <td>{m.get('I2T_R@10', 0)*100:.2f}%</td>
            </tr>"""
        return rows_html

    def build_cap_rows(get_metrics_fn):
        rows_html = ""
        for ds_name, r in sorted(cap_results.items()):
            m = get_metrics_fn(r)
            if not m: continue
            rows_html += f"""
            <tr>
                <td class="ds-name">{ds_name}</td>
                <td>{r['num_images']:,}</td>
                <td class="metric-highlight">{m.get('T2I_R@1', 0)*100:.2f}%</td>
                <td class="metric-highlight">{m.get('I2T_R@1', 0)*100:.2f}%</td>
            </tr>"""
        return rows_html

    def build_seg_rows(get_metrics_fn):
        pcols = " ".join(f"<th>mIoU@top{p}%</th>" for p in seg_percentiles)
        rows_html = ""
        for ds_name, r in sorted(seg_results.items()):
            m = get_metrics_fn(r)
            if not m: continue

            def fmt(key, pct=True, dec=2):
                v = m.get(key)
                if v is None:
                    return "-"
                return f"{v * 100:.{dec}f}%" if pct else f"{v:.{dec}f}"

            pcells = "".join(f"<td>{fmt(f'mIoU@p{p}')}</td>" for p in seg_percentiles)
            rows_html += f"""
            <tr>
                <td class="ds-name">{ds_name}</td>
                <td>{r['num_samples']:,}</td>
                <td>{m.get('num_negative', 0):.0f}</td>
                <td class="metric-highlight">{fmt('mIoU')}</td>
                <td>{m.get('best_threshold', '-')}</td>
                {pcells}
                <td>{fmt('mIoU@mid')}</td>
                <td>{fmt('F1@best')}</td>
                <td>{fmt('Pos_maxSim', pct=False, dec=3)}</td>
                <td>{fmt('Neg_maxSim', pct=False, dec=3)}</td>
                <td>{fmt('Neg_Halluc_Rate')}</td>
            </tr>"""
        return pcols, rows_html

    def seg_avg_cells(get_metrics_fn):
        keys = (["mIoU", "mIoU@mid", "F1@best", "Pos_maxSim", "Neg_maxSim", "Neg_Halluc_Rate"]
                + [f"mIoU@p{p}" for p in seg_percentiles])
        sums: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        for r in seg_results.values():
            m = get_metrics_fn(r)
            if not m: continue
            for k in keys:
                if k in m:
                    sums[k] = sums.get(k, 0.0) + m[k]
                    counts[k] = counts.get(k, 0) + 1
        avg = {k: sums[k] / counts[k] for k in sums}

        def fmt(key, pct=True, dec=2):
            if key not in avg:
                return "-"
            v = avg[key]
            return f"{v * 100:.{dec}f}%" if pct else f"{v:.{dec}f}"

        pcells = "".join(f"<td>{fmt(f'mIoU@p{p}')}</td>" for p in seg_percentiles)
        return (f'<tr class="avg-row"><td>Average</td><td>-</td><td>-</td>'
                f'<td>{fmt("mIoU")}</td><td>-</td>{pcells}'
                f'<td>{fmt("mIoU@mid")}</td><td>{fmt("F1@best")}</td>'
                f'<td>{fmt("Pos_maxSim", pct=False, dec=3)}</td><td>{fmt("Neg_maxSim", pct=False, dec=3)}</td>'
                f'<td>{fmt("Neg_Halluc_Rate")}</td></tr>')

    def seg_table(title: str, get_metrics_fn):
        pcols, rows = build_seg_rows(get_metrics_fn)
        avg_row = seg_avg_cells(get_metrics_fn) if seg_results else ""
        return f"""
    <div class="card">
        <h3>{title}</h3>
        <table>
            <thead>
                <tr><th>Dataset</th><th>Samples</th><th>Negatives</th><th>mIoU (best)</th><th>@thresh</th>{pcols}<th>mIoU@mid</th><th>F1@best</th><th>PosMaxSim</th><th>NegMaxSim</th><th>Halluc</th></tr>
            </thead>
            <tbody>
                {rows}
                {avg_row}
            </tbody>
        </table>
    </div>
    """

    def compute_class_avg(get_metrics_fn, keys):
        avg = defaultdict(float)
        count = len(class_results)
        if count == 0: return avg
        for r in class_results.values():
            m = get_metrics_fn(r)
            for k in keys:
                avg[k] += m.get(k, 0)
        for k in avg: avg[k] /= count
        return avg

    def compute_cap_avg(get_metrics_fn, keys):
        avg = defaultdict(float)
        count = len(cap_results)
        if count == 0: return avg
        for r in cap_results.values():
            m = get_metrics_fn(r)
            for k in keys:
                avg[k] += m.get(k, 0)
        for k in avg: avg[k] /= count
        return avg

    class_keys = ["Acc@1", "Acc@5", "T2I_R@1", "T2I_R@5", "T2I_R@10", "I2T_R@1", "I2T_R@5", "I2T_R@10"]
    cap_keys = ["T2I_R@1", "I2T_R@1"]

    # Generate Full Dimension Section
    full_class_rows = build_class_rows(lambda r: r)
    full_class_avg = compute_class_avg(lambda r: r, class_keys)
    full_cap_rows = build_cap_rows(lambda r: r)
    full_cap_avg = compute_cap_avg(lambda r: r, cap_keys)
    full_seg_html = seg_table("Image-Segmentation Benchmarks", lambda r: r) if seg_results else ""

    sections_html = f"""
    <div class="section-title"><span>Full Dimension Evaluation</span> <span class="badge">Base Embeddings</span></div>
    
    <div class="card">
        <h3>Image-Class Benchmarks</h3>
        <table>
            <thead>
                <tr><th>Dataset</th><th>Images</th><th>Classes</th><th>Acc@1</th><th>Acc@5</th><th>T2I R@1</th><th>T2I R@5</th><th>T2I R@10</th><th>I2T R@1</th><th>I2T R@5</th><th>I2T R@10</th></tr>
            </thead>
            <tbody>
                {full_class_rows}
                {f'<tr class="avg-row"><td>Average</td><td>-</td><td>-</td><td>{full_class_avg["Acc@1"]*100:.2f}%</td><td>{full_class_avg["Acc@5"]*100:.2f}%</td><td>{full_class_avg["T2I_R@1"]*100:.2f}%</td><td>{full_class_avg["T2I_R@5"]*100:.2f}%</td><td>{full_class_avg["T2I_R@10"]*100:.2f}%</td><td>{full_class_avg["I2T_R@1"]*100:.2f}%</td><td>{full_class_avg["I2T_R@5"]*100:.2f}%</td><td>{full_class_avg["I2T_R@10"]*100:.2f}%</td></tr>' if class_results else ''}
            </tbody>
        </table>
    </div>

    <div class="card">
        <h3>Image-Caption Benchmarks</h3>
        <table>
            <thead>
                <tr><th>Dataset</th><th>Images</th><th>T2I R@1</th><th>I2T R@1</th></tr>
            </thead>
            <tbody>
                {full_cap_rows}
                {f'<tr class="avg-row"><td>Average</td><td>-</td><td>{full_cap_avg["T2I_R@1"]*100:.2f}%</td><td>{full_cap_avg["I2T_R@1"]*100:.2f}%</td></tr>' if cap_results else ''}
            </tbody>
        </table>
    </div>

    {full_seg_html}
    """

    # Generate Separate Tables for each MRL Dimension
    for dim in mrl_dims:
        dim_class_rows = build_class_rows(lambda r: r.get("mrl_metrics", {}).get(dim, {}))
        dim_class_avg = compute_class_avg(lambda r: r.get("mrl_metrics", {}).get(dim, {}), class_keys)

        dim_cap_rows = build_cap_rows(lambda r: r.get("mrl_metrics", {}).get(dim, {}))
        dim_cap_avg = compute_cap_avg(lambda r: r.get("mrl_metrics", {}).get(dim, {}), cap_keys)

        dim_seg_html = seg_table(f"Image-Segmentation Benchmarks (Dim {dim})",
                                lambda r, dim=dim: r.get("mrl_metrics", {}).get(dim, {})) if seg_results else ""

        sections_html += f"""
        <div class="section-title" style="margin-top: 48px;"><span>MRL Dimension: {dim}</span> <span class="badge">Truncated Embeddings</span></div>
        
        <div class="card">
            <h3>Image-Class Benchmarks (Dim {dim})</h3>
            <table>
                <thead>
                    <tr><th>Dataset</th><th>Images</th><th>Classes</th><th>Acc@1</th><th>Acc@5</th><th>T2I R@1</th><th>T2I R@5</th><th>T2I R@10</th><th>I2T R@1</th><th>I2T R@5</th><th>I2T R@10</th></tr>
                </thead>
                <tbody>
                    {dim_class_rows}
                    {f'<tr class="avg-row"><td>Average</td><td>-</td><td>-</td><td>{dim_class_avg["Acc@1"]*100:.2f}%</td><td>{dim_class_avg["Acc@5"]*100:.2f}%</td><td>{dim_class_avg["T2I_R@1"]*100:.2f}%</td><td>{dim_class_avg["T2I_R@5"]*100:.2f}%</td><td>{dim_class_avg["T2I_R@10"]*100:.2f}%</td><td>{dim_class_avg["I2T_R@1"]*100:.2f}%</td><td>{dim_class_avg["I2T_R@5"]*100:.2f}%</td><td>{dim_class_avg["I2T_R@10"]*100:.2f}%</td></tr>' if class_results else ''}
                </tbody>
            </table>
        </div>

        <div class="card">
            <h3>Image-Caption Benchmarks (Dim {dim})</h3>
            <table>
                <thead>
                    <tr><th>Dataset</th><th>Images</th><th>T2I R@1</th><th>I2T R@1</th></tr>
                </thead>
                <tbody>
                    {dim_cap_rows}
                    {f'<tr class="avg-row"><td>Average</td><td>-</td><td>{dim_cap_avg["T2I_R@1"]*100:.2f}%</td><td>{dim_cap_avg["I2T_R@1"]*100:.2f}%</td></tr>' if cap_results else ''}
                </tbody>
            </table>
        </div>

        {dim_seg_html}
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VLM MRL Evaluation Report - {ckpt_name}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
    :root {{
        --bg-main: #f8fafc;
        --card-bg: #ffffff;
        --text-primary: #0f172a;
        --text-secondary: #64748b;
        --accent: #2563eb;
        --border: #e2e8f0;
    }}
    body {{
        font-family: 'Inter', sans-serif;
        background-color: var(--bg-main);
        color: var(--text-primary);
        margin: 0;
        padding: 40px 20px;
    }}
    .container {{
        max-width: 1200px;
        margin: 0 auto;
    }}
    .header {{
        background: var(--card-bg);
        padding: 24px 32px;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        border: 1px solid var(--border);
        margin-bottom: 24px;
    }}
    .header h1 {{
        margin: 0 0 8px 0;
        font-size: 24px;
        font-weight: 700;
    }}
    .header .meta {{
        font-size: 14px;
        color: var(--text-secondary);
    }}
    .section-title {{
        font-size: 18px;
        font-weight: 600;
        margin: 32px 0 16px 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    .card {{
        background: var(--card-bg);
        border-radius: 12px;
        border: 1px solid var(--border);
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        overflow: hidden;
        margin-bottom: 24px;
        padding: 16px 24px;
    }}
    .card h3 {{
        margin-top: 8px;
        font-size: 15px;
        color: var(--text-secondary);
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        text-align: left;
        font-size: 14px;
        margin-top: 10px;
    }}
    th {{
        background: #f1f5f9;
        padding: 12px 16px;
        font-weight: 600;
        color: #475569;
        border-bottom: 1px solid var(--border);
    }}
    td {{
        padding: 14px 16px;
        border-bottom: 1px solid var(--border);
    }}
    tr:hover td {{ background: #f8fafc; }}
    .ds-name {{ font-weight: 500; color: var(--text-primary); }}
    .metric-highlight {{ font-weight: 600; color: var(--accent); }}
    .avg-row td {{
        background: #eff6ff;
        font-weight: 700;
        color: #1e40af;
        border-top: 2px solid #bfdbfe;
    }}
    .badge {{
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 12px;
        font-weight: 600;
        background: #e0e7ff;
        color: #3730a3;
    }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>VLM MRL Evaluation Dashboard</h1>
        <div class="meta">
            <strong>Checkpoint:</strong> {ckpt_name} &nbsp;|&nbsp; 
            <strong>Benchmark Root:</strong> {benchmark_root} &nbsp;|&nbsp;
            <strong>Evaluated MRL Dimensions:</strong> {mrl_dims}
        </div>
    </div>

    {sections_html}
</div>
</body>
</html>"""

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nReport successfully saved to {output_path}")


# ==========================================
# Main Execution Pipeline
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate CLIP / SigLIP-family checkpoints on class, caption and segmentation evaluation suites with MRL support.")
    parser.add_argument("--ckpt_path", type=str, required=True,
                        help="Path to .ckpt checkpoint file (full CLIP fine-tune from src/train.py, "
                             "Qwen-PEFT-LoRA from src/finetune_lora.py, or the original simplified SigLIP)")
    parser.add_argument("--benchmark_root", type=str, default=BENCHMARK_ROOT,
                        help=f"Benchmark root containing image-class/ image-cap/ image-seg/ (default: {BENCHMARK_ROOT})")
    parser.add_argument("--output", type=str, default=None, help="Output HTML path")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--mrl_dims", type=int, nargs="+", default=[64, 128, 256], help="List of MRL dimensions to evaluate")
    parser.add_argument("--seg_percentiles", type=int, nargs="+", default=[2, 5, 10, 20, 40],
                        help="Top-k%% of patches predicted foreground for the segmentation threshold sweep")
    parser.add_argument("--skip_class", action="store_true", help="Skip the image-class benchmarks")
    parser.add_argument("--skip_cap", action="store_true", help="Skip the image-caption benchmarks")
    parser.add_argument("--skip_seg", action="store_true", help="Skip the image-segmentation benchmarks")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else (torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    print(f"Loading checkpoint: {args.ckpt_path}")
    print(f"Evaluating MRL dimensions: {args.mrl_dims}")
    vlm = load_vlm(args.ckpt_path, device)

    benchmark_root = Path(args.benchmark_root)
    class_dir = benchmark_root / "image-class"
    cap_dir = benchmark_root / "image-cap"
    seg_dir = benchmark_root / "image-seg"

    class_results = {}
    cap_results = {}
    seg_results = {}

    # 1. Evaluate image-class/
    if not args.skip_class and class_dir.exists():
        for ds in sorted([d for d in class_dir.iterdir() if d.is_dir()]):
            print(f"\n[Image-Class] Evaluating {ds.name}...", end=" ", flush=True)
            t0 = time.time()
            res = evaluate_image_class(vlm, ds, device, args.batch_size, args.image_size, args.mrl_dims)
            print(f"done ({time.time()-t0:.1f}s) | Acc@1: {res['Acc@1']*100:.2f}% | T2I R@1: {res['T2I_R@1']*100:.2f}%")
            for dim, mrl_res in res["mrl_metrics"].items():
                print(f"   -> MRL Dim {dim}: Acc@1: {mrl_res.get('Acc@1', 0)*100:.2f}% | T2I R@1: {mrl_res['T2I_R@1']*100:.2f}%")
            class_results[ds.name] = res

    # 2. Evaluate image-cap/
    if not args.skip_cap and cap_dir.exists():
        parquet_files = sorted(list(cap_dir.glob("*.parquet")))
        for p_file in parquet_files:
            ds_name = p_file.stem
            print(f"\n[Image-Cap] Evaluating {ds_name}...", end=" ", flush=True)
            t0 = time.time()
            res = evaluate_image_cap(vlm, p_file, device, args.batch_size, args.image_size, args.mrl_dims)
            print(f"done ({time.time()-t0:.1f}s) | T2I R@1: {res['T2I_R@1']*100:.2f}%")
            for dim, mrl_res in res["mrl_metrics"].items():
                print(f"   -> MRL Dim {dim}: T2I R@1: {mrl_res['T2I_R@1']*100:.2f}%")
            cap_results[ds_name] = res

    # 3. Evaluate image-seg/ (patch-level segmentation from text prompts)
    if not args.skip_seg and seg_dir.exists():
        seg_files = sorted(seg_dir.glob("*.parquet"))
        for p_file in seg_files:
            ds_name = p_file.stem
            print(f"\n[Image-Seg] Evaluating {ds_name}...", end=" ", flush=True)
            t0 = time.time()
            res = evaluate_image_seg(vlm, p_file, device, args.batch_size,
                                     args.image_size, args.mrl_dims, args.seg_percentiles)
            print(f"done ({time.time()-t0:.1f}s) | mIoU@best: {res.get('mIoU', 0)*100:.2f}% "
                  f"(threshold: {res.get('best_threshold', '-')})")
            for dim, mrl_res in res["mrl_metrics"].items():
                print(f"   -> MRL Dim {dim}: mIoU@best: {mrl_res.get('mIoU', 0)*100:.2f}%")
            seg_results[ds_name] = res

    # 4. Generate HTML Report
    output_path = args.output or f"eval_report_{Path(args.ckpt_path).stem}_mrl.html"
    generate_html_report(args.ckpt_path, str(benchmark_root), class_results, cap_results,
                         seg_results, args.seg_percentiles, args.mrl_dims, output_path)


if __name__ == "__main__":
    main()
