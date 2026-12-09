"""Simplified two-tower CLIP.

Both backbones are frozen and precomputed, so no backbone weights are loaded:

  * image  : DINOv2-ViT-L/14 features (CLS + 256 patches, 1024-dim) from ``image-l/`` shards
  * text   : Qwen3-Embedding-0.6B EOS states (1024-dim) from the caption ``.npy`` files and the
             ``keyword_eos/`` lookup

Only the two trainable projection heads (1024 -> ``embed_dim``) and the SigLIP scale / bias are
learned. Everything is L2-normalised, so a dot product is a cosine similarity.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class CLIP(nn.Module):
    def __init__(self, in_dim: int = 1024, embed_dim: int = 1024):
        super().__init__()
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.image_proj = nn.Linear(in_dim, embed_dim)
        self.text_proj = nn.Linear(in_dim, embed_dim)
        # SigLIP init: scale = log(10), learnable bias = -10
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))

    # ------------------------------------------------------------------ encoding
    def encode_image(self, dino: torch.Tensor):
        """dino (B, 1 + P, in_dim) -> (cls (B, D), patches (B, P, D)), both L2-normalised."""
        cls = F.normalize(self.image_proj(dino[:, 0]), dim=-1)
        patches = F.normalize(self.image_proj(dino[:, 1:]), dim=-1)
        return cls, patches

    def encode_text(self, emb: torch.Tensor) -> torch.Tensor:
        """emb (N, in_dim) precomputed EOS states -> (N, D) L2-normalised."""
        return F.normalize(self.text_proj(emb), dim=-1)

    # -------------------------------------------------------------------- logits
    def logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """SigLIP logits for L2-normalised ``a`` (rows) and ``b`` (columns): (R, C)."""
        return self.logit_scale.exp() * (a @ b.t()) + self.logit_bias
