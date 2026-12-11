"""Simplified two-tower CLIP with MRL-friendly heads.

Both backbones are frozen and precomputed, so no backbone weights are loaded:

  * image  : DINOv2-ViT-L/14 features (CLS + 256 patches, ``in_dim``) from ``image-l/`` shards
  * text   : Qwen3-Embedding-0.6B EOS states (``in_dim``) from the caption ``.npy`` files and the
             ``keyword_eos/`` lookup

Trainable heads (the only learned parameters besides the SigLIP scale / bias):

  * a small input projection per tower mapping ``in_dim -> embed_dim`` (so ``in_dim`` need not equal
    ``embed_dim``);
  * image  : a 2-layer transformer (pre-norm self-attention + FFN) over the CLS + 256 patch tokens,
             with learnable position embeddings. CLS is token 0, patches are tokens 1..256.
  * text   : a 2-layer residual MLP over the projected EOS state: ``x -> x + Linear2(GELU(Linear1(x)))``

Everything is L2-normalised, so a dot product is a cosine similarity. The output vectors are
Matryoshka-friendly: any prefix of the ``embed_dim`` vector is a valid (re-normalised) embedding.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class TextMLP(nn.Module):
    """Two-layer MLP with a residual skip around the whole block.

    ``x (N, D) -> (N, D)``  :  ``x + fc2(gelu(fc1(x)))``. The residual keeps the signal on the
    identity path so training starts near pass-through and stays stable.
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

    ``x (B, T, D) -> (B, T, D)`` where ``T = 1 (CLS) + P (patches)``. Each layer has its own
    residual skip (built into ``nn.TransformerEncoderLayer``), and a learnable position embedding
    is added to the raw patch/CLS features before the stack.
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


class CLIP(nn.Module):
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
        # small input projections: in_dim -> embed_dim (lets in_dim differ from embed_dim)
        self.img_in_proj = nn.Linear(in_dim, embed_dim)
        self.text_in_proj = nn.Linear(in_dim, embed_dim)
        # residual heads operate in the shared ``embed_dim`` space
        self.image_head = ImageTransformer(embed_dim, img_nhead, img_layers, img_ff, img_tokens)
        self.text_head = TextMLP(embed_dim, text_hidden)
        # SigLIP init: scale = log(10), learnable bias = -10
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))

    # ------------------------------------------------------------------ encoding
    def encode_image(self, dino: torch.Tensor):
        """dino (B, 1 + P, in_dim) -> (cls (B, D), patches (B, P, D)), both L2-normalised."""
        dino = self.img_in_proj(dino)                 # (B, 1 + P, D)
        out = self.image_head(dino)                   # (B, 1 + P, D)
        cls = F.normalize(out[:, 0], dim=-1)
        patches = F.normalize(out[:, 1:], dim=-1)
        return cls, patches

    def encode_text(self, emb: torch.Tensor) -> torch.Tensor:
        """emb (N, in_dim) precomputed EOS states -> (N, D) L2-normalised."""
        emb = self.text_in_proj(emb)                  # (N, D)
        return F.normalize(self.text_head(emb), dim=-1)

    # -------------------------------------------------------------------- logits
    def logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """SigLIP logits for L2-normalised ``a`` (rows) and ``b`` (columns): (R, C)."""
        return self.logit_scale.exp() * (a @ b.t()) + self.logit_bias
