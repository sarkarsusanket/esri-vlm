"""Spatio-temporal change model built on the stage-1 esri-vlm checkpoint.

    before.png / after.png
        |  DINOv2 ViT-L/14 (frozen; precomputed [CLS + 256 patches] tokens, 1024-dim)
        v
    per-frame tokens, (1 + P) x 1024
        |  stage-1 image head (frozen by default): in-projection 1024 -> D + the
        |  2-layer transformer over CLS + 256 patches
        v
    per-frame tokens in the shared D-dim space
        |  SpatioTemporalEncoder: a 4-layer transformer with 3D rotary
        |  embeddings over (t, h, w). Every patch of every frame attends
        |  jointly to every other (any location in one frame can interact
        |  with any location in another); a learnable query token pools it.
        v
    pair embedding (D-dim)
        ^
        |  one global SigLIP contrastive loss
        v
    caption embedding (D-dim; Qwen EOS state through the stage-1 text head)

Trainability (``ChangeCLIP(freeze_base=...)``):

* ``freeze_base=True``  (the default recipe): every parameter of the base
  checkpoint stays frozen -- the 2-layer image transformer, the Qwen text MLP,
  both in-projections and the SigLIP scale/bias -- and only the
  SpatioTemporalEncoder trains.
* ``freeze_base=False`` (alternative recipe): the base heads stay trainable
  as well, so the run continues pretraining the VLM on the change data while
  the spatio-temporal encoder is trained on top of the vision head.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def _base_clip_cls():
    """Import the stage-1 CLIP from ``../src/model.py`` under a private module name.

    This file is itself named ``model`` (and imported as such), so a plain
    ``from model import CLIP`` would import this module instead of the base one.
    """
    p = Path(__file__).resolve().parent.parent / "src" / "model.py"
    spec = importlib.util.spec_from_file_location("esri_vlm_base_model", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CLIP


CLIP = _base_clip_cls()


def rope_pairs(head_dim: int) -> Tuple[int, int, int]:
    """Split the head's dim-pairs across the (t, h, w) axes.

    1/4 of the pairs go to time, the rest are split evenly between height and
    width. For head_dim=32: (4, 6, 6) pairs = (8, 12, 12) dims.
    """
    total = head_dim // 2
    t = total // 4
    rem = total - t
    h = rem // 2
    return t, h, rem - h


class RoPE3D(nn.Module):
    """3D rotary embeddings for (time, height, width) token coordinates.

    The head dim is split into three contiguous even-sized slices (t, h, w);
    inside each slice the dims form standard RoPE pairs. RoPE encodes
    *relative* coordinates, so the attention between two tokens depends on
    their offset (Δt, Δh, Δw): the same (h, w) location in the two frames
    differs only in Δt, which is exactly the cross-frame comparison the
    spatio-temporal encoder needs.
    """

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.pairs = rope_pairs(head_dim)
        assert sum(2 * m for m in self.pairs) == head_dim
        freqs = [theta ** (-2.0 * torch.arange(m, dtype=torch.float32) / max(m, 1))
                 for m in self.pairs]
        for name, f in zip(("freq_t", "freq_h", "freq_w"), freqs):
            self.register_buffer(name, f)

    @staticmethod
    def _slice(x: torch.Tensor, pos: torch.Tensor, freqs: torch.Tensor, offset: int) -> torch.Tensor:
        """Apply 2D RoPE to one axis slice of x using the per-token positions ``pos`` (L,)."""
        m = freqs.numel()
        ang = pos.to(torch.float32)[:, None] * freqs[None, :]            # (L, m)
        cos, sin = ang.cos(), ang.sin()
        x_s = x[..., offset:offset + 2 * m]
        x1 = x_s[..., 0::2].to(torch.float32)                            # (B, H, L, m)
        x2 = x_s[..., 1::2].to(torch.float32)
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.reshape(x_s.shape).to(x.dtype)

    def apply(self, q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotate q, k (B, H, L, head_dim) by the 3D positions pos (L, 3) = (t, h, w)."""
        out_q, out_k = q.clone(), k.clone()
        off = 0
        for freqs, axis in zip((self.freq_t, self.freq_h, self.freq_w), (0, 1, 2)):
            n = freqs.numel()
            out_q[..., off:off + 2 * n] = self._slice(q, pos[:, axis], freqs, off)
            out_k[..., off:off + 2 * n] = self._slice(k, pos[:, axis], freqs, off)
            off += 2 * n
        return out_q, out_k


class SpatioTemporalBlock(nn.Module):
    """Pre-LN transformer block with 3D-RoPE self-attention over all frames' tokens."""

    def __init__(self, dim: int, n_heads: int, ff_dim: int, dropout: float, theta: float):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"st_num_heads={n_heads} must divide dim={dim}")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim))
        self.rope = RoPE3D(self.head_dim, theta=theta)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.rope.apply(q, k, pos)
        out = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(out.transpose(1, 2).reshape(B, L, D))
        return x + self.ff(self.ln2(x))


class SpatioTemporalEncoder(nn.Module):
    """4-layer spatio-temporal transformer over the patch tokens of all frames.

    Input:  (B, T, 1 + P, D) -- per-frame [CLS + patches] from the shared frozen ViT.
    Output: (B, D) -- a learnable query token that attended to every location of
           every frame, i.e. the spatio-temporal summary of the pair.

    Token order: [CLS_0, patches_0, CLS_1, patches_1, ..., query] with 3D
    positions (t, h, w): frame index t in {0, 1}, patch grid coords (h, w) in
    [0, G)^2, CLS at the grid centre, and the query at its own *learnable*
    position (initialised to the time midpoint and grid centre).
    """

    def __init__(self, dim: int = 256, num_layers: int = 4, n_heads: int = 8,
                 ff_dim: int = 0, dropout: float = 0.0, theta: float = 10000.0,
                 n_tokens: int = 257):
        super().__init__()
        if ff_dim <= 0:
            ff_dim = 4 * dim
        self.dim = dim
        self.num_layers = num_layers
        self.blocks = nn.ModuleList(
            [SpatioTemporalBlock(dim, n_heads, ff_dim, dropout, theta) for _ in range(num_layers)])
        self.ln_final = nn.LayerNorm(dim)
        self.query = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.query, std=0.02)
        # learnable (t, h, w) coordinate of the pooling query (grid centre, time midpoint)
        P = n_tokens - 1
        G = int(math.isqrt(P))
        if G * G != P:
            raise ValueError(f"expected a square patch grid, got P={P}")
        center = (G - 1) / 2.0
        self.query_pos = nn.Parameter(torch.tensor([0.5, center, center], dtype=torch.float32))
        self._pos_cache: Dict[tuple, torch.Tensor] = {}

    def _static_positions(self, T: int, G: int, device: torch.device) -> torch.Tensor:
        """(T * (1 + G^2), 3) frame-token positions (query appended separately, so its
        learnable coordinate stays in the autograd graph)."""
        key = (T, G, device)
        pos = self._pos_cache.get(key)
        if pos is None:
            hs, ws = torch.meshgrid(torch.arange(G), torch.arange(G), indexing="ij")
            parts = []
            for t in range(T):
                p = torch.zeros(1 + G * G, 3, dtype=torch.float32, device=device)
                p[0, 0] = t
                p[0, 1] = p[0, 2] = (G - 1) / 2.0          # CLS: centre of the grid
                p[1:, 0] = t
                p[1:, 1] = hs.reshape(-1).to(device)
                p[1:, 2] = ws.reshape(-1).to(device)
                parts.append(p)
            pos = torch.cat(parts, dim=0)
            self._pos_cache[key] = pos
        return pos

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        B, T, Lf, D = seq.shape
        P = Lf - 1
        G = int(math.isqrt(P))
        if G * G != P:
            raise ValueError(f"expected a square patch grid, got P={P}")
        x = torch.cat([
            seq.reshape(B, T * Lf, D),
            self.query.unsqueeze(0).unsqueeze(0).expand(B, 1, D),
        ], dim=1)
        pos = torch.cat([self._static_positions(T, G, x.device),
                         self.query_pos.to(x.device).reshape(1, 3)], dim=0)
        for block in self.blocks:
            x = block(x, pos)
        return self.ln_final(x)[:, -1]


class ChangeCLIP(nn.Module):
    """Stage-1 CLIP base (frozen by default) + trainable spatio-temporal encoder.

    ``base`` is the stage-1 precomputed-features CLIP (``src/model.py``; the DINOv2 and
    Qwen backbones are precomputed and never loaded -- only the heads and the SigLIP
    scale/bias are parameters). The pair embedding comes from the spatio-temporal
    encoder over the per-frame CLS + patch tokens, the caption embedding from the
    text head; both live in the base's shared ``embed_dim`` space, so the base
    model's SigLIP head (scale/bias) applies unchanged.

    ``freeze_base`` selects the recipe:
      * True  -> every base parameter is frozen (the 2-layer image transformer,
                 the Qwen text MLP, the in-projections and the SigLIP scalars);
      * False -> the base heads stay trainable too, continuing pretraining the
                 VLM on the change data with the spatio-temporal encoder on top.
    """

    def __init__(self, base: CLIP, num_layers: int = 4, n_heads: int = 8,
                 ff_dim: int = 0, dropout: float = 0.0, theta: float = 10000.0,
                 freeze_base: bool = True):
        super().__init__()
        if not isinstance(base, CLIP):
            raise TypeError(f"base must be the stage-1 CLIP, got {type(base)!r}")
        self.base = base
        self.freeze_base = bool(freeze_base)
        if self.freeze_base:
            for p in base.parameters():
                p.requires_grad_(False)
        dim = int(base.embed_dim)
        self.st = SpatioTemporalEncoder(dim, num_layers, n_heads, ff_dim, dropout, theta,
                                       n_tokens=int(base.image_head.num_tokens))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_base:
            self.base.eval()
        return self

    # ------------------------------------------------------------------ encoding
    def _frame_seq(self, emb: torch.Tensor) -> torch.Tensor:
        """(B, 1 + P, in_dim) raw DINOv2 tokens -> (B, 1 + P, dim) via the (frozen) head."""
        cls, patches = self.base.encode_image(emb)
        return torch.cat([cls.unsqueeze(1), patches], dim=1)

    def encode_pair(self, before_emb: torch.Tensor, after_emb: torch.Tensor) -> torch.Tensor:
        seq = torch.stack([self._frame_seq(before_emb), self._frame_seq(after_emb)], dim=1)
        return self.st(seq)

    def encode_caption(self, caption_emb: torch.Tensor) -> torch.Tensor:
        return self.base.encode_text(caption_emb)

    # -------------------------------------------------------------------- forward
    def forward(self, before_emb: torch.Tensor, after_emb: torch.Tensor,
                caption_emb: torch.Tensor):
        img = F.normalize(self.encode_pair(before_emb, after_emb), dim=-1)
        txt = F.normalize(self.encode_caption(caption_emb), dim=-1)
        return self.base.logits(img, txt), img, txt

    # ------------------------------------------------------------------ helpers
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
