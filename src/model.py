"""Full-fine-tuning wrapper around HuggingFace CLIP (openai/clip-vit-large-patch14).

Exposes:
  * ``images(pixels)`` -> (cls (B,D), patches (B,256,D)), both L2-normalised
  * ``text(ids)``      -> (B,D) L2-normalised (pooled at the last non-pad token,
                          i.e. the EOS that the CLIP tokenizer appends)
  * ``logit_scale``    - the learnable log-scale parameter (used by the global loss)

The whole model (both towers + projections + logit_scale) is trainable;
``freeze_vision`` / ``freeze_text`` ablation switches are available.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel as HFCLIPModel


class CLIP(nn.Module):
    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        freeze_vision: bool = False,
        freeze_text: bool = False,
    ):
        super().__init__()
        self.model = HFCLIPModel.from_pretrained(model_name)
        cfg = self.model.config
        self.embed_dim = int(cfg.projection_dim)
        vision = getattr(cfg, "vision_config", cfg)
        self.patch_grid = int(vision.image_size // vision.patch_size)    # 16 for ViT-L/14 @224
        self.num_patches = self.patch_grid ** 2                          # 256

        if freeze_vision:
            for p in list(self.model.vision_model.parameters()) + list(self.model.visual_projection.parameters()):
                p.requires_grad_(False)
        if freeze_text:
            for p in list(self.model.text_model.parameters()) + list(self.model.text_projection.parameters()):
                p.requires_grad_(False)

    # ------------------------------------------------------------------
    @property
    def logit_scale(self) -> nn.Parameter:
        return self.model.logit_scale

    def images(self, pixels: torch.Tensor):
        """(B,3,H,W) pixels -> (cls (B,D), patches (B,P,D)), both L2-normalised.

        CLS follows the canonical CLIP path (post_layernorm -> visual_projection);
        patch tokens get the same treatment so the whole token stream lives in the
        shared embedding space.
        """
        v = self.model.vision_model(pixel_values=pixels).last_hidden_state    # (B, 1+P, hidden)
        v = self.model.vision_model.post_layernorm(v)                         # final norm (all tokens)
        v = self.model.visual_projection(v)                                   # (B, 1+P, D)
        cls = F.normalize(v[:, 0], dim=-1)
        patches = F.normalize(v[:, 1:], dim=-1)
        return cls, patches

    def text(self, input_ids: torch.Tensor) -> torch.Tensor:
        """(B, L) or (B, N, L) token ids -> (..., D) L2-normalised embeddings (EOS-pooled)."""
        leading = input_ids.shape[:-1]
        flat = input_ids.reshape(-1, input_ids.shape[-1])
        h = self.model.text_model(input_ids=flat).last_hidden_state       # (M, L, D)
        last = (flat != 0).sum(dim=1) - 1                                # last non-pad pos
        emb = h[torch.arange(h.size(0), device=h.device), last]
        emb = F.normalize(self.model.text_projection(emb), dim=-1)       # (M, D)
        if leading:
            emb = emb.reshape(*leading, -1)
        return emb

    # ------------------------------------------------------------------
    def param_groups(self, weight_decay: float):
        """AdamW parameter groups: 2-D weights decay, 1-D (bias/norm) + logit_scale don't."""
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith("logit_scale"):
                no_decay.append(p)
            else:
                decay.append(p)
        if not decay:
            raise RuntimeError("no trainable parameters (freeze flags?)")
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
