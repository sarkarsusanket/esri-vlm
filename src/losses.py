"""Loss components for CLIP fine-tuning (each independently switchable).

* ``GlobalContrastiveLoss`` - CLIP-style in-batch contrastive loss between the
  global image embedding and the true dense caption (learnable logit scale).
* ``CFMarginLoss`` - hinge margin: the true dense caption must beat the
  counterfactual (cf) dense caption by at least ``margin``.
* ``MaskPatchLoss`` - patch-level hinge: for each object mask, the mean masked
  patch must be closer to the object's text than the mean unmasked patch by
  ``margin``; plus an optional direct alignment of the masked region to the
  object text (``align_weight``).

``TotalLoss`` sums the enabled components with their configured weights and
returns per-component values for logging.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalContrastiveLoss(nn.Module):
    """In-batch image<->text contrastive loss (symmetric cross-entropy)."""

    def __init__(self, logit_scale: nn.Parameter):
        super().__init__()
        self.logit_scale = logit_scale

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        B = img.size(0)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (img @ txt.t())
        labels = torch.arange(B, device=img.device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_i2t + loss_t2i)


class CFMarginLoss(nn.Module):
    """Hinge margin between the true and the counterfactual dense caption.

    L = mean( relu( margin + sim(img, cf) - sim(img, dense) ) )
    """

    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = float(margin)

    def forward(self, img: torch.Tensor, dense: torch.Tensor, cf: torch.Tensor) -> torch.Tensor:
        s_dense = (img * dense).sum(-1)
        s_cf = (img * cf).sum(-1)
        return F.relu(self.margin + s_cf - s_dense).mean()


class MaskPatchLoss(nn.Module):
    """Patch-level margin loss over object masks.

    For every (image, object) pair with a non-empty mask:
        hinge  = relu( margin + cos(bg, text) - cos(fg, text) )
        align  = align_weight * (1 - cos(fg, text))
    where fg/bg are the mean masked/unmasked patch embeddings (re-normalised)
    and text is the object-name embedding. Padded (empty-mask) entries are
    masked out of the mean.
    """

    def __init__(self, margin: float = 0.2, align_weight: float = 1.0):
        super().__init__()
        self.margin = float(margin)
        self.align_weight = float(align_weight)

    def forward(
        self,
        patches: torch.Tensor,          # (B, P, D) normalised
        masks: torch.Tensor,            # (B, N, g, g) in [0, 1]
        obj_emb: torch.Tensor,          # (B, N, D) normalised
        has_mask: torch.Tensor,         # (B,) bool
    ) -> torch.Tensor:
        B, P, D = patches.shape
        N = masks.size(1)
        if N == 0 or not has_mask.any():
            return patches.new_zeros(())

        m = masks.reshape(B, N, P)                                   # (B, N, P)
        valid = has_mask[:, None] & (m.sum(-1) > 0)                  # (B, N)
        valid = valid.to(m.dtype)

        count_fg = m.sum(-1).clamp(min=1.0)                          # (B, N)
        count_bg = (P - m.sum(-1)).clamp(min=1.0)                    # (B, N)

        fg = torch.einsum("bnp,bpd->bnd", m / count_fg.unsqueeze(-1), patches)
        bg = torch.einsum("bnp,bpd->bnd", (1.0 - m) / count_bg.unsqueeze(-1), patches)
        fg = F.normalize(fg, dim=-1)
        bg = F.normalize(bg, dim=-1)

        cos_fg = (fg * obj_emb).sum(-1)                              # (B, N)
        cos_bg = (bg * obj_emb).sum(-1)

        hinge = F.relu(self.margin + cos_bg - cos_fg)
        align = self.align_weight * (1.0 - cos_fg)
        return ((hinge + align) * valid).sum() / valid.sum().clamp(min=1.0)


class TotalLoss(nn.Module):
    """Weighted sum of the enabled components; returns (total, per-component dict)."""

    def __init__(self, cfg, logit_scale: nn.Parameter):
        super().__init__()
        self.cfg = cfg
        self.global_loss: Optional[GlobalContrastiveLoss] = (
            GlobalContrastiveLoss(logit_scale) if cfg.use_global else None
        )
        self.cf_loss: Optional[CFMarginLoss] = CFMarginLoss(cfg.margin_cf) if cfg.use_cf else None
        self.mask_loss: Optional[MaskPatchLoss] = (
            MaskPatchLoss(cfg.margin_mask, cfg.mask_align_weight) if cfg.use_mask else None
        )

    def forward(
        self,
        img: torch.Tensor,
        patches: torch.Tensor,
        txt: torch.Tensor,
        cf_txt: torch.Tensor,
        masks: torch.Tensor,
        obj_emb: torch.Tensor,
        has_mask: torch.Tensor,
    ):
        parts: Dict[str, torch.Tensor] = {}
        total = torch.zeros((), device=img.device)

        if self.global_loss is not None:
            parts["global"] = self.global_loss(img, txt)
            total = total + self.cfg.w_global * parts["global"]
        if self.cf_loss is not None:
            parts["cf"] = self.cf_loss(img, txt, cf_txt)
            total = total + self.cfg.w_cf * parts["cf"]
        if self.mask_loss is not None:
            parts["mask"] = self.mask_loss(patches, masks, obj_emb, has_mask)
            total = total + self.cfg.w_mask * parts["mask"]

        return total, parts
