"""The three training objectives (all embeddings are L2-normalised).

1. ``multi_positive_siglip`` - pairwise sigmoid contrastive with any positive set per row.
   Used for BOTH the global objective (``pos = eye(B)``) and the mask objective
   (``pos[r, m] = (region r's keyword == keyword m)``). A row/column may have several positives
   (the same keyword is a positive for every image that carries it - never a false negative).

2. ``counterfactual_margin`` - a plain hinge margin: pull the whole dense paragraph (positive)
   above the whole counterfactual paragraph (negative) for the same image by ``margin``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _zero(ref: torch.Tensor) -> torch.Tensor:
    # keep the autograd graph (and DDP) alive when a group is empty in this batch
    return ref.sum() * 0.0


def multi_positive_siglip(logits: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """``-sum log sigmoid(y_ij z_ij) / (#positives)`` with y = +1 on positives, -1 elsewhere.

    ``logits`` (R, C), ``pos`` (R, C) bool. Reduces exactly to standard SigLIP when
    ``pos = eye(R)`` (C == R). Normalised by the number of positive pairs so objectives with
    different positive/negative ratios stay on the same scale.
    """
    logits = logits.float()  # accurate fp32 reduction even under bf16 autocast
    y = pos.to(logits.dtype) * 2.0 - 1.0
    return -F.logsigmoid(y * logits).sum() / pos.sum().clamp_min(1)


def counterfactual_margin(img: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor,
                          margin: float, valid: torch.Tensor | None = None) -> torch.Tensor:
    """``mean relu(margin - (s(img, pos) - s(img, neg)))`` over the rows that have both.

    ``img``/``pos``/``neg`` are (B, D) L2-normalised, so the dot products are cosines. Rows
    without a counterfactual are masked out by ``valid`` (B,) bool.
    """
    img, pos, neg = img.float(), pos.float(), neg.float()
    if valid is None:
        valid = torch.ones(img.shape[0], dtype=torch.bool, device=img.device)
    if not bool(valid.any()):
        return _zero(img)
    s_pos = (img[valid] * pos[valid]).sum(-1)
    s_neg = (img[valid] * neg[valid]).sum(-1)
    return F.relu(margin - (s_pos - s_neg)).mean()
