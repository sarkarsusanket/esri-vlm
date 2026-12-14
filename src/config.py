"""Training configuration for full CLIP fine-tuning on datav0.

Every loss component is independent and can be switched off:

* ``global`` - CLIP-style in-batch contrastive loss (global image embedding vs.
               the true dense caption).
* ``cf``     - margin (hinge) loss: sim(img, true dense) must exceed
               sim(img, counterfactual dense) by at least ``margin_cf``.
* ``mask``   - patch-level margin loss: for every object mask, the mean masked
               patch must be closer to the object's text than the mean
               unmasked patch (plus an optional direct alignment term,
               ``mask_align_weight``).

Set a weight to 0 (or the ``use_*`` flag to False) to disable a component.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple


@dataclass
class TrainConfig:
    # ----------------------------- data -----------------------------
    data_root: str = "/data/ssarkar/vlm/datav0"
    blocks: Optional[List[str]] = None      # train blocks; None = all blocks (minus val block)
    val_block: Optional[str] = "block_11"   # None = no validation
    batch_size: int = 128                   # per GPU
    num_workers: int = 8
    image_size: int = 224                   # ViT-L/14 @224 -> 16x16 patch grid
    caption_max_tokens: int = 77            # CLIP context length (BOS/EOS included)
    row_group_cache: int = 8                # per-worker LRU size (parquet row groups)

    # ----------------------------- model ----------------------------
    model_name: str = "openai/clip-vit-large-patch14"
    freeze_vision: bool = False
    freeze_text: bool = False

    # ----------------------- loss toggles + weights -----------------
    use_global: bool = True
    w_global: float = 1.0
    use_cf: bool = False
    w_cf: float = 0.5
    margin_cf: float = 0.2
    use_mask: bool = False
    w_mask: float = 0.5
    margin_mask: float = 0.2
    mask_align_weight: float = 1.0          # direct fg-patch <-> object-text alignment (0 = pure hinge)

    # ----------------------------- training -------------------------
    lr: float = 2e-5
    weight_decay: float = 0.0
    betas: Tuple[float, float] = (0.9, 0.98)
    epochs: int = 10
    max_steps: int = 0                      # >0 overrides epochs
    warmup_steps: int = 300
    min_lr_frac: float = 0.1                # cosine decay floor (lr * min_lr_frac)
    grad_accum: int = 1
    grad_clip: float = 1.0
    seed: int = 42

    # -------------------------- logging / ckpts ---------------------
    out: str = "runs/clip-finetune"
    log_every: int = 10
    save_every_steps: int = 1000               # 0 = save at epoch end only
    keep_last_n: int = 1
    val_every_steps: int = 1000
    val_samples: int = 2048
    resume: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)
