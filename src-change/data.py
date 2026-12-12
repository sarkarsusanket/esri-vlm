"""Data loading for data-change-v2 (before/after tile pairs + change captions).

Per pair (row ``i`` of ``captions/captions_{split}.jsonl``):

  * DINOv2-ViT-L/14 features (257 = CLS + 256 patches, 1024-dim, fp16) of the before and
    after tile from the ``image-l/`` shard store (built by ``precompute_dino_l.py``);
  * the Qwen EOS state of the change caption (1024-dim, fp16) from
    ``emb/{split}_caption.npy``.

Row ``i`` of every store is the ``i``-th row of the split jsonl (verified against the
existing ViT-S ``emb/`` store), so samples are pure index reads off mmap -- no per-file
opens, no manifest.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import lightning.pytorch as pl


class ChangeIndex:
    def __init__(self, data_dir: str, image_l_dir: str, splits: Tuple[str, ...] = ("train", "val")):
        self.root = Path(data_dir)
        self.image_l = Path(image_l_dir)
        meta_p = self.image_l / "meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"{meta_p} not found -- run precompute_dino_l.py first")
        with open(meta_p, encoding="utf-8") as f:
            self.meta = json.load(f)
        self.shard_size = int(self.meta["shard_size"])
        self.n_tokens = int(self.meta["n_tokens"])
        self.dim = int(self.meta["dim"])
        self.splits = list(splits)

        self.n: Dict[str, int] = {}
        self._shards: Dict[Tuple[str, str, int], np.ndarray] = {}
        self._caps: Dict[str, np.ndarray] = {}
        emb_dir = self.root / "emb"
        for s in self.splits:
            if s not in self.meta.get("splits", {}):
                raise ValueError(f"split {s!r} not in {meta_p} (have {list(self.meta.get('splits', {}))})")
            n = int(self.meta["splits"][s])
            cap = np.load(emb_dir / f"{s}_caption.npy", mmap_mode="r")
            if cap.ndim != 2 or cap.shape[0] < n or cap.shape[1] != self.dim:
                raise ValueError(f"emb/{s}_caption.npy has shape {cap.shape}, "
                                 f"expected at least ({n}, {self.dim})")
            self.n[s] = n
            self._caps[s] = cap
        print(f"[ChangeIndex] splits: {{{', '.join(f'{s}: {self.n[s]:,}' for s in self.splits)}}} "
              f"(dim={self.dim}, tokens={self.n_tokens}, shard_size={self.shard_size:,})")

    def _shard(self, split: str, frame: str, sid: int) -> np.ndarray:
        key = (split, frame, sid)
        arr = self._shards.get(key)
        if arr is None:
            arr = self._shards[key] = np.load(
                self.image_l / f"{split}_{frame}" / f"shard_{sid:04d}.npy", mmap_mode="r")
        return arr

    def frame(self, split: str, frame: str, i: int) -> np.ndarray:
        """(257, 1024) fp16 DINOv2-L tokens (CLS + 256 patches) for pair ``i`` of ``split``."""
        sid, row = divmod(i, self.shard_size)
        return np.array(self._shard(split, frame, sid)[row], dtype=np.float16)

    def caption(self, split: str, i: int) -> np.ndarray:
        """(1024,) fp16 Qwen EOS state of the change caption of pair ``i``."""
        return np.asarray(self._caps[split][i], dtype=np.float16)


class ChangeDataset(Dataset):
    def __init__(self, index: ChangeIndex, split: str, indices: Optional[np.ndarray] = None):
        self.index = index
        self.split = split
        self.indices = indices if indices is not None else np.arange(index.n[split])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Dict:
        # a corrupt/missing row must not kill the epoch: probe nearby rows (deterministic)
        n = len(self.indices)
        for attempt in range(min(n, 32)):
            rj = int(self.indices[(i + attempt) % n])
            try:
                return {
                    "before": self.index.frame(self.split, "before", rj),   # (257, 1024) f16
                    "after": self.index.frame(self.split, "after", rj),     # (257, 1024) f16
                    "caption": self.index.caption(self.split, rj),          # (1024,)   f16
                }
            except Exception:
                continue
        raise RuntimeError(f"no readable sample near index {i} in {self.split!r}")


class ChangeCollator:
    """Stacks a list of samples into one batch (tensors only).

    Batch layout::

        before   (B, 257, 1024)
        after    (B, 257, 1024)
        caption  (B, 1024)
    """

    def __call__(self, samples: List[Dict]) -> Dict:
        return {
            "before": torch.from_numpy(np.stack([s["before"] for s in samples])),
            "after": torch.from_numpy(np.stack([s["after"] for s in samples])),
            "caption": torch.from_numpy(np.stack([s["caption"] for s in samples])),
        }


class ChangeDataModule(pl.LightningDataModule):
    """train/val from the explicit data-change-v2 splits (``splits[0]``/``splits[1]``)."""

    def __init__(self, data_dir: str, image_l_dir: str,
                 splits: Union[str, List[str]] = "train,val",
                 batch_size: int = 1024, num_workers: int = 8):
        super().__init__()
        self.save_hyperparameters()
        if isinstance(splits, str):
            splits = [s.strip() for s in splits.split(",") if s.strip()]
        self.splits = list(splits)
        self.index: Optional[ChangeIndex] = None
        self.train_dataset = None
        self.val_dataset = None
        self.collator = None

    def setup(self, stage: str = "fit") -> None:
        if self.index is not None:
            return
        self.index = ChangeIndex(self.hparams.data_dir, self.hparams.image_l_dir,
                                 splits=tuple(self.splits))
        self.collator = ChangeCollator()
        self.train_dataset = ChangeDataset(self.index, self.splits[0])
        self.val_dataset = (ChangeDataset(self.index, self.splits[1])
                            if len(self.splits) > 1 else self.train_dataset)

    def train_dataloader(self) -> DataLoader:
        h = self.hparams
        return DataLoader(self.train_dataset, batch_size=h.batch_size, num_workers=h.num_workers,
                          shuffle=True, pin_memory=True, drop_last=True, collate_fn=self.collator,
                          persistent_workers=h.num_workers > 0)

    def val_dataloader(self) -> DataLoader:
        h = self.hparams
        # validation runs once per epoch; keep its worker pool small so it doesn't sit in RAM
        # alongside the train workers for the whole epoch (persistent_workers keeps them alive)
        val_workers = min(h.num_workers, 4)
        return DataLoader(self.val_dataset, batch_size=h.batch_size, num_workers=val_workers,
                          shuffle=False, pin_memory=True, collate_fn=self.collator,
                          persistent_workers=val_workers > 0)
