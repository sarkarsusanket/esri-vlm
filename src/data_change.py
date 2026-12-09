"""Data loading for the spatio-temporal change model.

Each split is three memory-mapped fp16 arrays produced once by
`preprocess/precompute_change.py`, with row i lining up with row i of
`captions_{split}.jsonl`:

    <emb_dir>/<split>_before.npy   (N, 1 + P, 384)  DINOv2 vit-s14 [CLS + patches] @ 224
    <emb_dir>/<split>_after.npy    (N, 1 + P, 384)
    <emb_dir>/<split>_caption.npy  (N, 1024)        Qwen3-Embedding-0.6B EOS state

Both backbones are frozen, so these features are constants of the training run:
no decoding, tokenising or backbone work inside the training loop.
"""

from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import lightning.pytorch as pl

KEYS = ("before", "after", "caption")


class ChangePairDataset(Dataset):
    def __init__(self, emb_dir: Union[str, Path], split: str):
        self.emb_dir = Path(emb_dir)
        self.before = np.load(self.emb_dir / f"{split}_before.npy", mmap_mode="r")
        self.after = np.load(self.emb_dir / f"{split}_after.npy", mmap_mode="r")
        self.caption = np.load(self.emb_dir / f"{split}_caption.npy", mmap_mode="r")
        n = int(self.before.shape[0])
        if self.after.shape[0] != n or self.caption.shape[0] != n:
            raise ValueError(f"{self.emb_dir}/{split}: row count mismatch "
                             f"({self.before.shape[0]}/{self.after.shape[0]}/{self.caption.shape[0]})")

    def __len__(self) -> int:
        return int(self.before.shape[0])

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {
            "before": torch.from_numpy(np.asarray(self.before[i])),
            "after": torch.from_numpy(np.asarray(self.after[i])),
            "caption": torch.from_numpy(np.asarray(self.caption[i])),
        }


def change_collate(samples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    return {k: torch.stack([s[k] for s in samples]) for k in KEYS}


class ChangeDataModule(pl.LightningDataModule):
    def __init__(self, emb_dir: str, batch_size: int = 512, num_workers: int = 8):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage: str = "fit") -> None:
        if getattr(self, "train_dataset", None) is None:
            self.train_dataset = ChangePairDataset(self.hparams.emb_dir, "train")
        if getattr(self, "val_dataset", None) is None:
            self.val_dataset = ChangePairDataset(self.hparams.emb_dir, "val")

    def _loader(self, ds: ChangePairDataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            shuffle=shuffle,
            pin_memory=True,
            drop_last=shuffle,
            collate_fn=change_collate,
            persistent_workers=self.hparams.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset, shuffle=False)
