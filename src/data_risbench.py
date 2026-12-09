"""RISBench data module for the esri-vlm region-CLIP fine-tune.

Feeds precomputed (image_emb, region_cov, phrase_emb) into batches shaped for the
region objective of ``CLIPLightningModule.calculate_losses``:

    image_emb   (B, 257, 384)  DINOv2 CLS+patches (precomputed, stage-1 format)
    region_cov  (B, 1, 16, 16) mask coverage on the 16x16 patch grid (1 region/image)
    region_emb  (B, 1024)      the batch's phrase EOS embeddings (in-batch text gallery)
    region_txt  (B, 1)         arange(B): each sample's phrase is its own gallery row

With ``w_region`` / ``w_region_t2i`` on and every other weight 0, this yields a
bidirectional in-batch CLIP between each masked region and its phrase (diagonal
positive, all other in-batch phrases/regions as negatives).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import lightning.pytorch as pl


class RISBenchDataset(Dataset):
    def __init__(self, root: str, tag: str):
        self.img = np.load(f"{root}/{tag}_image_emb.npy")      # (N,257,384) fp16
        self.cov = np.load(f"{root}/{tag}_region_cov.npy")      # (N,16,16)  fp32
        self.txt = np.load(f"{root}/{tag}_phrase_emb.npy")      # (N,1024)   fp16
        self.N = self.img.shape[0]

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, i: int):
        return {
            "image_emb": torch.from_numpy(np.ascontiguousarray(self.img[i])),
            "region_cov": torch.from_numpy(np.ascontiguousarray(self.cov[i])),
            "phrase_emb": torch.from_numpy(np.ascontiguousarray(self.txt[i])),
        }


def _collate(batch):
    B = len(batch)
    return {
        "image_emb": torch.stack([b["image_emb"] for b in batch]),                 # (B,257,384)
        "region_cov": torch.stack([b["region_cov"] for b in batch]).unsqueeze(1),   # (B,1,16,16)
        "region_emb": torch.stack([b["phrase_emb"] for b in batch]),                # (B,1024)
        "region_txt": torch.arange(B, dtype=torch.long).unsqueeze(1),               # (B,1)
    }


class RISBenchDataModule(pl.LightningDataModule):
    def __init__(self, root: str, batch_size: int = 1024, num_workers: int = 8,
                 seed: int = 0):
        super().__init__()
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed

    def setup(self, stage: str) -> None:
        tag = "train" if stage in ("fit", "train") else "val"
        self.ds = RISBenchDataset(self.root, tag)

    def _loader(self, shuffle: bool) -> DataLoader:
        return DataLoader(self.ds, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=self.num_workers, collate_fn=_collate,
                          pin_memory=True, drop_last=shuffle)

    def train_dataloader(self) -> DataLoader:
        return self._loader(shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(shuffle=False)
