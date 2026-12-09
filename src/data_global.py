"""sft2-global data module for the esri-vlm GLOBAL image<->caption fine-tune.

Feeds precomputed (image CLS, caption EOS) into batches shaped for the global objective of
``CLIPLightningModule.calculate_losses``:

    image_emb       (B, 384)   DINOv2 ViT-S/14 CLS token (precomputed; stage-1 image format)
    global_emb      (B, 1024)  Qwen3-Embedding-0.6B EOS state of the caption (precomputed)
    global_cap_id   (B,) int64 caption-group id: samples sharing a caption share an id

With ``w_global=1.0`` and every other weight 0 this yields a single in-batch SigLIP objective.
Unlike the naive diagonal-positive variant, the positive mask is built from ``global_cap_id``
so that every image is pulled to *all* captions that match its class and pushed away from the
rest. That is the correct signal for this data, where one caption (e.g. "desert") is shared by
many images: a diagonal-only mask would tell the model to match a caption and treat the identical
caption as a negative at the same time.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import lightning.pytorch as pl


class GlobalDataset(Dataset):
    def __init__(self, root: str, tag: str):
        self.cls = np.load(f"{root}/{tag}_cls_emb.npy")  # (N,384)  fp16
        self.txt = np.load(f"{root}/{tag}_txt_emb.npy")  # (N,1024) fp16
        self.N = self.cls.shape[0]

        # caption-group ids: samples with the same caption string share an integer id, so the
        # loss can build a multi-positive mask (pos[i,j] = cap_id[i] == cap_id[j]) instead of
        # the identity. The id only needs to be consistent *within* a split, not across splits.
        with open(f"{root}/{tag}_captions.json") as f:
            caps = json.load(f)
        cap2id: dict[str, int] = {}
        self.cap_ids = np.empty(self.N, dtype=np.int64)
        for i, c in enumerate(caps):
            cid = cap2id.get(c)
            if cid is None:
                cid = cap2id[c] = len(cap2id)
            self.cap_ids[i] = cid
        self.n_caps = len(cap2id)

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, i: int):
        return {
            "image_emb": torch.from_numpy(np.ascontiguousarray(self.cls[i])),
            "global_emb": torch.from_numpy(np.ascontiguousarray(self.txt[i])),
            "global_cap_id": torch.tensor(self.cap_ids[i], dtype=torch.long),
        }


def _collate(batch):
    return {
        "image_emb": torch.stack([b["image_emb"] for b in batch]),   # (B,384)
        "global_emb": torch.stack([b["global_emb"] for b in batch]),  # (B,1024)
        "global_cap_id": torch.stack([b["global_cap_id"] for b in batch]),  # (B,)
    }


class GlobalDataModule(pl.LightningDataModule):
    def __init__(self, root: str, batch_size: int = 4096, num_workers: int = 8, seed: int = 0):
        super().__init__()
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed

    def setup(self, stage: str) -> None:
        tag = "train" if stage in ("fit", "train") else "val"
        self.ds = GlobalDataset(self.root, tag)

    def _loader(self, shuffle: bool) -> DataLoader:
        return DataLoader(self.ds, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=self.num_workers, collate_fn=_collate,
                          pin_memory=True, drop_last=shuffle)

    def train_dataloader(self) -> DataLoader:
        return self._loader(shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(shuffle=False)
