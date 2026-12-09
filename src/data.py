"""Data loading for datav2 (simplified).

Reads, per image:
  * DINOv2-ViT-L/14 features (257 = CLS + 256 patches, 1024-dim) from the ``image-l/`` shard
    store via ``manifest.json`` (file_name -> [shard, offset]);
  * the Qwen EOS states for the summary / whole dense paragraph / whole counterfactual paragraph
    from ``caption-xx/{summary,dense_caption,cf_dense_caption}/<file>.npy``;
  * the SAM masks (``masks/mask-xx/<file>.npy``, (K, 256, 256) bool) aligned with the keywords in
    ``masks/mask-xx.csv``; each mask is downsampled to the 16x16 DINOv2 patch grid as a coverage
    fraction;
  * the keyword EOS states from the ``keyword_eos/`` lookup (used as the mask objective's text).

A record needs at least a summary embedding (global objective). Dense / counterfactual / masks are
optional per record and the collator builds the corresponding loss groups only from what is present.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import lightning.pytorch as pl

from utils.text import parse_key_elements


class KeywordEmbeddings:
    """Memory-mapped ``keyword_eos/`` lookup: keyword string -> (1024,) Qwen EOS state."""

    def __init__(self, root: Union[str, Path]):
        root = Path(root)
        with open(root / "keywords.json", encoding="utf-8") as f:
            self.keywords: List[str] = json.load(f)
        self.embeddings = np.load(root / "keywords.npy", mmap_mode="r")
        if len(self.keywords) != len(self.embeddings):
            raise ValueError(f"{root}: {len(self.keywords)} keywords but "
                             f"{len(self.embeddings)} embedding rows")
        self._set = set(self.keywords)

    def __contains__(self, kw: str) -> bool:
        return kw in self._set

    def row(self, kw: str) -> int:
        i = bisect.bisect_left(self.keywords, kw)
        if i >= len(self.keywords) or self.keywords[i] != kw:
            raise KeyError(f"keyword {kw!r} not in keyword_eos lookup")
        return i

    def matrix(self, kws: List[str]) -> np.ndarray:
        idx = [self.row(k) for k in kws]
        return np.asarray(self.embeddings[idx], dtype=np.float32)


@dataclass
class Record:
    stem: str
    cap_shard: int
    dino_shard: int
    dino_offset: int
    has_dense: bool
    has_cf: bool
    mask: Optional[List[Tuple[int, str]]]  # [(mask_row, keyword)] for usable masked keywords; None = no mask


def _downsample_mask(mask: np.ndarray, grid: int) -> np.ndarray:
    """(K, H, W) bool -> (K, grid, grid) float32 coverage fraction per patch cell."""
    K, H, W = mask.shape
    sy, sx = H // grid, W // grid
    m = mask[:, :sy * grid, :sx * grid].reshape(K, grid, sy, grid, sx).astype(np.float32)
    return m.mean(axis=(2, 4))


class DataV2Index:
    def __init__(self, data_dir: str, image_l_dir: str, mask_subdir: str = "masks",
                 grid: int = 16, max_regions: int = 8, verbose: bool = True):
        self.root = Path(data_dir)
        self.image_l = Path(image_l_dir)
        self.mask_subdir = mask_subdir
        self.grid = grid
        self.max_regions = max_regions
        self.kw = KeywordEmbeddings(self.root / "keyword_eos")

        with open(self.image_l / "manifest.json", encoding="utf-8") as f:
            self.manifest = json.load(f)

        # lazily memory-mapped DINOv2 shards (shared across dataloader workers via the page cache)
        self._dino: Dict[int, np.ndarray] = {}
        # per caption shard: summary/dense/cf dirs + mask dir
        self._cap: Dict[int, dict] = {}
        self.records: List[Record] = []
        self._build(verbose)

    def _build(self, verbose: bool) -> None:
        n_no_dino = 0
        for cap_path in sorted(self.root.glob("caption-*.parquet")):
            name = cap_path.stem[len("caption-"):]
            cap_dir = self.root / f"caption-{name}"
            summary_dir = cap_dir / "summary"
            if not summary_dir.is_dir():
                continue
            dense_dir, cf_dir = cap_dir / "dense_caption", cap_dir / "cf_dense_caption"
            summary_stems = {p.stem for p in summary_dir.iterdir() if p.suffix == ".npy"}
            dense_stems = ({p.stem for p in dense_dir.iterdir() if p.suffix == ".npy"}
                           if dense_dir.is_dir() else set())
            cf_stems = ({p.stem for p in cf_dir.iterdir() if p.suffix == ".npy"}
                        if cf_dir.is_dir() else set())

            mask_dir = self.root / self.mask_subdir / f"mask-{name}"
            mask_kw: Dict[str, List[str]] = {}
            csv = self.root / self.mask_subdir / f"mask-{name}.csv"
            if csv.is_file():
                df = pd.read_csv(csv)
                for fn, ke in zip(df["file_name"], df["key_elements"]):
                    mask_kw[str(fn)] = parse_key_elements(ke)

            self._cap[int(name)] = dict(
                summary_dir=summary_dir,
                dense_caption_dir=dense_dir,
                cf_dense_caption_dir=cf_dir,
                mask_dir=mask_dir)

            # sorted iteration => deterministic record order in every DDP rank (python set order
            # is hash-randomised per process, which would make the train/val split rank-dependent)
            for stem in sorted(summary_stems):
                if stem not in self.manifest:
                    n_no_dino += 1
                    continue
                dino_shard, dino_offset = self.manifest[stem]
                mask = mask_kw.get(stem)
                mask_rows = None
                if mask:
                    usable = [(i, kw) for i, kw in enumerate(mask) if kw in self.kw]
                    if usable:
                        mask_rows = usable
                self.records.append(Record(stem, int(name), int(dino_shard), int(dino_offset),
                                           stem in dense_stems, stem in cf_stems, mask_rows))
        if verbose:
            n_masked = sum(r.mask is not None for r in self.records)
            n_cf = sum(r.has_cf for r in self.records)
            print(f"[DataV2Index] {len(self.records)} records "
                  f"(dropped {n_no_dino} without DINOv2); "
                  f"{sum(r.has_dense for r in self.records)} with dense, {n_cf} with counterfactual, "
                  f"{n_masked} with usable masks")

    # ------------------------------------------------------------------ accessors
    def dino(self, rec: Record) -> np.ndarray:
        arr = self._dino.get(rec.dino_shard)
        if arr is None:
            arr = self._dino[rec.dino_shard] = np.load(
                self.image_l / f"shard_{rec.dino_shard:04d}.npy", mmap_mode="r")
        # keep fp16 end-to-end (the store is fp16): halves worker memory churn vs an fp32 copy;
        # the model upcasts on the GPU before the first matmul
        return np.array(arr[rec.dino_offset], dtype=np.float16)  # (257, 1024)

    def _emb(self, rec: Record, col: str) -> Optional[np.ndarray]:
        d = self._cap[rec.cap_shard][f"{col}_dir"]
        if not d.is_dir():
            return None
        p = d / f"{rec.stem}.npy"
        if not p.exists():
            return None
        try:
            a = np.load(p)
        except (EOFError, ValueError, OSError):
            return None
        if a.ndim != 2 or a.shape[0] == 0 or not np.isfinite(a).all():
            return None
        return np.asarray(a[0], dtype=np.float32)  # row 0 = whole paragraph / summary

    def mask_cov(self, rec: Record) -> Tuple[List[str], np.ndarray]:
        info = self._cap[rec.cap_shard]
        p = info["mask_dir"] / f"{rec.stem}.npy"
        rows = [i for i, _ in rec.mask]
        kws = [kw for _, kw in rec.mask]
        if len(rows) > self.max_regions:
            # deterministic per-record cap (same for train and val)
            seed = int.from_bytes(hashlib.md5(rec.stem.encode()).digest()[:8], "little")
            rng = random.Random(seed)
            keep = sorted(rng.sample(range(len(rows)), self.max_regions))
            rows = [rows[i] for i in keep]
            kws = [kws[i] for i in keep]
        try:
            m = np.load(p)[rows]  # (K, 256, 256) bool
        except (EOFError, ValueError, OSError, FileNotFoundError, IndexError):
            return [], np.zeros((0, self.grid, self.grid), np.float32)
        if m.size == 0:
            return [], np.zeros((0, self.grid, self.grid), np.float32)
        return kws, _downsample_mask(m, self.grid)


class DataV2Dataset(Dataset):
    def __init__(self, index: DataV2Index, indices: np.ndarray):
        self.index = index
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Dict:
        idx = self.index
        n = len(self.indices)
        sample = None
        for attempt in range(min(n, 32)):
            rec = idx.records[int(self.indices[(i + attempt) % n])]
            try:
                sample = self._build(rec)
                break
            except Exception:
                continue
        if sample is None:
            raise RuntimeError(f"no readable sample near index {i}")
        return sample

    def _build(self, rec: Record) -> Dict:
        idx = self.index
        out: Dict = {
            "dino": idx.dino(rec),                       # (257, 1024)
            "summary": idx._emb(rec, "summary"),          # (1024,)
            "dense": idx._emb(rec, "dense_caption") if rec.has_dense else None,
            "cf": idx._emb(rec, "cf_dense_caption") if rec.has_cf else None,
            "region_kws": [],
            "region_cov": np.zeros((0, idx.grid, idx.grid), np.float32),
        }
        if out["summary"] is None:
            raise ValueError(f"{rec.stem}: missing summary embedding")
        if rec.mask:
            kws, cov = idx.mask_cov(rec)
            out["region_kws"], out["region_cov"] = kws, cov
        return out


class DataV2Collator:
    """Stacks a list of samples into one batch (tensors only).

    Batch layout::

        dino         (B, 257, 1024)
        summary      (B, 1024)
        dense        (B, 1024) + dense_valid (B,) bool     whole dense paragraph (row 0)
        cf           (B, 1024) + cf_valid    (B,) bool     whole counterfactual paragraph (row 0)
        kw_emb       (M, 1024)               unique region keywords' EOS states
        region_img   (N,) long               which image each region belongs to
        region_cov   (N, grid, grid) float   patch-grid coverage for each region
        region_kw    (N,) long               unique-keyword index of each region
    """

    def __init__(self, grid: int = 16, keyword_store: Optional[KeywordEmbeddings] = None):
        self.grid = grid
        self.keyword_store = keyword_store

    def __call__(self, samples: List[Dict]) -> Dict:
        out: Dict = {
            "dino": torch.from_numpy(np.stack([s["dino"] for s in samples])),
            "summary": torch.from_numpy(np.stack([s["summary"] for s in samples])),
            "dense": torch.from_numpy(np.stack(
                [s["dense"] if s["dense"] is not None else np.zeros_like(s["summary"]) for s in samples])),
            "dense_valid": torch.tensor([s["dense"] is not None for s in samples], dtype=torch.bool),
            "cf": torch.from_numpy(np.stack(
                [s["cf"] if s["cf"] is not None else np.zeros_like(s["summary"]) for s in samples])),
            "cf_valid": torch.tensor([s["cf"] is not None for s in samples], dtype=torch.bool),
        }

        # ---- region (mask) group ----
        region_img: List[int] = []
        region_cov: List[np.ndarray] = []
        region_kw_str: List[str] = []
        kw_set: Dict[str, int] = {}
        for i, s in enumerate(samples):
            kws = s["region_kws"]
            cov = s["region_cov"]
            for k in range(len(kws)):
                if cov.shape[0] <= k or float(cov[k].sum()) <= 0.0:
                    continue  # skip empty / missing masks (a zero region would be a degenerate positive)
                region_img.append(i)
                region_cov.append(cov[k])
                region_kw_str.append(kws[k])
                kw_set.setdefault(kws[k], None)
        if region_img:
            uniq = sorted(kw_set)
            col = {k: j for j, k in enumerate(uniq)}
            if self.keyword_store is None:
                raise RuntimeError("DataV2Collator needs the keyword store to build the region group")
            kw_emb = self.keyword_store.matrix(uniq)  # (M, 1024)
            out["region_img"] = torch.tensor(region_img, dtype=torch.long)
            out["region_cov"] = torch.from_numpy(np.stack(region_cov))
            out["region_kw"] = torch.tensor([col[k] for k in region_kw_str], dtype=torch.long)
            out["kw_emb"] = torch.from_numpy(kw_emb)
        return out


class DataV2DataModule(pl.LightningDataModule):
    def __init__(self, data_dir: str, image_l_dir: str, batch_size: int = 1024,
                 num_workers: int = 8, val_fraction: float = 0.1, split_seed: int = 0,
                 grid: int = 16, max_regions: int = 8, mask_subdir: str = "masks"):
        super().__init__()
        self.save_hyperparameters()
        self.index: Optional[DataV2Index] = None
        self.train_dataset = None
        self.val_dataset = None
        self.collator: Optional[DataV2Collator] = None

    def setup(self, stage: str = "fit") -> None:
        if self.index is not None:
            return
        h = self.hparams
        self.index = DataV2Index(h.data_dir, h.image_l_dir, mask_subdir=h.mask_subdir,
                                 grid=h.grid, max_regions=h.max_regions)
        self.collator = DataV2Collator(h.grid, keyword_store=self.index.kw)
        perm = np.random.RandomState(h.split_seed).permutation(len(self.index.records))
        n_val = max(1, int(len(perm) * h.val_fraction))
        val_idx, train_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])
        self.train_dataset = DataV2Dataset(self.index, train_idx)
        self.val_dataset = DataV2Dataset(self.index, val_idx)

    def train_dataloader(self) -> DataLoader:
        h = self.hparams
        return DataLoader(self.train_dataset, batch_size=h.batch_size, num_workers=h.num_workers,
                          shuffle=True, pin_memory=True, drop_last=True, collate_fn=self.collator,
                          persistent_workers=h.num_workers > 0)

    def val_dataloader(self) -> DataLoader:
        h = self.hparams
        return DataLoader(self.val_dataset, batch_size=h.batch_size, num_workers=h.num_workers,
                          shuffle=False, pin_memory=True, collate_fn=self.collator,
                          persistent_workers=h.num_workers > 0)
