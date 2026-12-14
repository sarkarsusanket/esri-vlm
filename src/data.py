"""datav0 dataset for CLIP fine-tuning.

Layout (per ``block_XX``):
  * ``block_XX.parquet`` - one row per image:
        image              JPEG bytes
        dense_caption      the true dense caption   (global + cf-margin positive)
        cf_dense_caption   counterfactual dense caption (hard negative, cf-margin loss)
        img_name           e.g. ``Google-10-10_0_218.jpg``
  * ``masks/block_XX/<name>.npy``     - (N, 256, 256) uint8 object masks (blocks 01-06)
  * ``masks/block_XX/<name>_map.csv`` - one row per mask: object name, scores, pixels

Each sample yields: 224px CLIP-normalised image, tokenised dense caption,
tokenised cf caption, and (when a mask exists) the N object masks pooled to the
16x16 patch grid + tokenised object names.
"""
from __future__ import annotations

import bisect
import csv
import io
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset


CLIP_MEAN = (0.485, 0.456, 0.406)
CLIP_STD = (0.229, 0.224, 0.225)


def list_blocks(data_root: str) -> List[str]:
    return sorted(p.stem for p in Path(data_root).glob("block_*.parquet"))


def block_has_masks(data_root: str, block: str) -> bool:
    return (Path(data_root) / "masks" / block).is_dir()


class _RowGroupCache:
    """Small per-worker LRU over a parquet file's row groups (keeps RAM bounded).

    The ParquetFile handle is opened lazily inside each worker (Python 3.14
    forkserver pickles the dataset, and ParquetFile is not picklable).
    Workers read row groups mostly sequentially (strided), so a handful of
    cached row groups gives a high hit rate without holding a block in RAM.
    """

    def __init__(self, path: str, rg_rows: Sequence[int], maxsize: int = 8):
        self.path = str(path)
        self.maxsize = max(1, maxsize)
        self.rg_rows = list(rg_rows)
        self.rg_start: List[int] = []
        c = 0
        for r in self.rg_rows:
            self.rg_start.append(c)
            c += r
        self.total = c
        self.cache: "OrderedDict[int, object]" = OrderedDict()
        self._pf: Optional[pq.ParquetFile] = None

    @property
    def pf(self) -> pq.ParquetFile:
        if self._pf is None:
            self._pf = pq.ParquetFile(self.path)
        return self._pf

    def row(self, idx: int) -> "pq.RecordBatch":
        rg = bisect.bisect_right(self.rg_start, idx) - 1
        t = self.cache.get(rg)
        if t is None:
            t = self.pf.read_row_group(rg)
            self.cache[rg] = t
            self.cache.move_to_end(rg)
            if len(self.cache) > self.maxsize:
                self.cache.popitem(last=False)
        return t.slice(idx - self.rg_start[rg], 1)


def _pool_mask_grid(a: np.ndarray, grid: int) -> np.ndarray:
    """(N, H, W) binary mask -> (N, grid, grid) float in [0, 1] (mean coverage per cell)."""
    N, H, W = a.shape
    if H % grid == 0 and W % grid == 0:
        kh, kw = H // grid, W // grid
        return a.reshape(N, grid, kh, grid, kw).mean(axis=(2, 4)).astype(np.float32)
    out = np.zeros((N, grid, grid), dtype=np.float32)
    for i in range(N):
        m = Image.fromarray(a[i].astype(np.uint8)).resize((grid, grid), Image.BILINEAR)
        out[i] = (np.asarray(m, dtype=np.float32) / 255.0)
    return out


class DataV0(Dataset):
    """Rows = (image, dense caption, cf caption, optional object masks)."""

    def __init__(
        self,
        data_root: str,
        blocks: Sequence[str],
        tokenizer,
        image_size: int = 224,
        caption_max_tokens: int = 77,
        patch_grid: int = 16,
        use_masks: bool = True,
        row_group_cache: int = 8,
        max_rows: Optional[int] = None,      # validation subsample (None = full)
    ):
        self.root = Path(data_root)
        self.blocks = list(blocks)
        self.tokenizer = tokenizer
        self.image_size = image_size
        self.max_tokens = caption_max_tokens
        self.patch_grid = patch_grid
        self.use_masks = use_masks
        self.row_group_cache = row_group_cache

        self.pfs_paths: List[str] = []
        self.rg_rows: List[List[int]] = []
        self.offsets: List[int] = []
        self.sizes: List[int] = []
        for b in self.blocks:
            path = self.root / f"{b}.parquet"
            meta = pq.read_metadata(path)
            n = meta.num_rows
            if max_rows is not None:
                n = min(n, max_rows)
            self.pfs_paths.append(str(path))
            self.rg_rows.append([meta.row_group(i).num_rows for i in range(meta.num_row_groups)])
            self.offsets.append(sum(self.sizes))
            self.sizes.append(n)
        self.total = sum(self.sizes)

        self.mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)
        self.std = torch.tensor(CLIP_STD).view(3, 1, 1)
        self._caches: Optional[List[_RowGroupCache]] = None   # lazily per worker

    def __len__(self) -> int:
        return self.total

    # ------------------------------------------------------------------
    @property
    def caches(self) -> List[_RowGroupCache]:
        if self._caches is None:
            self._caches = [
                _RowGroupCache(path, rows, self.row_group_cache)
                for path, rows in zip(self.pfs_paths, self.rg_rows)
            ]
        return self._caches

    def _block_of(self, idx: int) -> int:
        return bisect.bisect_right(self.offsets + [10**18], idx) - 1

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int) -> Dict:
        b = self._block_of(idx)
        local = idx - self.offsets[b]
        row = self.caches[b].row(local)
        img_bytes = row.column("image")[0].as_py()
        caption = row.column("dense_caption")[0].as_py() or ""
        cf_caption = row.column("cf_dense_caption")[0].as_py() or ""
        img_name = row.column("img_name")[0].as_py() or ""

        # ---- image (CLIP normalisation)
        pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        pil = pil.resize((self.image_size, self.image_size), Image.BILINEAR)
        pixels = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1)
        pixels = (pixels - self.mean) / self.std

        # ---- texts (CLIP tokenizer appends BOS/EOS; pad id is 0)
        tok = self.tokenizer(
            [caption, cf_caption or caption],
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_tokens,
            padding="max_length",
        )["input_ids"]
        out = {
            "pixels": pixels,
            "ids": torch.tensor(tok[0], dtype=torch.long),
            "cf_ids": torch.tensor(tok[1], dtype=torch.long),
        }

        # ---- object masks (optional)
        if self.use_masks:
            grid, names = self._load_masks(self.blocks[b], img_name)
            if grid is not None:
                out["masks"] = torch.from_numpy(grid)                      # (N, g, g)
                out["obj_ids"] = torch.tensor(
                    self.tokenizer(names, add_special_tokens=True, truncation=True,
                                   max_length=self.max_tokens, padding="max_length")["input_ids"],
                    dtype=torch.long)                                      # (N, L)
            else:
                out["masks"] = None
                out["obj_ids"] = None
        return out

    # ------------------------------------------------------------------
    def _load_masks(self, block: str, img_name: str):
        """-> (grid (N, g, g) float32, object names [N]) or (None, None)."""
        stem = Path(img_name).stem
        base = self.root / "masks" / block
        npy_path = base / f"{stem}.npy"
        if not npy_path.exists():
            return None, None
        a = np.load(npy_path, mmap_mode="r")
        grid = _pool_mask_grid(np.asarray(a), self.patch_grid)

        names: List[str] = []
        csv_path = base / f"{stem}_map.csv"
        if csv_path.exists():
            with open(csv_path) as fh:
                rows = list(csv.reader(fh))
            for r in rows[1:]:
                if len(r) > 1 and r[1].strip():
                    names.append(r[1].strip())
        if not names:  # fall back to generic labels if the csv is missing
            names = [f"object {i}" for i in range(grid.shape[0])]
        if len(names) != grid.shape[0]:
            names = names[: grid.shape[0]] + [f"object {i}" for i in range(len(names), grid.shape[0])]
        return grid, names


def collate(batch: List[Dict], patch_grid: int = 16, max_tokens: int = 77) -> Dict:
    """Stack a batch; pads object masks/names to the max N in the batch."""
    B = len(batch)
    pixels = torch.stack([s["pixels"] for s in batch])                    # (B,3,H,W)
    ids = torch.stack([s["ids"] for s in batch])                          # (B,L)
    cf_ids = torch.stack([s["cf_ids"] for s in batch])                    # (B,L)

    has_mask = torch.tensor([s.get("masks") is not None for s in batch], dtype=torch.bool)
    Nmax = max((s["masks"].shape[0] for s in batch if s.get("masks") is not None), default=0)
    masks = torch.zeros(B, Nmax, patch_grid, patch_grid)
    obj_ids = torch.zeros(B, Nmax, max_tokens, dtype=torch.long)
    for i, s in enumerate(batch):
        m = s.get("masks")
        if m is None:
            continue
        n = m.shape[0]
        masks[i, :n] = m
        obj_ids[i, :n] = s["obj_ids"]

    return {
        "pixels": pixels,
        "ids": ids,
        "cf_ids": cf_ids,
        "has_mask": has_mask,
        "masks": masks,
        "obj_ids": obj_ids,
    }
