"""Continued CLIP training on datav0: Qwen3-Embedding-0.6B with PEFT-LoRA + live DINOv2-L image tower.

What this does
--------------
* Text side:
    - Qwen3-Embedding-0.6B base weights FROZEN, trained via **peft LoRA** on the QKVO matrices
      only (``q_proj/k_proj/v_proj/o_proj`` of all 28 layers), rank 8, alpha 16, dropout 0.05.
    - The old 2-layer residual TextMLP is GONE. The EOS hidden state (1024) goes through a single
      randomly initialised projection ``text_proj`` (1024 -> 512) into the shared embed space,
      then L2-normalised. (512 is the space the image tower / checkpoint head operates in.)
* Image side (unchanged from the 4-epoch checkpoint's regime):
    - DINOv2-ViT-L/14 with ``dino.blocks.*`` fine-tuned (patch embed / cls / registers / pos embed /
      final norm frozen), all 257 tokens (CLS + 256 patches) through the checkpoint's
      ``img_in_proj`` (1024 -> 512) + 2-layer ImageTransformer head, CLS token (token 0) taken and
      L2-normalised.
* Single objective: SigLIP *global* contrastive loss, image CLS vs summary text
  (``multi_positive_siglip(logits, eye(B))``). ``logit_scale`` / ``logit_bias`` come from the
  checkpoint and stay trainable.
* Data: raw ``datav0/block_XX.parquet`` (JPEG bytes + ``summary``), de-duplicated
  first-occurrence-wins by name (same keying as the precomputed stores), 10% name-hash val split.
* 4 GPUs (e.g. CUDA_VISIBLE_DEVICES=2,4,5,7), full utilisation (no throttling), bf16-mixed DDP.

Run (4 GPUs)::

    cd /home/ssarkar/esri-vlm/src
    CUDA_VISIBLE_DEVICES=2,4,5,7 /data/ssarkar/miniconda3/bin/python finetune_lora.py
    # smoke test first (tiny index, few steps):
    CUDA_VISIBLE_DEVICES=2,4,5,7 /data/ssarkar/miniconda3/bin/python finetune_lora.py --smoke
"""
from __future__ import annotations

import os

# offline: pin the local HF cache (Qwen3-Embedding-0.6B) and never touch the network
os.environ.setdefault("HF_HOME", "/data/ssarkar/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import hashlib
import io
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from loss import multi_positive_siglip
from model import ImageTransformer

torch.set_float32_matmul_precision("high")

TEXT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
SIZE = 224
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
MAX_TEXT_LEN = 128  # summaries are ~10-20 tokens; this is only a truncation safety cap


# --------------------------------------------------------------------------- data
def _stem(name: str) -> str:
    return os.path.splitext(os.path.basename(str(name)))[0]


def build_index(input_dir: Path, val_frac: float):
    """Walk the block parquets; de-dup first-occurrence-wins by name stem; hash-split train/val.

    Returns ``(train_groups, val_groups, n_pairs, n_dup, n_empty)`` where each group is
    ``dict(path=..., rg=int, kept=np.ndarray[int32] of local row indices)``.
    """
    blocks = sorted(input_dir.glob("block_*.parquet"))
    if not blocks:
        raise SystemExit(f"no block_*.parquet in {input_dir}")
    train_groups, val_groups = [], []
    seen: set[str] = set()
    n_dup = n_empty = 0
    thresh = int(round(val_frac * 1000))
    for path in blocks:
        pf = pq.ParquetFile(path)
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=["img_name", "summary"])
            names = t.column("img_name").to_pylist()
            sums = t.column("summary").to_pylist()
            kt, kv = [], []
            for i in range(len(names)):
                st = _stem(names[i])
                if st in seen:
                    n_dup += 1
                    continue
                s = sums[i]
                if not (isinstance(s, str) and s.strip()):
                    n_empty += 1
                    continue
                seen.add(st)
                is_val = int(hashlib.md5(st.encode("utf-8")).hexdigest()[:8], 16) % 1000 < thresh
                (kv if is_val else kt).append(i)
            if kt:
                train_groups.append(dict(path=str(path), rg=rg, kept=np.asarray(kt, dtype=np.int32)))
            if kv:
                val_groups.append(dict(path=str(path), rg=rg, kept=np.asarray(kv, dtype=np.int32)))
    return train_groups, val_groups, len(seen), n_dup, n_empty


def assign_groups(groups, world: int):
    """Deterministic greedy (LPT) partition of groups over DDP ranks, balancing total rows."""
    order = sorted(range(len(groups)), key=lambda i: -len(groups[i]["kept"]))
    load = [0] * world
    mine = {r: [] for r in range(world)}
    for i in order:
        r = int(np.argmin(load))
        mine[r].append(i)
        load[r] += len(groups[i]["kept"])
    return mine


def _decode_resize(raw: bytes) -> torch.Tensor:
    """JPEG bytes -> (3, SIZE, SIZE) float32 in 0..255 (antialias resize, canonical datav0 path)."""
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    x = torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1)
    return F.interpolate(x.unsqueeze(0), size=(SIZE, SIZE),
                         mode="bilinear", antialias=True, align_corners=False)[0]


def _first(sample_list):
    """collate: the dataset already yields full batches, so just unwrap the single-element list."""
    return sample_list[0]


class PairBatches(IterableDataset):
    """Yields pre-collated batches straight from the parquet row groups.

    Each batch: ``pix (B,3,224,224)`` fp32 ImageNet-normalised, ``ids (B,L)`` long (EOS appended,
    right-padded), ``attn (B,L)`` long 0/1. Iteration is capped at ``max_batches`` so every DDP
    rank yields exactly the same number of batches (no end-of-epoch hang).
    """

    def __init__(self, groups, gidx, batch_size: int, is_train: bool, rank: int, world: int,
                 seed: int, max_batches: int, epoch_file: str | None = None):
        self.groups = groups
        self.gidx = list(gidx)
        self.batch_size = batch_size
        self.is_train = is_train
        self.rank, self.world = rank, world
        self.seed = seed
        self.max_batches = max_batches
        # epoch is shared with (forkserver) workers via a file written at each train-epoch start,
        # so the per-epoch shuffle order stays deterministic and differs between epochs
        self.epoch_file = epoch_file
        self._tok = None
        self._pf_cache: dict[str, pq.ParquetFile] = {}

    def _tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
        return self._tok

    def _pf(self, path: str) -> pq.ParquetFile:
        pf = self._pf_cache.get(path)
        if pf is None:
            pf = self._pf_cache[path] = pq.ParquetFile(path)
        return pf

    def __len__(self) -> int:
        return self.max_batches

    def __iter__(self):
        epoch = 0
        if self.is_train and self.epoch_file is not None:
            try:
                epoch = int(Path(self.epoch_file).read_text().strip() or 0)
            except Exception:
                epoch = 0
        idxs = list(self.gidx)
        if self.is_train:
            rng = np.random.RandomState((self.seed * 1000003 + self.rank * 7919 + epoch * 104729)
                                       % (2 ** 31 - 1))
            rng.shuffle(idxs)
        tok = self._tokenizer()
        eos = tok.eos_token_id
        pad = tok.pad_token_id if tok.pad_token_id is not None else eos

        n_yields = 0
        for gi in idxs:
            g = self.groups[gi]
            pf = self._pf(g["path"])
            t = pf.read_row_group(g["rg"], columns=["image", "summary"])
            imgs = t.column("image").to_pylist()
            sums = t.column("summary").to_pylist()
            # decode the kept rows up front (skip undecodable ones) so pixels and texts stay aligned
            pool_pix, pool_txt = [], []
            for i in g["kept"]:
                b, s = imgs[i], sums[i]
                if not (b and isinstance(s, str) and s.strip()):
                    continue
                try:
                    pool_pix.append(_decode_resize(b))
                except Exception:
                    continue
                pool_txt.append(s.strip())
            n_full = len(pool_pix) // self.batch_size
            for bi in range(n_full):
                pix = torch.stack(pool_pix[bi * self.batch_size:(bi + 1) * self.batch_size])
                pix = ((pix / 255.0) - MEAN) / STD
                texts = pool_txt[bi * self.batch_size:(bi + 1) * self.batch_size]
                enc = tok(texts, add_special_tokens=False, truncation=True, max_length=MAX_TEXT_LEN - 1)
                ids = [x + [eos] for x in enc["input_ids"]]
                L = max(len(x) for x in ids)
                arr = np.full((len(ids), L), pad, dtype=np.int64)
                for r, x in enumerate(ids):
                    arr[r, :len(x)] = x
                attn = (arr != pad).astype(np.int64)
                yield dict(pix=pix.contiguous(), ids=torch.from_numpy(arr), attn=torch.from_numpy(attn))
                n_yields += 1
                if n_yields >= self.max_batches:
                    return
            del pool_pix, pool_txt, t


class PairsDataModule(pl.LightningDataModule):
    def __init__(self, input_dir: str, batch_size: int = 256, num_workers: int = 8,
                 val_fraction: float = 0.1, limit_val_batches: int = 128, seed: int = 0,
                 max_groups: int = 0):
        super().__init__()
        self.save_hyperparameters()
        self.train_ds: PairBatches | None = None
        self.val_ds: PairBatches | None = None
        self.steps_per_epoch = 0
        self.n_train = self.n_val = 0

    def setup(self, stage: str | None = None) -> None:
        h = self.hparams
        rank = self.trainer.global_rank if self.trainer is not None else 0
        world = self.trainer.world_size if self.trainer is not None else 1
        t0 = time.time()
        train_groups, val_groups, n_pairs, n_dup, n_empty = build_index(Path(h.input_dir), h.val_fraction)
        if h.max_groups > 0:  # smoke mode: cap the number of row-group shards per split
            train_groups = train_groups[: h.max_groups]
            val_groups = val_groups[: max(2, h.max_groups // 2)]
        mine_tr = assign_groups(train_groups, world)
        mine_va = assign_groups(val_groups, world)
        rows_r = [sum(len(train_groups[i]["kept"]) for i in mine_tr[r]) for r in range(world)]
        self.steps_per_epoch = max(1, min(rows_r) // h.batch_size)
        self.n_train = sum(len(g["kept"]) for g in train_groups)
        self.n_val = sum(len(g["kept"]) for g in val_groups)
        print(f"[data] {n_pairs:,} unique pairs ({n_dup:,} dups dropped, {n_empty:,} empty summary) "
              f"-> train {self.n_train:,} / val {self.n_val:,} | index in {time.time() - t0:.0f}s",
              flush=True)
        print(f"[data] rank {rank}/{world}: {len(mine_tr[rank])} train groups, "
              f"{len(mine_va[rank])} val groups, steps/epoch {self.steps_per_epoch}", flush=True)
        # epoch file shared with (forkserver) workers; written by the EpochFile callback each train epoch
        out_root = Path(os.environ.get("FT_OUT", "/tmp")).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        self.epoch_file = str(out_root / "finetune_lora_epoch.txt")
        self.train_ds = PairBatches(train_groups, mine_tr[rank], h.batch_size, True, rank, world,
                                    h.seed, self.steps_per_epoch, epoch_file=self.epoch_file)
        self.val_ds = PairBatches(val_groups, mine_va[rank], h.batch_size, False, rank, world,
                                  h.seed, h.limit_val_batches)

    def train_dataloader(self) -> DataLoader:
        h = self.hparams
        return DataLoader(self.train_ds, batch_size=1, num_workers=h.num_workers, pin_memory=True,
                          collate_fn=_first, persistent_workers=False)

    def val_dataloader(self) -> DataLoader:
        h = self.hparams
        val_workers = min(h.num_workers, 4)
        return DataLoader(self.val_ds, batch_size=1, num_workers=val_workers, pin_memory=True,
                          collate_fn=_first, persistent_workers=False)


class EpochFile(pl.Callback):
    """Writes the current train epoch to a small file the (forkserver) dataloader workers read,
    so each epoch gets a fresh deterministic shuffle order without passing unpicklable state."""

    def __init__(self, path: str):
        self.path = path

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.is_global_zero:
            Path(self.path).write_text(str(trainer.current_epoch))


# --------------------------------------------------------------------------- model
class ImageTower(nn.Module):
    """The image side of the 4-epoch checkpoint: in-proj + 2-layer transformer over the 257 tokens
    + SigLIP scale/bias. Attribute names match the checkpoint keys exactly."""

    def __init__(self, in_dim: int = 1024, embed_dim: int = 512, nhead: int = 16,
                 layers: int = 2, ff: int = 4096, tokens: int = 257):
        super().__init__()
        self.img_in_proj = nn.Linear(in_dim, embed_dim)
        self.image_head = ImageTransformer(embed_dim, nhead, layers, ff, tokens)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens (B, 257, 1024) -> (B, 512) L2-normalised CLS embedding (token 0)."""
        out = self.image_head(self.img_in_proj(tokens))
        return F.normalize(out[:, 0], dim=-1)

    def logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.logit_scale.exp() * (a @ b.t()) + self.logit_bias


class GlobalModule(pl.LightningModule):
    """Qwen3-0.6B + PEFT-LoRA (q/k/v/o) text tower, live DINOv2-L image tower, SigLIP global loss.

    Trainable: LoRA A/B (all 28 layers), ``dino.blocks.*``, the image tower (from the ckpt),
    the random ``text_proj`` bridge (1024 -> 512), and ``logit_scale`` / ``logit_bias``.
    Frozen: Qwen base weights, DINO patch-embed/cls/registers/pos-embed/norm.
    """

    def __init__(self, ckpt_path: str, in_dim: int = 1024, embed_dim: int = 512,
                 lora_r: int = 8, lora_alpha: float = 16.0, lora_dropout: float = 0.05,
                 lr_lora: float = 1e-4, lr_backbone: float = 1e-5, lr_head: float = 2e-4,
                 warmup_steps: int = 500, max_steps: int = 0, weight_decay: float = 0.01,
                 act_ckpt: bool = True, freeze_dino: bool = False):
        super().__init__()
        self.save_hyperparameters()

        # ---- image tower: exact structure + weights of the 4-epoch checkpoint
        self.img_tower = ImageTower(in_dim=in_dim, embed_dim=embed_dim)
        ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt_obj.get("state_dict", ckpt_obj)
        state = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}
        want = {k: v for k, v in state.items()
                if k.startswith(("img_in_proj", "image_head", "logit_scale", "logit_bias"))}
        missing, unexpected = self.img_tower.load_state_dict(want, strict=False)
        if unexpected or missing:
            raise ValueError(f"image-tower checkpoint mismatch: missing={list(missing)[:5]} "
                             f"unexpected={list(unexpected)[:5]}")
        print(f"[model] loaded {len(want)} image-tower tensors from {ckpt_path}", flush=True)

        # ---- text tower: frozen Qwen base + PEFT LoRA on QKVO (base stays bf16, LoRA in fp32)
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel
        base = AutoModel.from_pretrained(TEXT_MODEL)
        base.config.use_cache = False
        lora_cfg = LoraConfig(
            task_type=None,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # QKVO only, nothing else
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
        )
        self.qwen = get_peft_model(base, lora_cfg)  # peft freezes the base, enables the adapters
        n_lora = sum(p.numel() for p in self.qwen.parameters() if p.requires_grad)
        print(f"[model] Qwen + LoRA(r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}) "
              f"on q/k/v/o: {n_lora / 1e6:,.2f}M trainable / "
              f"{sum(p.numel() for p in self.qwen.parameters()) / 1e6:,.1f}M total", flush=True)

        # ---- bridge: EOS (1024) -> shared embed space (512); the old TextMLP is gone
        self.text_proj = nn.Linear(in_dim, embed_dim)  # random init, trainable

        # ---- DINO image backbone
        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", pretrained=True)
        for p in self.dino.parameters():
            p.requires_grad_(False)
        if not freeze_dino:
            for n, p in self.dino.named_parameters():
                if n.startswith("blocks."):
                    p.requires_grad_(True)

        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[model] trainable total {n_train / 1e6:,.1f}M params "
              f"({'qwen lora + dino blocks + img tower + text_proj' if not freeze_dino else 'qwen lora + img tower + text_proj'})",
              flush=True)

        # ---- activation checkpointing (DINO blocks + Qwen layers)
        if act_ckpt:
            for blk in self.dino.blocks:
                orig = blk.forward
                blk.forward = lambda x, orig=orig: ckpt.checkpoint(orig, x, use_reentrant=False)
            try:
                self.qwen.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except (TypeError, AttributeError):
                self.qwen.base_model.model.gradient_checkpointing_enable()

    # ------------------------------------------------------------------ encoding
    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        """(B,3,224,224) -> (B,512) L2-normalised CLS embedding (all 257 tokens through the head)."""
        f = self.dino.forward_features(x)
        tokens = torch.cat([f["x_norm_clstoken"].unsqueeze(1), f["x_norm_patchtokens"]], dim=1)
        if tokens.dtype != self.img_tower.img_in_proj.weight.dtype:
            tokens = tokens.to(self.img_tower.img_in_proj.weight.dtype)
        return self.img_tower.encode(tokens)

    def encode_text(self, ids: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        """(B,L) token ids -> (B,512) L2-normalised EOS embedding (last non-pad position).

        NOTE: sequences are RIGHT-padded, so the EOS (explicitly appended) is the LAST 1 in the
        attention mask. ``argmax`` would return position 0 (the FIRST token) - do not use it.
        """
        h = self.qwen(input_ids=ids, attention_mask=attn).last_hidden_state
        last = attn.sum(dim=1) - 1
        eos = h[torch.arange(h.shape[0], device=h.device), last]
        if eos.dtype != self.text_proj.weight.dtype:
            eos = eos.to(self.text_proj.weight.dtype)
        return F.normalize(self.text_proj(eos), dim=-1)

    def _global(self, batch: dict):
        x = batch["pix"].to(self.device, non_blocking=True)
        ids = batch["ids"].to(self.device, non_blocking=True)
        attn = batch["attn"].to(self.device, non_blocking=True)
        img_e = self.encode_image(x)
        txt_e = self.encode_text(ids, attn)
        B = img_e.shape[0]
        logits = self.img_tower.logits(img_e, txt_e)
        loss = multi_positive_siglip(logits, torch.eye(B, dtype=torch.bool, device=self.device))
        with torch.no_grad():
            acc1 = (logits.float().argmax(1) == torch.arange(B, device=self.device)).float().mean()
            topk = min(5, B)
            top = logits.float().topk(topk, dim=1).indices
            acc5 = (top == torch.arange(B, device=self.device).unsqueeze(1)).any(1).float().mean()
        return loss, B, acc1, acc5

    # --------------------------------------------------------------------- steps
    def training_step(self, batch, batch_idx: int):
        loss, B, acc1, acc5 = self._global(batch)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True,
                 sync_dist=True, batch_size=B)
        self.log("train/acc1", acc1, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train/acc5", acc5, on_step=True, on_epoch=True, sync_dist=True)
        self.log("lr", self.optimizers().param_groups[0]["lr"], prog_bar=True, on_step=True,
                 on_epoch=False)
        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx: int):
        loss, B, acc1, acc5 = self._global(batch)
        self.log("val/loss", loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=B)
        self.log("val/acc1", acc1, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/acc5", acc5, on_step=False, on_epoch=True, sync_dist=True)
        return None

    # ------------------------------------------------------------- optimisation
    def configure_optimizers(self):
        def groups(params, lr: float):
            out = []
            decay = [p for p in params if p.ndim >= 2]
            no_decay = [p for p in params if p.ndim < 2]
            if decay:
                out.append({"params": decay, "lr": lr, "weight_decay": self.hparams.weight_decay})
            if no_decay:
                out.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
            return out

        lora_params = [p for p in self.qwen.parameters() if p.requires_grad]
        dino_params = [p for n, p in self.dino.named_parameters()
                       if p.requires_grad and n.startswith("blocks.")]
        head_params = [p for p in list(self.img_tower.parameters()) + list(self.text_proj.parameters())
                       if p.requires_grad]
        all_groups = []
        all_groups += groups(lora_params, self.hparams.lr_lora)
        all_groups += groups(dino_params, self.hparams.lr_backbone)
        all_groups += groups(head_params, self.hparams.lr_head)
        optimizer = torch.optim.AdamW(all_groups, betas=(0.9, 0.98), eps=1e-6)

        # total schedule horizon: full run budget (early stopping may cut it short)
        dm = self.trainer.datamodule
        steps_per_epoch = getattr(dm, "steps_per_epoch", 0) or 30_000
        total = self.hparams.max_steps or (steps_per_epoch * max(2, self.trainer.max_epochs))
        total = max(int(total), self.hparams.warmup_steps + 1)

        def lr_lambda(step: int) -> float:
            if step < self.hparams.warmup_steps:
                return max(1e-6, (step + 1) / max(1, self.hparams.warmup_steps))
            p = min(1.0, (step - self.hparams.warmup_steps) / max(1, total - self.hparams.warmup_steps))
            return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


# --------------------------------------------------------------------------- main
def main() -> None:
    # resolved before any subprocess spawns (forkserver workers re-import the module)
    os.environ.setdefault("FT_OUT", "/home/ssarkar/esri-vlm/runs/finetune-lora")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="/data/ssarkar/vlm/datav0")
    ap.add_argument("--ckpt", default="/home/ssarkar/esri-vlm/model-ckpt/omya10lg/checkpoints/epoch=4-step=13210.ckpt")
    ap.add_argument("--out", default="/home/ssarkar/esri-vlm/runs/finetune-lora")
    ap.add_argument("--devices", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=256, help="per-GPU batch (global = x devices)")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--val_fraction", type=float, default=0.1)
    ap.add_argument("--limit_val_batches", type=int, default=128)
    ap.add_argument("--max_epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=16.0)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lr_lora", type=float, default=1e-4)
    ap.add_argument("--lr_backbone", type=float, default=1e-5, help="DINO blocks")
    ap.add_argument("--lr_head", type=float, default=2e-4, help="image tower + text_proj + scale/bias")
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freeze_dino", action="store_true", help="freeze DINO entirely (LoRA + heads only)")
    ap.add_argument("--smoke", action="store_true", help="tiny index + few steps")
    a = ap.parse_args()

    pl.seed_everything(a.seed, workers=True)

    dm = PairsDataModule(a.input, batch_size=a.batch_size, num_workers=a.num_workers,
                         val_fraction=a.val_fraction, limit_val_batches=a.limit_val_batches,
                         seed=a.seed, max_groups=8 if a.smoke else 0)
    mod = GlobalModule(a.ckpt,
                       lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                       lr_lora=a.lr_lora, lr_backbone=a.lr_backbone, lr_head=a.lr_head,
                       warmup_steps=a.warmup_steps, weight_decay=a.weight_decay,
                       freeze_dino=a.freeze_dino)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["FT_OUT"] = str(out)
    callbacks: list[pl.Callback] = [EpochFile(str(out / "finetune_lora_epoch.txt"))]
    if not a.smoke:
        callbacks += [
            ModelCheckpoint(dirpath=str(out / "checkpoints"), filename="ep{epoch:02d}-step{step:06d}",
                            monitor="val/loss", mode="min", save_top_k=3, save_last=True),
            EarlyStopping(monitor="val/loss", mode="min", patience=a.patience, min_delta=1e-6),
        ]
    trainer = pl.Trainer(
        accelerator="gpu", devices=a.devices, strategy="ddp", precision="bf16-mixed",
        max_epochs=2 if a.smoke else a.max_epochs,
        limit_train_batches=16 if a.smoke else None,
        limit_val_batches=8 if a.smoke else a.limit_val_batches,
        num_sanity_val_steps=2 if a.smoke else 5,
        callbacks=callbacks,
        logger=CSVLogger(save_dir=str(out), name="logs"),
        gradient_clip_val=a.grad_clip, gradient_clip_algorithm="norm",
        log_every_n_steps=10,
        enable_checkpointing=not a.smoke,
    )
    trainer.fit(mod, datamodule=dm)
    print(f"[done] checkpoints under {out / 'checkpoints'}", flush=True)


if __name__ == "__main__":
    main()
