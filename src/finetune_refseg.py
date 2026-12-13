"""Fine-tune the esri-vlm head stack on ref-seg with the MPCL (masked-patch contrastive) objective.

What this does
--------------
* Warm-starts the trainable head stack from ``model-ckpt/omya10lg/checkpoints/last.ckpt``
  (``img_in_proj`` + 2-layer image transformer + ``text_in_proj`` + text MLP + SigLIP
  scale/bias; in_dim 1024 -> embed_dim 512, 13.8M params). ALL head params are trainable.
* Backbones are fully frozen:
    - image: DINOv2-ViT-L/14   (JPEG -> 224x224 -> CLS + 16x16 = 256 patch tokens, 1024-dim)
    - text : Qwen3-Embedding-0.6B (expression -> EOS hidden state, 1024-dim)
* Data: ``/data/ssarkar/ref-seg`` train/val/test.jsonl. A "target" is one (image, mask)
  pair; the first expression in the jsonl is kept per target. Targets whose mask covers
  no 16x16 patch cell (incl. the RemoteSAM "One-to-Zero" null masks) are dropped.

Loss (MPCL)
-----------
For a batch of B (image, mask, expression) targets, ALL 256 patches of every image are the
rows and the B expressions are the columns of a SigLIP logit matrix. A (patch, expression)
pair is positive iff the patch lies inside that expression's mask; every other pair is a
negative. So each in-mask patch is pulled to its own expression while the out-of-mask
patches of the same image and the patches of all other (randomly batch-sampled) images are
pushed away. A small optional global CLS<->expression SigLIP term keeps the CLS token
aligned with the expression (the ckpt's original global objective).

Run (2 GPUs)::

    cd /home/ssarkar/esri-vlm/src
    CUDA_VISIBLE_DEVICES=2,7 /data/ssarkar/miniconda3/bin/python finetune_refseg.py
    # smoke test first (tiny index, 1 GPU, few steps):
    CUDA_VISIBLE_DEVICES=2 /data/ssarkar/miniconda3/bin/python finetune_refseg.py --smoke
    # evaluate any saved checkpoint on val + test retrieval metrics:
    CUDA_VISIBLE_DEVICES=2 /data/ssarkar/miniconda3/bin/python finetune_refseg.py \
        --eval_ckpt /home/ssarkar/esri-vlm/runs/finetune-refseg-mpcl/checkpoints/last.ckpt
"""
from __future__ import annotations

import os

# offline: pin the local HF cache (Qwen3-Embedding-0.6B) and never touch the network
os.environ.setdefault("HF_HOME", "/data/ssarkar/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from loss import multi_positive_siglip
from model import CLIP

torch.set_float32_matmul_precision("high")

TEXT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
SIZE = 224            # DINOv2 input; 224/14 -> 16x16 = 256 patches (the head's token count)
GRID = 16             # mask -> 16x16 positive-cell grid
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
MAX_TEXT_LEN = 64     # referring expressions are < 20 tokens; safety cap only


# --------------------------------------------------------------------------- data
def _mask_pos_cells(mask_path: Path, grid: int = GRID) -> int:
    """Number of grid cells the mask covers after an antialiased downsample (0 if empty)."""
    m = Image.open(mask_path).convert("L")
    a = torch.from_numpy(np.asarray(m, dtype=np.float32)).view(1, 1, *m.size[::-1])
    cov = F.interpolate(a, size=(grid, grid), mode="bilinear", antialias=True,
                        align_corners=False)[0, 0]
    return int((cov > 0).sum())


def build_target_index(root: Path, split: str, min_pos: int, cache_dir: Path,
                       max_targets: int = 0, verbose: bool = True) -> list[dict]:
    """Dedup the split jsonl to one (image, mask, first-expression) target per (image, mask),
    drop targets whose mask covers < min_pos grid cells, and cache the result on disk.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{split}-targets-grid{GRID}-minpos{min_pos}.json"
    if cache.is_file() and max_targets == 0:
        targets = json.loads(cache.read_text())
        if verbose:
            print(f"[index:{split}] cache hit ({len(targets)} targets) from {cache}", flush=True)
        return targets

    t0 = time.time()
    first: dict[tuple[str, str], dict] = {}
    n_rec = 0
    with open(root / f"{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n_rec += 1
            key = (r["image"], r["mask"])
            if key not in first:  # first expression wins (deterministic jsonl order)
                first[key] = dict(image=r["image"], mask=r["mask"],
                                  expression=r["expression"], source=r["source"])

    targets: list[dict] = []
    dropped = 0
    items = list(first.values())
    with ThreadPoolExecutor(max_workers=32) as ex:
        for t, npos in zip(items, ex.map(lambda t: _mask_pos_cells(root / t["mask"]), items)):
            if npos >= min_pos:
                t["n_pos_cells"] = int(npos)
                targets.append(t)
            else:
                dropped += 1
    if max_targets > 0:
        targets = targets[:max_targets]
        cache = None
    elif cache is not None:
        tmp = cache.with_name(f"{cache.name}.tmp{os.getpid()}")
        tmp.write_text(json.dumps(targets))
        os.replace(tmp, cache)  # atomic; a racing rank just overwrites with identical content
    if verbose:
        print(f"[index:{split}] {n_rec:,} records -> {len(first):,} targets -> {len(targets):,} "
              f"kept (dropped {dropped:,} empty masks) in {time.time() - t0:.0f}s", flush=True)
    return targets


class RefSegDataset(Dataset):
    """One sample: 224x224 RGB image, 16x16 mask-positive cell vector (256,), expression token ids."""

    def __init__(self, root: Path, targets: list[dict]):
        self.root = root
        self.targets = targets
        self._tok = None

    def _tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
        return self._tok

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, i: int) -> dict:
        n = len(self.targets)
        tok = self._tokenizer()
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        for attempt in range(min(n, 16)):
            t = self.targets[(i + attempt) % n]
            try:
                img = Image.open(self.root / t["image"]).convert("RGB")
                x = torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1)
                x = F.interpolate(x.unsqueeze(0), size=(SIZE, SIZE), mode="bilinear",
                                  antialias=True, align_corners=False)[0]
                m = Image.open(self.root / t["mask"]).convert("L")
                a = torch.from_numpy(np.asarray(m, dtype=np.float32)).view(1, 1, *m.size[::-1])
                cov = F.interpolate(a, size=(GRID, GRID), mode="bilinear", antialias=True,
                                    align_corners=False)[0, 0]
                pos = (cov > 0).to(torch.int8).reshape(-1)  # (256,)
                if not bool(pos.any()):
                    continue  # shouldn't happen (index filtered these); try the next sample
            except Exception:
                continue
            enc = tok(t["expression"], add_special_tokens=False, truncation=True,
                      max_length=MAX_TEXT_LEN - 1)
            return dict(x=x, pos=pos, ids=list(enc["input_ids"]) + [tok.eos_token_id], pad=pad)
        raise RuntimeError(f"no readable sample near index {i}")


class RefSegCollator:
    """Stacks samples: ``pix (B,3,224,224)`` ImageNet-normalised, ``pos (B,256)`` int8,
    ``ids (B,L)`` long right-padded with EOS, ``attn (B,L)`` long 0/1."""

    def __call__(self, samples: list[dict]) -> dict:
        B = len(samples)
        pix = torch.stack([s["x"] for s in samples])
        pix = ((pix / 255.0) - MEAN) / STD
        pos = torch.stack([s["pos"] for s in samples])
        L = max(len(s["ids"]) for s in samples)
        pad = samples[0]["pad"]
        ids = torch.full((B, L), pad, dtype=torch.long)
        for r, s in enumerate(samples):
            ids[r, :len(s["ids"])] = torch.tensor(s["ids"], dtype=torch.long)
        attn = (ids != pad).to(torch.long)
        return dict(pix=pix.contiguous(), pos=pos.contiguous(),
                    ids=ids.contiguous(), attn=attn.contiguous())


class RefSegDataModule(pl.LightningDataModule):
    def __init__(self, data_dir: str, batch_size: int = 256, num_workers: int = 8,
                 min_pos: int = 1, max_targets: int = 0, seed: int = 0,
                 cache_dir: str | None = None):
        super().__init__()
        self.save_hyperparameters()
        self.root = Path(data_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else self.root.parent / "refseg-index"
        self.targets_tr: list[dict] = []
        self.targets_va: list[dict] = []
        self.steps_per_epoch = 1

    def setup(self, stage: str | None = None) -> None:
        h = self.hparams
        if self.targets_tr:
            return
        self.targets_tr = build_target_index(self.root, "train", h.min_pos, self.cache_dir,
                                             max_targets=h.max_targets)
        self.targets_va = build_target_index(self.root, "val", h.min_pos, self.cache_dir)
        world = getattr(self.trainer, "world_size", None) or 1
        self.steps_per_epoch = max(1, len(self.targets_tr) // (h.batch_size * world))
        print(f"[data] rank {getattr(self.trainer, 'global_rank', 0)}/{world}: "
              f"steps/epoch {self.steps_per_epoch} (per-rank batch {h.batch_size})", flush=True)

    def train_dataloader(self) -> DataLoader:
        h = self.hparams
        ds = RefSegDataset(self.root, self.targets_tr)
        return DataLoader(ds, batch_size=h.batch_size, num_workers=h.num_workers, shuffle=True,
                          pin_memory=True, drop_last=True, collate_fn=RefSegCollator(),
                          persistent_workers=h.num_workers > 0)

    def val_dataloader(self) -> DataLoader:
        h = self.hparams
        val_workers = min(h.num_workers, 4)
        ds = RefSegDataset(self.root, self.targets_va)
        return DataLoader(ds, batch_size=h.batch_size, num_workers=val_workers, shuffle=False,
                          pin_memory=True, collate_fn=RefSegCollator(),
                          persistent_workers=val_workers > 0)


# --------------------------------------------------------------------------- model
class RefSegMPCLModule(pl.LightningModule):
    """Frozen DINOv2-L + Qwen3-0.6B towers + the trainable head stack from last.ckpt.

    Objectives: MPCL (masked-patch contrastive, multi-positive SigLIP over all patch rows)
    plus an optional small global CLS<->expression SigLIP term.
    """

    def __init__(self, ckpt_path: str, in_dim: int = 1024, embed_dim: int = 512,
                 w_mpcl: float = 1.0, w_global: float = 0.1,
                 lr: float = 2e-4, warmup_steps: int = 500, weight_decay: float = 0.01,
                 max_steps: int = 0):
        super().__init__()
        self.save_hyperparameters()

        # ---- head stack: exact structure of last.ckpt (strict load validates every shape)
        # accepts both a bare CLIP state dict and a full Lightning ckpt (dino./qwen. keys ignored)
        self.model = CLIP(in_dim=in_dim, embed_dim=embed_dim)
        ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt_obj.get("state_dict", ckpt_obj)
        own = set(self.model.state_dict().keys())
        state = {k[len("model."):] if k.startswith("model.") else k: v
                 for k, v in state.items()
                 if k in own or k.startswith("model.") and k[len("model."):] in own}
        if set(state) != own:
            raise ValueError(f"{ckpt_path}: head keys mismatch; missing={sorted(own - set(state))[:5]} "
                             f"unexpected={sorted(set(state) - own)[:5]}")
        self.model.load_state_dict(state, strict=True)
        for p in self.model.parameters():
            p.requires_grad_(True)
        print(f"[model] loaded {len(state)} head tensors from {ckpt_path}", flush=True)

        # ---- frozen backbones
        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", pretrained=True)
        self.dino.eval()
        for p in self.dino.parameters():
            p.requires_grad_(False)
        from transformers import AutoModel
        self.qwen = AutoModel.from_pretrained(TEXT_MODEL)
        self.qwen.config.use_cache = False
        self.qwen.eval()
        for p in self.qwen.parameters():
            p.requires_grad_(False)

        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[model] trainable {n_train / 1e6:,.1f}M params (head stack only)", flush=True)

    # ------------------------------------------------------------------ encoding
    @torch.no_grad()
    def _backbone_features(self, x: torch.Tensor, ids: torch.Tensor, attn: torch.Tensor):
        """Frozen towers -> (257, 1024) image tokens + (1024,) EOS state per sample."""
        B = x.shape[0]
        f = self.dino.forward_features(x)
        tokens = torch.cat([f["x_norm_clstoken"].unsqueeze(1), f["x_norm_patchtokens"]], dim=1)
        h = self.qwen(input_ids=ids, attention_mask=attn).last_hidden_state
        last = attn.to(torch.long).argmax(dim=1)
        eos = h[torch.arange(B, device=h.device), last]
        return tokens.float(), eos.float()

    # --------------------------------------------------------------------- steps
    def _step(self, batch: dict, prefix: str, metrics: bool = False):
        x = batch["pix"].to(self.device, non_blocking=True)
        ids = batch["ids"].to(self.device, non_blocking=True)
        attn = batch["attn"].to(self.device, non_blocking=True)
        B = x.shape[0]
        tokens, eos = self._backbone_features(x, ids, attn)

        cls, patches = self.model.encode_image(tokens)   # (B, D), (B, 256, D)
        text = self.model.encode_text(eos)               # (B, D)
        P = patches.shape[1]
        pos = batch["pos"].to(self.device, non_blocking=True).bool().view(B, P)

        # MPCL: rows = all B*P patches, cols = B expressions; positive iff the patch is
        # inside the mask of the column's image. Everything else (out-of-mask same-image
        # patches + patches of the other, randomly sampled images) is negative.
        rows = patches.reshape(B * P, -1)
        logits = self.model.logits(rows, text)  # (B*P, B)
        pos_rows = pos.view(-1)  # (B*P,) in (image, patch) order
        img_of_row = torch.arange(B, device=self.device).repeat_interleave(P)
        col = torch.arange(B, device=self.device)
        posmat = pos_rows.unsqueeze(1) & (img_of_row.unsqueeze(1) == col.unsqueeze(0))
        loss_mpcl = multi_positive_siglip(logits, posmat)

        # small global term: CLS <-> expression (the ckpt's original global objective)
        logits_g = self.model.logits(cls, text)
        loss_global = multi_positive_siglip(
            logits_g, torch.eye(B, dtype=torch.bool, device=self.device))

        loss = self.hparams.w_mpcl * loss_mpcl + self.hparams.w_global * loss_global
        self.log(f"{prefix}/loss", loss, batch_size=B, prog_bar=True, on_step=True,
                 on_epoch=True, sync_dist=True)
        self.log(f"{prefix}/loss_mpcl", loss_mpcl.detach(), batch_size=B, on_step=True,
                 on_epoch=True, sync_dist=True)
        self.log(f"{prefix}/loss_global", loss_global.detach(), batch_size=B, on_step=True,
                 on_epoch=True, sync_dist=True)

        if metrics:
            with torch.no_grad():
                sim_own = logits.view(B, P, B)[
                    torch.arange(B, device=self.device), :, torch.arange(B, device=self.device)]
                best = sim_own.argmax(dim=1)
                patch_top1 = pos[torch.arange(B, device=self.device), best].float().mean()
                in_mean = sim_own[pos].mean()
                if bool((~pos).any()):
                    gap = in_mean - sim_own[~pos].mean()
                else:
                    gap = in_mean
                acc1 = (logits_g.float().argmax(1) == torch.arange(B, device=self.device)
                        ).float().mean()
                topk = logits_g.float().topk(min(5, B), dim=1).indices
                acc5 = (topk == torch.arange(B, device=self.device).unsqueeze(1)).any(1) \
                    .float().mean()
                n_pos = float(pos.sum()) / B
            for name, val in (("patch_top1", patch_top1), ("patch_sim_gap", gap),
                              ("global_acc1", acc1), ("global_acc5", acc5),
                              ("mean_pos_patches", n_pos)):
                self.log(f"{prefix}/{name}", val, batch_size=B, on_step=False, on_epoch=True,
                         sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx: int):
        loss = self._step(batch, "train")
        self.log("lr", self.optimizers().param_groups[0]["lr"], prog_bar=True, on_step=True,
                 on_epoch=False)
        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx: int):
        self._step(batch, "val", metrics=True)
        return None

    # ------------------------------------------------------------- optimisation
    def configure_optimizers(self):
        decay = [p for n, p in self.named_parameters() if p.requires_grad and p.ndim >= 2]
        no_decay = [p for n, p in self.named_parameters() if p.requires_grad and p.ndim < 2]
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": self.hparams.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=self.hparams.lr, betas=(0.9, 0.98), eps=1e-6,
        )

        dm = self.trainer.datamodule
        steps_per_epoch = getattr(dm, "steps_per_epoch", 0) or 30_000
        total = self.hparams.max_steps or (steps_per_epoch * max(1, self.trainer.max_epochs))
        total = max(int(total), self.hparams.warmup_steps + 1)

        def lr_lambda(step: int) -> float:
            if step < self.hparams.warmup_steps:
                return max(1e-6, (step + 1) / max(1, self.hparams.warmup_steps))
            p = min(1.0, (step - self.hparams.warmup_steps) / max(1, total - self.hparams.warmup_steps))
            return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler,
                                                         "interval": "step"}}


# --------------------------------------------------------------------------- eval
def evaluate_ckpt(ckpt_path: str, a: argparse.Namespace, splits: tuple[str, ...] = ("val", "test")) -> None:
    """Load the head from ``ckpt_path`` and report retrieval metrics on the given splits."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mod = RefSegMPCLModule(ckpt_path)

    trainer = pl.Trainer(accelerator="gpu", devices=1, strategy="auto", precision="bf16-mixed",
                         logger=False, enable_checkpointing=False, enable_progress_bar=False,
                         num_sanity_val_steps=0)
    for split in splits:
        root = Path(a.data)
        targets = build_target_index(root, split, a.min_pos, out / "index")
        ds = RefSegDataset(root, targets)
        dl = DataLoader(ds, batch_size=a.batch_size, num_workers=4, shuffle=False,
                        pin_memory=True, collate_fn=RefSegCollator())
        trainer.validate(mod, dataloaders=dl)
        m = dict(trainer.callback_metrics)
        m = {k.replace("val/", ""): float(v) for k, v in m.items() if k.startswith("val/")}
        print(f"[eval] {split} ({len(targets):,} targets): "
              + "  ".join(f"{k}={v:.4f}" for k, v in sorted(m.items())), flush=True)
    print(f"[eval] done: {ckpt_path}", flush=True)


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/data/ssarkar/ref-seg")
    ap.add_argument("--ckpt", default="/home/ssarkar/esri-vlm/model-ckpt/omya10lg/checkpoints/last.ckpt")
    ap.add_argument("--out", default="/home/ssarkar/esri-vlm/runs/finetune-refseg-mpcl")
    ap.add_argument("--batch_size", type=int, default=256, help="per-GPU batch (global = x world)")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--min_pos", type=int, default=1, help="min mask-covered grid cells to keep a target")
    ap.add_argument("--w_mpcl", type=float, default=1.0)
    ap.add_argument("--w_global", type=float, default=0.1,
                    help="weight of the global CLS<->expression term (0 to disable)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--max_epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2, help="early stopping patience (in epochs)")
    ap.add_argument("--monitor", default="val/loss", help="metric to track for checkpointing/early stopping")
    ap.add_argument("--monitor_mode", default="min", choices=["min", "max"])
    ap.add_argument("--resume", default=None,
                    help="exact resume from a Lightning ckpt (weights + optimizer + epoch/step)")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--devices", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_test_eval", action="store_true", help="skip the post-fit test-split eval")
    ap.add_argument("--eval_ckpt", default=None,
                    help="evaluate this checkpoint on val+test and exit (no training)")
    ap.add_argument("--smoke", action="store_true", help="tiny index, 1 GPU, few steps, no ckpts")
    a = ap.parse_args()

    if a.eval_ckpt:
        pl.seed_everything(a.seed)
        evaluate_ckpt(a.eval_ckpt, a)
        return

    pl.seed_everything(a.seed, workers=True)

    if a.smoke:
        a.devices = 1
        a.batch_size = 64
        a.max_epochs = 2
        a.num_workers = 4
        a.patience = 100

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dm = RefSegDataModule(a.data, batch_size=a.batch_size, num_workers=a.num_workers,
                          min_pos=a.min_pos, seed=a.seed, cache_dir=str(out / "index"),
                          max_targets=2048 if a.smoke else 0)
    mod = RefSegMPCLModule(a.ckpt, w_mpcl=a.w_mpcl, w_global=a.w_global, lr=a.lr,
                           warmup_steps=a.warmup_steps, weight_decay=a.weight_decay)

    callbacks: list[pl.Callback] = []
    if not a.smoke:
        callbacks += [
            ModelCheckpoint(dirpath=str(out / "checkpoints"), filename="ep{epoch:02d}-step{step:06d}",
                            monitor=a.monitor, mode=a.monitor_mode, save_top_k=3, save_last=True),
            EarlyStopping(monitor=a.monitor, mode=a.monitor_mode, patience=a.patience, min_delta=1e-5),
        ]
    trainer = pl.Trainer(
        accelerator="gpu", devices=a.devices, strategy="ddp" if a.devices > 1 else "auto",
        precision="bf16-mixed",
        max_epochs=a.max_epochs,
        limit_train_batches=16 if a.smoke else None,
        limit_val_batches=8 if a.smoke else None,
        num_sanity_val_steps=2 if a.smoke else 5,
        callbacks=callbacks,
        logger=CSVLogger(save_dir=str(out), name="logs") if not a.smoke else None,
        gradient_clip_val=a.grad_clip, gradient_clip_algorithm="norm",
        log_every_n_steps=10,
        enable_checkpointing=not a.smoke,
        enable_progress_bar=not a.smoke,
    )
    t0 = time.time()
    trainer.fit(mod, datamodule=dm, ckpt_path=a.resume or None)
    print(f"[done] fit finished in {time.time() - t0:.0f}s; checkpoints under {out / 'checkpoints'}",
          flush=True)

    # post-fit: test-split retrieval metrics for the best checkpoint
    if not a.smoke and not a.skip_test_eval:
        best = trainer.checkpoint_callback.best_model_path
        print(f"[eval] best checkpoint by val/loss: {best}", flush=True)
        evaluate_ckpt(best, a, splits=("test",))


if __name__ == "__main__":
    main()
