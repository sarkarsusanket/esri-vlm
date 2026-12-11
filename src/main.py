"""Simplified CLIP training on datav2 (frozen precomputed backbones, trainable projections only).

Three objectives (see ``loss.py``):

1. ``global``     - SigLIP contrastive between the image CLS token and the global summary caption.
2. ``region``     - SigLIP multi-positive between SAM-mask mean-pooled patch regions and their
                    keyword. The batch's unique keywords form the text columns, so the same keyword
                    in another image is a *shared positive column*, never a negative for a region.
3. ``counterfactual`` - a plain hinge margin: whole dense paragraph (positive) above the whole
                    counterfactual paragraph (negative) for the same image.

Run::

    cd /home/susanket/esri-vlm/src
    CUDA_VISIBLE_DEVICES=1,2 /data/susanket/conda/bin/python main.py --config config.yaml
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.cli import LightningCLI

from data import DataV2DataModule
from loss import _zero, counterfactual_margin, multi_positive_siglip
from model import CLIP

torch.set_float32_matmul_precision("high")


class CLIPLightningModule(pl.LightningModule):
    """Two frozen precomputed towers (DINOv2-L image, Qwen3 text) + trainable heads."""

    def __init__(
        self,
        in_dim: int = 1024,
        embed_dim: int = 1024,
        mrl_dims: Optional[List[int]] = None,  # Matryoshka prefix dims; full dim is always included
        w_global: float = 1.0,
        w_region: float = 1.0,
        w_cf: float = 1.0,
        cf_margin: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 0.0,
        warmup_steps: int = 500,
        max_steps: Optional[int] = None,  # None -> derive from trainer.estimated_stepping_batches
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = CLIP(in_dim=in_dim, embed_dim=embed_dim)
        self.w_global = w_global
        self.w_region = w_region
        self.w_cf = w_cf
        self.cf_margin = cf_margin

    # ------------------------------------------------------------- Matryoshka (MRL)
    def _mrl_dims(self, D: int) -> List[int]:
        """Prefix dims to train on: the configured MRL dims (that are < D) plus the full dim D."""
        extra = [int(d) for d in (self.hparams.mrl_dims or []) if 0 < int(d) < D]
        return sorted(set(extra) | {D})

    @staticmethod
    def _cut(x: torch.Tensor, d: int) -> torch.Tensor:
        """Truncate an L2-normalised vector to its first ``d`` dims and re-normalise."""
        return x if d >= x.shape[-1] else F.normalize(x[..., :d], dim=-1)

    def _mrl(self, fn, dims: List[int]):
        """Evaluate ``fn(d)`` at each prefix dim and average (keeps objective scale stable)."""
        return sum(fn(d) for d in dims) / len(dims)

    # ------------------------------------------------------------------ forward
    def _step(self, batch: dict, prefix: str):
        # embeddings arrive as fp16 (halves worker memory + H2D bandwidth); upcast on the GPU
        dino = batch["dino"].to(self.device, non_blocking=True).float()      # (B, 257, in_dim)
        B = dino.shape[0]
        cls, patches = self.model.encode_image(dino)                         # (B, D), (B, 256, D)
        summary_e = self.model.encode_text(batch["summary"].to(self.device, non_blocking=True).float())

        # Matryoshka: train each objective on the full dim AND the configured prefix dims
        D = cls.shape[-1]
        dims = self._mrl_dims(D)
        eye = torch.eye(B, dtype=torch.bool, device=self.device)

        # 1) global: image CLS <-> summary (in-batch SigLIP), averaged over MRL dims
        loss_global = self._mrl(
            lambda d: multi_positive_siglip(
                self.model.logits(self._cut(cls, d), self._cut(summary_e, d)), eye),
            dims,
        )

        # 2) region: coverage-weighted mean of masked patches <-> keyword (multi-positive SigLIP)
        loss_region = _zero(loss_global)
        if "kw_emb" in batch:
            kw_e = self.model.encode_text(batch["kw_emb"].to(self.device, non_blocking=True).float())
            cov = batch["region_cov"].to(self.device, non_blocking=True).flatten(1)  # (N, 256)
            w = cov / cov.sum(dim=1, keepdim=True).clamp_min(1e-6)
            region_e = F.normalize(
                (patches[batch["region_img"].to(self.device, non_blocking=True)] * w.unsqueeze(-1)).sum(dim=1),
                dim=-1,
            )  # (N, D)
            pos_r = F.one_hot(batch["region_kw"].to(self.device, non_blocking=True),
                              num_classes=kw_e.shape[0]).to(torch.bool)
            loss_region = self._mrl(
                lambda d: multi_positive_siglip(
                    self.model.logits(self._cut(region_e, d), self._cut(kw_e, d)), pos_r),
                dims,
            )
            self.log(f"{prefix}/n_regions", float(batch["region_img"].shape[0]),
                     prog_bar=False, on_step=True, on_epoch=False, sync_dist=False)

        # 3) counterfactual: whole dense (pos) vs whole counterfactual (neg) paragraph (hinge margin)
        valid_cf = batch["dense_valid"] & batch["cf_valid"]
        loss_cf = _zero(loss_global)
        if bool(valid_cf.any()):
            dense_e = self.model.encode_text(batch["dense"].to(self.device, non_blocking=True).float())
            cf_e = self.model.encode_text(batch["cf"].to(self.device, non_blocking=True).float())
            valid = valid_cf.to(self.device, non_blocking=True)
            loss_cf = self._mrl(
                lambda d: counterfactual_margin(
                    self._cut(cls, d), self._cut(dense_e, d), self._cut(cf_e, d), self.cf_margin, valid),
                dims,
            )

        loss = self.w_global * loss_global + self.w_region * loss_region + self.w_cf * loss_cf
        self.log(f"{prefix}/loss", loss, batch_size=B, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log(f"{prefix}/loss_global", loss_global.detach(), batch_size=B, on_step=True, on_epoch=True, sync_dist=True)
        self.log(f"{prefix}/loss_region", loss_region.detach(), batch_size=B, on_step=True, on_epoch=True, sync_dist=True)
        self.log(f"{prefix}/loss_cf", loss_cf.detach(), batch_size=B, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._step(batch, "train")
        self.log("lr", self.optimizers().param_groups[0]["lr"], prog_bar=True, on_step=True, on_epoch=False)
        return loss

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")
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

        total = self.hparams.max_steps
        if total is None or total <= 0:
            est = getattr(self.trainer, "estimated_stepping_batches", None)
            if not (isinstance(est, (int, float)) and math.isfinite(est) and est > 0):
                est = self.hparams.warmup_steps + 100_000
            total = int(est)
        total = max(total, self.hparams.warmup_steps + 1)

        def lr_lambda(step: int) -> float:
            if step < self.hparams.warmup_steps:
                return max(1e-6, (step + 1) / max(1, self.hparams.warmup_steps))
            p = min(1.0, (step - self.hparams.warmup_steps) / max(1, total - self.hparams.warmup_steps))
            return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


# --------------------------------------------------------------------------- CLI
class MyLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.add_argument("--ckpt_path", type=str, default=None,
                            help="Exact resume: weights + optimizer + scheduler + epoch/step from a "
                                 "Lightning checkpoint (e.g. last.ckpt)")
        parser.add_argument("--init_ckpt_path", type=str, default=None,
                            help="Warm start: load only model weights (fresh optimizer/scheduler/epoch)")
        parser.add_argument("--use_wandb", action="store_true",
                            help="Log losses, lr and hparams to Weights & Biases")
        parser.add_argument("--wandb_project", type=str, default="esri-vlm")
        parser.add_argument("--wandb_entity", type=str, default=None)
        parser.add_argument("--wandb_tags", type=str, default=None, help="Comma-separated W&B tags")
        parser.add_argument("--wandb_offline", action="store_true",
                            help="Run W&B offline (sync later with `wandb sync`)")


def _config_get(config, key, default=None):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _load_weights_into_model(model: pl.LightningModule, ckpt_path: str) -> None:
    """Load only the model weights from a Lightning checkpoint (warm start)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{ckpt_path}: no model weights (state_dict) found in checkpoint")
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    if not any(k.startswith("model.") for k in state):  # raw CLIP state dict (no Lightning prefix)
        state = {f"model.{k}": v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[checkpoint] loaded {len(state) - len(missing)}/{len(state)} weight tensors from "
          f"{ckpt_path}"
          + (f" (missing: {list(missing)[:4]}...)" if missing else "")
          + (f" (unexpected: {list(unexpected)[:4]}...)" if unexpected else ""))


def cli_main(default_config_filename: str) -> None:
    save_config_fn = default_config_filename.replace(".yaml", "-latest.yaml")
    cli = MyLightningCLI(
        model_class=CLIPLightningModule,
        datamodule_class=DataV2DataModule,
        save_config_kwargs=dict(config_filename=save_config_fn, overwrite=True),
        trainer_defaults={"log_every_n_steps": 10},
        parser_kwargs={"default_config_files": [default_config_filename]},
        seed_everything_default=0,
        run=False,
    )

    ts = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    run_name = f"datav2-siglip-{ts}"

    config = dict(cli.config)
    use_wandb = bool(config.get("use_wandb", False))
    # wandb only on global rank 0: initializing it on every DDP rank (stdout redirect +
    # wandb-core process per rank) deadlocks the run after the first collective
    if use_wandb and cli.trainer.is_global_zero:
        from lightning.pytorch.loggers import WandbLogger
        tags = config.get("wandb_tags")
        tags = [t.strip() for t in tags.split(",") if t.strip()] if isinstance(tags, str) and tags else None
        wandb_logger = WandbLogger(
            project=config.get("wandb_project") or "esri-vlm",
            entity=config.get("wandb_entity") or None,
            name=run_name,
            tags=tags,
            offline=bool(config.get("wandb_offline", False)),
            save_dir=cli.trainer.default_root_dir,
            log_model=False,
        )
        cli.trainer.logger = wandb_logger
        hparams = {f"model/{k}": v for k, v in dict(cli.model.hparams).items()}
        hparams.update({f"data/{k}": v for k, v in dict(cli.datamodule.hparams).items()})
        hparams["trainer/precision"] = str(cli.trainer.precision)
        wandb_logger.log_hyperparams(hparams)
        print(f"[wandb] tracking as {run_name!r} in project {config.get('wandb_project')!r}")
    elif use_wandb:
        print(f"[wandb] non-rank-0: skipping wandb init (rank 0 owns the run)")

    cli.trainer.callbacks.append(
        ModelCheckpoint(filename="ep{epoch:02d}-step{step:06d}", save_last=True))

    ckpt_path = _config_get(cli.config, "ckpt_path") or None
    init_ckpt_path = _config_get(cli.config, "init_ckpt_path") or None
    if ckpt_path and init_ckpt_path:
        raise ValueError("use either ckpt_path (exact resume) or init_ckpt_path (warm start), not both")
    for label, path in (("ckpt_path", ckpt_path), ("init_ckpt_path", init_ckpt_path)):
        if path is not None and not Path(path).is_file():
            raise FileNotFoundError(f"{label}={path!r} does not exist (is it a checkpoint file?)")
    if init_ckpt_path is not None:
        _load_weights_into_model(cli.model, init_ckpt_path)

    cli.trainer.fit(model=cli.model, datamodule=cli.datamodule, ckpt_path=ckpt_path)


if __name__ == "__main__":
    cli_main("/home/susanket/esri-vlm/src/config.yaml")
