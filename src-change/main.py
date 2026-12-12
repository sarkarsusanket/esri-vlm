"""Spatio-temporal change-CLIP training on data-change-v2 (stage 2 of esri-vlm).

The stage-1 checkpoint supplies (frozen by default):
  * the per-frame image encoding (DINOv2-L tokens -> in-projection -> 2-layer transformer),
  * the caption encoding (Qwen EOS state -> in-projection -> 2-layer MLP),
  * the SigLIP scale/bias head.
On top of it, a trainable SpatioTemporalEncoder (RoPE3D over (t, h, w)) fuses the
CLS + patch tokens of the before/after frames into one pair embedding, and a single
global SigLIP contrastive loss aligns the pair with the change caption.

Run::

    cd /home/ssarkar/esri-vlm/src-change
    # once: precompute DINOv2-ViT-L/14 features for the before/after tiles (GPUs 2,4)
    python precompute_dino_l.py \
        --data_dir /data/common/ssarkar/change-detect-captions/data-change-v2 \
        --out_dir  /data/common/ssarkar/change-detect-captions/data-change-v2/image-l \
        --gpus 2,4
    # train (GPUs 2 and 4 only)
    CUDA_VISIBLE_DEVICES=2,4 python main.py --config config.yaml
"""
from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.cli import LightningCLI

_PKG = Path(__file__).resolve().parent
_SRC = _PKG.parent / "src"
for p in (str(_PKG), str(_SRC)):  # remove pre-existing entries, then re-add in the right order:
    if p in sys.path:             # _PKG first, so `model`/`data` resolve to THIS package, not src/
        sys.path.remove(p)
for p in (str(_SRC), str(_PKG)):
    sys.path.insert(0, p)

from data import ChangeDataModule                    # noqa: E402  (this package)
from loss import multi_positive_siglip                # noqa: E402  (src/loss.py)
from model import ChangeCLIP, CLIP                    # noqa: E402  (this package)

torch.set_float32_matmul_precision("high")

_BASE_PREFIXES = ("img_in_proj", "text_in_proj", "image_head", "text_head",
                  "logit_scale", "logit_bias")


class ChangeLightningModule(pl.LightningModule):
    """Frozen stage-1 CLIP base + trainable SpatioTemporalEncoder (one global SigLIP loss)."""

    def __init__(
        self,
        base_ckpt: str,
        in_dim: int = 1024,
        embed_dim: int = 512,
        mrl_dims: Optional[List[int]] = None,  # Matryoshka prefix dims; [] -> full dim only
        st_layers: int = 4,
        st_heads: int = 8,
        st_ff: int = 0,            # 0 -> 4 * embed_dim
        st_dropout: float = 0.0,
        st_theta: float = 10000.0,
        freeze_base: bool = True,  # True: freeze the whole stage-1 checkpoint
        lr: float = 2e-4,
        weight_decay: float = 0.0,
        warmup_steps: int = 500,
        max_steps: Optional[int] = None,  # None -> derive from trainer.estimated_stepping_batches
    ):
        super().__init__()
        self.save_hyperparameters()
        base = CLIP(in_dim=in_dim, embed_dim=embed_dim)
        self._load_base_weights(base, base_ckpt)
        self.model = ChangeCLIP(base, num_layers=st_layers, n_heads=st_heads, ff_dim=st_ff,
                                dropout=st_dropout, theta=st_theta, freeze_base=freeze_base)
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in self.parameters())
        print(f"[model] base_ckpt={base_ckpt}\n"
              f"[model] freeze_base={freeze_base}: {n_train/1e6:.1f}M trainable / {n_all/1e6:.1f}M total params "
              f"(embed_dim={embed_dim}, st_layers={st_layers}, st_heads={st_heads}, st_ff={st_ff or 4*embed_dim})")

    @staticmethod
    def _load_base_weights(base: CLIP, ckpt_path: str) -> None:
        """Load the stage-1 CLIP weights from a Lightning checkpoint (strict on the base keys)."""
        if not Path(ckpt_path).is_file():
            raise FileNotFoundError(f"base_ckpt={ckpt_path!r} does not exist")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        state = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}
        sub = {k: v for k, v in state.items() if k.startswith(_BASE_PREFIXES)}
        missing, unexpected = base.load_state_dict(sub, strict=False)
        if missing or unexpected:
            raise ValueError(f"base ckpt mismatch with CLIP(embed_dim={base.embed_dim}): "
                             f"missing={missing[:4]} unexpected={unexpected[:4]}")
        print(f"[checkpoint] loaded {len(sub)} base tensors from {ckpt_path}")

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
        before = batch["before"].to(self.device, non_blocking=True).float()   # (B, 257, in_dim)
        after = batch["after"].to(self.device, non_blocking=True).float()     # (B, 257, in_dim)
        cap = batch["caption"].to(self.device, non_blocking=True).float()     # (B, in_dim)
        B = before.shape[0]

        img = F.normalize(self.model.encode_pair(before, after), dim=-1)     # (B, D) pair
        txt = F.normalize(self.model.encode_caption(cap), dim=-1)            # (B, D) caption

        # global: pair <-> change caption (in-batch SigLIP), optionally over MRL prefix dims
        D = img.shape[-1]
        dims = self._mrl_dims(D)
        eye = torch.eye(B, dtype=torch.bool, device=self.device)
        loss = self._mrl(
            lambda d: multi_positive_siglip(
                self.model.base.logits(self._cut(img, d), self._cut(txt, d)), eye),
            dims,
        )

        self.log(f"{prefix}/loss", loss, batch_size=B, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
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
        parser.add_argument("--use_wandb", action="store_true",
                            help="Log losses, lr and hparams to Weights & Biases")
        parser.add_argument("--wandb_project", type=str, default="esri-vlm")
        parser.add_argument("--wandb_entity", type=str, default=None)
        parser.add_argument("--wandb_tags", type=str, default=None, help="Comma-separated W&B tags")
        parser.add_argument("--wandb_offline", action="store_true",
                            help="Run W&B offline (sync later with `wandb sync`)")
        parser.add_argument("--wandb_id", type=str, default=None,
                            help="Existing W&B run id to continue (resume across restarts)")


def _config_get(config, key, default=None):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def cli_main(default_config_filename: str) -> None:
    save_config_fn = default_config_filename.replace(".yaml", "-latest.yaml")
    cli = MyLightningCLI(
        model_class=ChangeLightningModule,
        datamodule_class=ChangeDataModule,
        save_config_kwargs=dict(config_filename=save_config_fn, overwrite=True),
        trainer_defaults={"log_every_n_steps": 10},
        parser_kwargs={"default_config_files": [default_config_filename]},
        seed_everything_default=0,
        run=False,
    )

    ts = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    run_name = f"change-st-{ts}"

    config = dict(cli.config)
    use_wandb = bool(config.get("use_wandb", False))
    # wandb only on global rank 0: initializing it on every DDP rank (stdout redirect +
    # wandb-core process per rank) deadlocks the run after the first collective
    if use_wandb and cli.trainer.is_global_zero:
        from lightning.pytorch.loggers import WandbLogger
        tags = config.get("wandb_tags")
        tags = [t.strip() for t in tags.split(",") if t.strip()] if isinstance(tags, str) and tags else None
        wandb_id = config.get("wandb_id") or None
        wandb_logger = WandbLogger(
            project=config.get("wandb_project") or "esri-vlm",
            entity=config.get("wandb_entity") or None,
            name=run_name,
            id=wandb_id,
            resume="allow" if wandb_id else None,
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
    if ckpt_path is not None and not Path(ckpt_path).is_file():
        raise FileNotFoundError(f"ckpt_path={ckpt_path!r} does not exist (is it a checkpoint file?)")

    cli.trainer.fit(model=cli.model, datamodule=cli.datamodule, ckpt_path=ckpt_path)


if __name__ == "__main__":
    cli_main(str(Path(__file__).resolve().parent / "config.yaml"))
