"""Train the spatio-temporal change encoder (with the VLM's MLPs UNFROZEN) on the change dataset.

Base model: the final stage-1 esri-vlm checkpoint -- DINOv2 + Qwen3-Embedding with
precomputed features, residual-MLP projection heads (the "vision MLP" on the image side
and the text MLP) and a SigLIP head.

Unlike the original change-st runs (where the entire base stayed frozen), the default
recipe here CONTINUES PRETRAINING the VLM on the change data: the image MLP, the text
MLP and the SigLIP scale/bias scalars stay trainable, while the new 4-layer spatio-temporal
encoder (3D rotary embeddings) is trained on top of the projected per-frame tokens:

    before/after tokens (1 + P) x 384
        |  DINOv2 (frozen, precomputed) + image MLP head            [trainable]
        v
    per-frame tokens (1 + P) x 256
        |  SpatioTemporalEncoder: 4-layer transformer, 3D RoPE      [trainable, new]
        v
    pair embedding (256-d)  <->  caption (256-d via the text MLP)   [trainable]
        |
    one global SigLIP contrastive loss

Two optimizer groups: the new spatio-temporal encoder learns at ``--learning_rate``
(3e-4, same as the frozen-base change-st runs) and the warm-started MLPs + SigLIP
scalars at a 10x lower ``--base_learning_rate`` (5e-5, the stage2-global MLP recipe),
so the base adapts without being destroyed.

Run from `src/`, on GPUs 1,2,3 (GPU 0 is the LM Studio server and must stay untouched):

    CUDA_VISIBLE_DEVICES=1,2,3 python main_change.py \
        --init_ckpt ../esri-vlm/final-stage1/checkpoints/epoch=345-step=2043822.ckpt \
        --emb_dir /data/susanket/vlm/data-change-v2/emb \
        --out_dir ../esri-vlm/change-st-v3 --max_epochs 25 --batch_size 512 --devices 3
"""

import csv
import math
import os
from datetime import datetime
from pathlib import Path
from typing import List

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint

from change_model import ChangeCLIP
from data_change import ChangeDataModule, ChangePairDataset, change_collate
from loss import MultiPositiveSigLIPLoss
from model import CLIP

torch.set_float32_matmul_precision("high")


class ChangeLightningModule(pl.LightningModule):
    def __init__(
        self,
        init_ckpt: str,
        # spatio-temporal encoder (the new trainable part)
        st_num_layers: int = 4,
        st_num_heads: int = 8,
        st_ff_dim: int = 1024,
        st_dropout: float = 0.0,
        st_theta: float = 10000.0,
        # base (the stage-1 VLM): UNFROZEN by default -> continue pretraining on the change data
        freeze_base: bool = False,
        # base recipe (must match the checkpoint: final-stage1 = "mlp", 6M = "transformer_image")
        base_proj_type: str = "mlp",
        base_proj_layers: int = 2,
        base_proj_heads: int = 8,
        base_proj_ff: int = 1024,
        base_embed_dim: int = 256,
        image_model_name: str = "dinov2_vits14",
        text_model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        # training
        learning_rate: float = 3e-4,        # spatio-temporal encoder (new weights)
        base_learning_rate: float = 5e-5,   # the VLM's MLP heads + SigLIP scale/bias (warm start)
        weight_decay: float = 0.1,
        warmup_steps: int = 300,
        min_lr_ratio: float = 0.02,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        base = CLIP(
            embed_dim=base_embed_dim,
            image_resolution=224,
            text_model_name=text_model_name,
            image_model_name=image_model_name,
            text_pooling="last_eos",
            context_length=256,
            freeze_text_tower=True,
            freeze_image_tower=True,
            precomputed_image=True,
            precomputed_text=True,
            load_text_backbone=False,
            projection_type=base_proj_type,
            projection_num_layers=base_proj_layers,
            projection_num_heads=base_proj_heads,
            projection_ff_dim=base_proj_ff,
            logit_scale_init=math.log(10.0),
            use_logit_bias=True,
            logit_bias_init=-10.0,
        )
        # the checkpoint was saved from a LightningModule, so the keys carry a "model." prefix
        state = torch.load(init_ckpt, map_location="cpu", weights_only=False)["state_dict"]
        state = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}
        base.load_state_dict(state, strict=True)
        if freeze_base:
            for p in base.parameters():
                p.requires_grad_(False)

        self.model = ChangeCLIP(base, num_layers=st_num_layers, n_heads=st_num_heads,
                                 ff_dim=st_ff_dim, dropout=st_dropout, theta=st_theta,
                                 freeze_base=freeze_base)

        base_train = [n for n, p in self.model.base.named_parameters() if p.requires_grad]
        st_train = [n for n, p in self.model.st.named_parameters() if p.requires_grad]
        if not st_train:
            raise RuntimeError("no trainable parameters; check init_ckpt / freeze_base")
        print(f"[init] base (MLP heads + SigLIP) trainable: {len(base_train)} tensors, "
              f"{sum(p.numel() for p in self.model.base.parameters() if p.requires_grad):,} "
              f"({'frozen' if freeze_base else 'unfrozen'})")
        print(f"[init] spatio-temporal encoder trainable: {len(st_train)} tensors, "
              f"{sum(p.numel() for p in self.model.st.parameters() if p.requires_grad):,}")
        print(f"[init] logit_scale={float(base.logit_scale):.3f} "
              f"logit_bias={float(base.logit_bias):.3f} "
              f"({'frozen' if freeze_base else 'trainable'})")

        self.pair_loss = MultiPositiveSigLIPLoss()
        self.learning_rate = learning_rate
        self.base_learning_rate = base_learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio

    # ------------------------------------------------------------------ steps
    def _step(self, batch, stage: str) -> torch.Tensor:
        logits, img, _ = self.model(batch["before"], batch["after"], batch["caption"])
        B = img.shape[0]
        eye = torch.eye(B, dtype=torch.bool, device=logits.device)
        loss = self.pair_loss(logits, eye)
        self.log(f"{stage}_loss", loss, prog_bar=(stage == "train"), on_epoch=True, batch_size=B)
        with torch.no_grad():
            ar = torch.arange(B, device=logits.device)
            self.log(f"{stage}_recall_i2t@1", (logits.argmax(-1) == ar).float().mean(),
                     on_epoch=True, batch_size=B)
            self.log(f"{stage}_recall_t2i@1", (logits.argmax(0) == ar).float().mean(),
                     on_epoch=True, batch_size=B)
        return loss

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx) -> torch.Tensor:
        return self._step(batch, "val")

    # ------------------------------------------------- full-set retrieval eval
    @torch.no_grad()
    def _fullset_retrieval(self, ds: ChangePairDataset, name: str,
                           chunk: int = 1024, ks: List[int] = (1, 5, 10, 50)) -> None:
        """Top-k retrieval over the ENTIRE split (not just in-batch): the real metric."""
        dev = self.device
        self.model.eval()
        imgs: List[torch.Tensor] = []
        txts: List[torch.Tensor] = []
        for i in range(0, len(ds), chunk):
            batch = change_collate([ds[j] for j in range(i, min(i + chunk, len(ds)))])
            batch = {k: v.to(dev) for k, v in batch.items()}
            _, img, txt = self.model(batch["before"], batch["after"], batch["caption"])
            imgs.append(img.float().cpu())
            txts.append(txt.float().cpu())
        img = torch.cat(imgs)
        txt = torch.cat(txts)
        n = img.shape[0]
        sim = (img @ txt.t()).to(dev)
        ar = torch.arange(n, device=dev)
        for k in ks:
            r_it = (sim.topk(k, dim=-1).indices == ar[:, None]).any(-1).float().mean()
            r_ti = (sim.t().topk(k, dim=-1).indices == ar[:, None]).any(-1).float().mean()
            self.log(f"{name}_recall_i2t@{k}", float(r_it), sync_dist=False)
            self.log(f"{name}_recall_t2i@{k}", float(r_ti), sync_dist=False)
            print(f"[{name}] n={n}  recall@{k:<2}  image->caption {r_it:.4f}   "
                  f"caption->image {r_ti:.4f}", flush=True)
        del sim, img, txt
        torch.cuda.empty_cache()

    def on_validation_epoch_end(self) -> None:
        if self.trainer is None or not self.trainer.is_global_zero:
            return
        self._fullset_retrieval(self.trainer.datamodule.val_dataset, "val")

    # --------------------------------------------------------------- optimizer
    @staticmethod
    def _param_groups(named_parameters):
        """Weight-decay split for one named-parameter list; empty when the list is frozen."""
        named = [(n, p) for n, p in named_parameters if p.requires_grad]
        no_decay = lambda n, p: p.ndim < 2 or "ln" in n or "bias" in n or "query" in n or "pos" in n
        nd = [p for n, p in named if no_decay(n, p)]
        d = [p for n, p in named if not no_decay(n, p)]
        return nd, d

    def configure_optimizers(self):
        # no weight decay on norms / biases / the query embedding & its position
        base_nd, base_d = self._param_groups(self.model.base.named_parameters())
        st_nd, st_d = self._param_groups(self.model.st.named_parameters())
        groups = [
            {"params": base_nd, "weight_decay": 0.0, "lr": self.base_learning_rate},
            {"params": base_d, "weight_decay": self.weight_decay, "lr": self.base_learning_rate},
            {"params": st_nd, "weight_decay": 0.0, "lr": self.learning_rate},
            {"params": st_d, "weight_decay": self.weight_decay, "lr": self.learning_rate},
        ]
        opt = torch.optim.AdamW([g for g in groups if g["params"]],
                                betas=(0.9, 0.98), eps=1e-6)

        total = self.trainer.estimated_stepping_batches
        if not isinstance(total, (int, float)) or not math.isfinite(total) or total <= 0:
            total = self.warmup_steps + 2000
        total = int(total)

        def lr_lambda(step: int) -> float:
            if step < self.warmup_steps:
                return (step + 1) / max(1, self.warmup_steps)
            p = min(1.0, (step - self.warmup_steps) / max(1, total - self.warmup_steps))
            return self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


class MetricsCSVCallback(Callback):
    """One row per epoch: train/val loss + in-batch recalls, plus the full-set val recalls."""

    def __init__(self, path: str):
        super().__init__()
        self.path = Path(path)
        self._file = None
        self._writer = None

    def on_fit_start(self, trainer, pl_module):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["epoch", "train_loss", "val_loss", "val_recall_i2t@1",
                               "val_recall_i2t@10", "val_recall_t2i@1", "val_recall_t2i@10"])

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        row = [trainer.current_epoch]
        for key in ("train_loss", "val_loss", "val_recall_i2t@1", "val_recall_i2t@10",
                    "val_recall_t2i@1", "val_recall_t2i@10"):
            v = trainer.callback_metrics.get(key)
            row.append(float(v) if v is not None else "")
        self._writer.writerow(row)
        self._file.flush()


def _make_module(args) -> ChangeLightningModule:
    return ChangeLightningModule(
        init_ckpt=args.init_ckpt,
        st_num_layers=args.st_num_layers,
        st_num_heads=args.st_num_heads,
        st_ff_dim=args.st_ff_dim,
        st_dropout=args.st_dropout,
        freeze_base=args.freeze_base,
        base_proj_type=args.base_proj_type,
        base_proj_layers=args.base_proj_layers,
        base_proj_heads=args.base_proj_heads,
        base_proj_ff=args.base_proj_ff,
        learning_rate=args.learning_rate,
        base_learning_rate=args.base_learning_rate,
        warmup_steps=args.warmup_steps,
    )


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init_ckpt",
                    default="/home/susanket/esri-vlm/esri-vlm/final-stage1/checkpoints/epoch=345-step=2043822.ckpt",
                    help="stage-1 checkpoint (MLP heads) to continue pretraining")
    ap.add_argument("--emb_dir", default="/data/susanket/vlm/data-change-v2/emb",
                    help="precomputed features dir (precompute_change.py)")
    ap.add_argument("--out_dir", default=None, help="run dir for checkpoints/logs")
    ap.add_argument("--batch_size", type=int, default=512, help="pairs per GPU")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_epochs", type=int, default=25)
    ap.add_argument("--learning_rate", type=float, default=3e-4,
                    help="LR for the new spatio-temporal encoder")
    ap.add_argument("--base_learning_rate", type=float, default=5e-5,
                    help="LR for the VLM's MLP heads + SigLIP scalars (warm start)")
    ap.add_argument("--warmup_steps", type=int, default=300)
    ap.add_argument("--freeze_base", action="store_true",
                    help="freeze the base MLP heads + SigLIP scalars (original change-st recipe; "
                         "default: UNFROZEN, i.e. continue pretraining the VLM)")
    ap.add_argument("--base_proj_type", default="mlp", choices=["mlp", "transformer_image"],
                    help="base projection head recipe (must match init_ckpt)")
    ap.add_argument("--base_proj_layers", type=int, default=2)
    ap.add_argument("--base_proj_heads", type=int, default=8)
    ap.add_argument("--base_proj_ff", type=int, default=1024)
    ap.add_argument("--st_num_layers", type=int, default=4)
    ap.add_argument("--st_num_heads", type=int, default=8)
    ap.add_argument("--st_ff_dim", type=int, default=1024)
    ap.add_argument("--st_dropout", type=float, default=0.0)
    ap.add_argument("--early_stop_patience", type=int, default=8,
                    help="stop after this many epochs without val_loss improvement (0 disables)")
    ap.add_argument("--devices", type=int, default=3, help="number of GPUs (1 = no DDP)")
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--wandb_offline", action="store_true")
    ap.add_argument("--no_test_eval", action="store_true", help="skip the final full-test-set evaluation")
    args = ap.parse_args()

    out_dir = Path(args.out_dir or f"../esri-vlm/change-st-v3-{datetime.now():%Y%m%d-%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"change-st-v3-{datetime.now():%Y%m%d-%H%M%S}"

    dm = ChangeDataModule(args.emb_dir, args.batch_size, args.num_workers)
    model = _make_module(args)

    ckpts = ModelCheckpoint(dirpath=out_dir / "checkpoints", monitor="val_loss", mode="min",
                            save_top_k=5, save_last=True)
    callbacks: List[Callback] = [
        ckpts,
        MetricsCSVCallback(str(out_dir / "metrics.csv")),
    ]
    if args.early_stop_patience > 0:
        callbacks.append(EarlyStopping(monitor="val_loss", mode="min",
                                       patience=args.early_stop_patience))

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    logger = None
    if not args.no_wandb:
        if local_rank == 0:
            from lightning.pytorch.loggers import WandbLogger
            logger = WandbLogger(
                project="esri-vlm",
                name=run_name,
                tags=["change", "spatiotemporal", "siglip", "rsrcc-change",
                      "final-stage1", "mlp-unfrozen" if not args.freeze_base else "base-frozen",
                      f"st{args.st_num_layers}L"],
                offline=args.wandb_offline,
                dir=str(out_dir / "wandb"),
            )
            hparams = {f"model/{k}": v for k, v in dict(model.hparams).items()}
            hparams.update({
                "data/emb_dir": args.emb_dir, "data/batch_size": args.batch_size,
                "trainer/precision": "bf16-mixed", "trainer/devices": args.devices,
                "trainer/max_epochs": args.max_epochs,
            })
            logger.log_hyperparams(hparams)
            print(f"[train] wandb run: {run_name} (project esri-vlm)")
        else:
            logger = False
            print(f"[train] rank {local_rank}: skipping wandb init (rank 0 owns the run)")
    else:
        logger = pl.loggers.CSVLogger(save_dir=str(out_dir), name="logs")

    trainer = pl.Trainer(
        accelerator="cuda",
        devices=args.devices,
        strategy="ddp" if args.devices > 1 else "auto",
        precision="bf16-mixed",
        max_epochs=args.max_epochs,
        log_every_n_steps=10,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=logger,
    )
    trainer.fit(model, dm)

    # ---- final evaluation of the best checkpoint on the held-out test split ----
    if not args.no_test_eval and trainer.is_global_zero:
        best = ckpts.best_model_path or ckpts.last_model_path
        print(f"\n[test] evaluating best checkpoint: {best}")
        final = _make_module(args)
        final.load_state_dict(torch.load(best, map_location="cpu", weights_only=False)["state_dict"])
        final.cuda().eval()
        final._fullset_retrieval(ChangePairDataset(args.emb_dir, "test"), "test")


if __name__ == "__main__":
    main()
