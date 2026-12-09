#!/usr/bin/env python3
"""Fine-tune ONLY the two MLP projection heads (image + text) on RISBench.

Continues the stage-1 esri-vlm checkpoint on the small RISBench (guneetmutreja/RISBench)
referring-segmentation set. The DINOv2 + Qwen3-Embedding towers stay frozen (their
embeddings are precomputed once by ``preprocess/risbench_prep.py``), and the objective is
a *region CLIP* only, exactly as requested:

    masked patches  <->  their phrase,   in-batch negatives,   both directions
        w_region       patch -> text   (masked-region embedding vs. its phrase, all others negative)
        w_region_t2i   text  -> patch  (the reverse direction, single-positive)

Every other objective (global / translated / dense / keywords / counterfactual / geometry)
is switched off, so with all those weights at 0 the total loss is *exactly*
``region + region_t2i`` (verified by tracing ``CLIPLightningModule.calculate_losses``).

GPU policy
----------
Run with ``CUDA_VISIBLE_DEVICES=1,2`` so the two free GPUs are used for training and
physical GPU 0 (the user's LLM server) is never touched. ``main.py`` / ``model.py`` only
``os.environ.setdefault(...)`` the device list, so the exported value wins.
"""
from __future__ import annotations

import argparse
import math
import os
from datetime import datetime
from pathlib import Path

# Importing `main` pulls in `model` / `loss` / `data` (same package). Keep it first so the
# CUDA_VISIBLE_DEVICES setdefault in those modules runs *after* the user's env is already set.
import lightning.pytorch as pl
import torch

from main import CLIPLightningModule, _load_weights_into_model
from data_risbench import RISBenchDataModule

torch.set_float32_matmul_precision("high")

INIT_CKPT = "/home/susanket/esri-vlm/esri-vlm/final-stage1/checkpoints/epoch=345-step=2043822.ckpt"
DATA_ROOT = "/data/susanket/vlm/risbench"
OUT_DIR = "/home/susanket/esri-vlm/esri-vlm/final-stage2-patch"


# --------------------------------------------------------------------------- config

def region_only_cfg(lr: float, warmup: int, weight_decay: float) -> dict:
    """Build the ``CLIPLightningModule`` kwargs: stage-1 architecture + region-CLIP-only objective.

    The architecture block (embed_dim / projection_type / tower names / dims) must match the
    stage-1 checkpoint exactly so ``load_state_dict(strict=True)`` succeeds; only the loss
    weights and the optimiser schedule differ from stage-1 (this is a small fine-tune).
    """
    return dict(
        # ---- frozen towers: precomputed embeddings, backbones are NOT loaded ----
        text_model_name="Qwen/Qwen3-Embedding-0.6B",
        image_model_name="dinov2_vits14",
        text_pooling="last_eos",
        freeze_text_tower=True,
        freeze_image_tower=True,
        precomputed_image=True,
        precomputed_text=True,
        # ---- shared space (must match the stage-1 checkpoint exactly) ----
        embed_dim=256,
        projection_type="mlp",
        projection_dropout=0.0,
        projection_num_layers=1,
        projection_num_heads=8,
        projection_ff_dim=1024,
        image_resolution=224,
        vision_patch_size=14,
        context_length=256,
        # ---- optimiser (small fine-tune: lower LR, short warmup) ----
        learning_rate=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup,
        # ---- objective: region CLIP only ----
        loss_type="siglip",
        use_mrl=False,
        mrl_dims=[64, 128, 256],
        use_masks=True,
        use_hard_negatives=False,
        use_keywords=False,
        w_global=0.0,
        w_translated=0.0,
        w_translated_consistency=0.0,
        w_dense=0.0,
        w_dense_cap=0.0,
        w_dense_cap_cf=0.0,
        w_region=1.0,
        w_region_t2i=1.0,
        w_dense_t2i=0.0,
        w_counter=0.0,
        counter_margin=0.2,
        counter_tau=0.1,
        w_threshold=0.0,
        threshold_pos=0.5,
        threshold_neg=0.1,
        w_uniform=0.0,
        w_silhouette=0.0,
        w_relational=0.0,
        relational_pairing="perm",
        relational_squared=False,
        region_min_coverage=0.1,
        tokenizer_name="Qwen/Qwen3-Embedding-0.6B",
        text_cache_size=0,
        # ---- monitoring: gives us the in-batch region<->phrase R@K + per-objective grads ----
        monitor_every_n_steps=100,
        monitor_recall_ks=[1, 10, 50],
        monitor_grad_objectives=None,
    )


# ---------------------------------------------------------------------- diagnostics

def quick_r1(model: CLIPLightningModule, batch: dict, device: torch.device) -> tuple[float, float]:
    """In-batch region<->phrase recall@1 for one batch (i2t and t2i), for a quick sanity check."""
    model.eval()
    with torch.no_grad():
        _, patches = model.model.encode_image(batch["image_emb"].to(device), return_patches=True)
        r_emb, visible = model._region_embeddings(patches, batch["region_cov"].to(device))
        r = r_emb.reshape(r_emb.shape[0], -1)  # (B, D) single region per sample, already unit-norm
        rt = model.text_group(batch, "region_emb", "region_tokens")  # (B, D) unit-norm
        s = r @ rt.t()
        B = s.shape[0]
        ar = torch.arange(B, device=device)
        i2t_rank = (s > s[ar, ar].unsqueeze(1)).sum(1) + 1
        t2i_rank = (s > s[ar, ar].unsqueeze(0)).sum(1) + 1
        return float((i2t_rank == 1).float().mean().item()), float((t2i_rank == 1).float().mean().item())


def check_grads(model: CLIPLightningModule) -> tuple[int, int, list[str]]:
    """Return (n_params_with_grad, n_trainable, [names_with_no_grad])."""
    total = [n for n, p in model.model.named_parameters() if p.requires_grad]
    withg = [n for n, p in model.model.named_parameters() if p.requires_grad and p.grad is not None]
    nograd = [n for n in total if n not in set(withg)]
    return len(withg), len(total), nograd


# --------------------------------------------------------------------------- smoke

def smoke(a: argparse.Namespace) -> None:
    """Single-GPU forward/backward sanity check (no DDP, no wandb, no checkpoints)."""
    device = torch.device("cuda:0")  # = physical GPU 1 under CUDA_VISIBLE_DEVICES=1,2
    batch_size = min(a.batch_size, 256)

    print(f"[smoke] building region-only model (embed_dim=256, mlp, siglip) on {device}")
    model = CLIPLightningModule(**region_only_cfg(a.lr, a.warmup, a.weight_decay))
    _load_weights_into_model(model, a.init_ckpt)
    n_train = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    print(f"[smoke] loaded stage-1 weights from {a.init_ckpt}")
    print(f"[smoke] trainable params: {n_train:,} (both MLP heads + logit_scale/bias)")

    print(f"[smoke] loading RISBench data (batch_size={batch_size}) from {a.data_root}")
    dm = RISBenchDataModule(root=a.data_root, batch_size=batch_size, num_workers=a.num_workers, seed=a.seed)
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    B = batch["image_emb"].shape[0]
    print(f"[smoke] batch: image_emb {tuple(batch['image_emb'].shape)} | "
          f"region_cov {tuple(batch['region_cov'].shape)} | "
          f"region_emb {tuple(batch['region_emb'].shape)} | "
          f"region_txt {tuple(batch['region_txt'].shape)}")

    batch = {k: v.to(device) for k, v in batch.items()}
    model.to(device)
    model.train()
    total, losses, img, patches = model.common_step(batch, 0)
    total.backward()

    print(f"[smoke] total loss = {float(total):.6f}")
    for name, value in losses.items():
        print(f"        {name:14s} = {float(value):.6f}")
    n_withg, n_train, nograd = check_grads(model)
    print(f"[smoke] params with grad: {n_withg}/{n_train}" + (f"  MISSING: {nograd}" if nograd else "  (all trained)"))
    if not math.isfinite(float(total)):
        raise SystemExit("[smoke] NON-FINITE loss - aborting")
    if n_withg != n_train:
        raise SystemExit(f"[smoke] {n_train - n_withg} trainable params got no grad - aborting")
    r_i2t, r_t2i = quick_r1(model, batch, device)
    print(f"[smoke] in-batch region<->phrase R@1:  i2t={r_i2t:.3f}  t2i={r_t2i:.3f}  (B={B})")
    print("[smoke] OK - forward/backward/loss path is sound")


# --------------------------------------------------------------------------- train

def train(a: argparse.Namespace) -> None:
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"final-stage2-patch-{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print(f"[train] building region-only model (embed_dim=256, mlp, siglip)")
    model = CLIPLightningModule(**region_only_cfg(a.lr, a.warmup, a.weight_decay))
    _load_weights_into_model(model, a.init_ckpt)
    n_train = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    print(f"[train] loaded stage-1 weights from {a.init_ckpt}")
    print(f"[train] trainable params: {n_train:,} (both MLP heads + logit_scale/bias)")
    print(f"[train] objective: region + region_t2i (masked patches <-> phrase, in-batch negatives)")
    print(f"[train] lr={a.lr} warmup={a.warmup} weight_decay={a.weight_decay} "
          f"batch/GPU={a.batch_size} max_epochs={a.max_epochs}")

    dm = RISBenchDataModule(root=a.data_root, batch_size=a.batch_size, num_workers=a.num_workers,
                            seed=a.seed)

    sizes = _split_sizes(a.data_root)
    steps_per_epoch = max(1, math.ceil(sizes["train"] / a.batch_size))
    est = steps_per_epoch * a.max_epochs
    print(f"[train] ~{sizes['train']} train / {sizes['val']} val -> ~{steps_per_epoch} steps/epoch -> ~{est} total steps")

    callbacks = [
        pl.callbacks.ModelCheckpoint(
            dirpath=str(out_dir / "checkpoints"),
            filename="final-stage2-patch",
            monitor="val_loss",
            mode="min",
            save_top_k=-1,  # keep every epoch (short run); the best-val one is `best`
            save_last=True,
        )
    ]

    # Under DDP (torchrun) this script re-runs in every rank, so guard the wandb run to rank 0
    # only: otherwise each rank calls wandb.init() and creates a duplicate run.
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    is_rank0 = local_rank == 0

    logger = None
    if a.use_wandb and is_rank0:
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(
            project="esri-vlm",
            name=run_name,
            tags=["risbench", "region-clip", "final-stage2-patch", "dinov2", "qwen30.6",
                  "siglip", "mlp", "mlp-only"],
            offline=bool(a.wandb_offline),
            save_dir=str(out_dir),
            log_model=False,
        )
        hparams = {f"model/{k}": v for k, v in dict(model.hparams).items()}
        hparams.update({
            "data/batch_size": a.batch_size, "data/num_workers": a.num_workers,
            "data/root": a.data_root, "data/train_size": _split_sizes(a.data_root)["train"],
            "data/val_size": _split_sizes(a.data_root)["val"],
            "trainer/precision": "bf16-mixed", "trainer/devices": a.devices,
            "trainer/max_epochs": a.max_epochs, "trainer/lr": a.lr,
            "trainer/warmup": a.warmup, "trainer/weight_decay": a.weight_decay,
            "init_ckpt": a.init_ckpt,
        })
        logger.log_hyperparams(hparams)
        print(f"[train] wandb run: {run_name} (project esri-vlm)")
    elif a.use_wandb:
        logger = False  # non-rank-0: no logger here; rank 0 owns the single wandb run
        print(f"[train] rank {local_rank}: skipping wandb init (rank 0 owns the run)")
    else:
        logger = pl.loggers.CSVLogger(save_dir=str(out_dir), name="logs")

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=a.devices,
        strategy="ddp",
        precision="bf16-mixed",
        max_epochs=a.max_epochs,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
        default_root_dir=str(out_dir),
        num_sanity_val_steps=2,
        accumulate_grad_batches=1,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    trainer.fit(model, datamodule=dm)

    print(f"[train] DONE")
    print(f"[train] checkpoints dir: {out_dir / 'checkpoints'}")
    for f in sorted((out_dir / "checkpoints").glob("*.ckpt")):
        print(f"            - {f.name}  ({f.stat().st_size / 1e6:.1f} MB)")
    print(f"[train] in-batch region<->phrase R@K and per-objective losses/grads are in wandb "
          f"(`recall/dense_i2t@1`, `recall/dense_t2i@1`, `loss/region`, `loss/region_t2i`, ...)")


def _split_sizes(root: str) -> dict:
    import numpy as np
    out = {}
    for tag in ("train", "val"):
        p = f"{root}/{tag}_image_emb.npy"
        if os.path.isfile(p):
            out[tag] = int(np.load(p, mmap_mode="r").shape[0])
    return out


# ----------------------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init_ckpt", default=INIT_CKPT)
    ap.add_argument("--data_root", default=DATA_ROOT)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--batch_size", type=int, default=1024, help="per-GPU batch size (DDP)")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--devices", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="single-GPU forward/backward sanity check and exit")
    ap.add_argument("--use_wandb", action="store_true", default=True)
    ap.add_argument("--no_wandb", dest="use_wandb", action="store_false")
    ap.add_argument("--wandb_offline", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if not os.path.isfile(a.init_ckpt):
        raise SystemExit(f"stage-1 checkpoint not found: {a.init_ckpt}")
    for tag in ("train", "val"):
        for f in ("image_emb", "region_cov", "phrase_emb"):
            if not os.path.isfile(f"{a.data_root}/{tag}_{f}.npy"):
                raise SystemExit(f"missing precomputed array: {a.data_root}/{tag}_{f}.npy "
                                 f"(run preprocess/risbench_prep.py first)")
    if a.smoke:
        smoke(a)
    else:
        train(a)
