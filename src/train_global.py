#!/usr/bin/env python3
"""Fine-tune ONLY the two MLP projection heads (image + text) on the sft2 GLOBAL dataset.

Continues the stage-1 esri-vlm checkpoint. The DINOv2 + Qwen3-Embedding towers stay frozen
(precomputed embeddings, from ``preprocess/sft2_global_prep.py``), and the objective is the
GLOBAL image<->caption CLIP only:

    image CLS  <->  caption,   in-batch negatives,   both directions
        w_global   image CLS vs. its caption (diagonal positive), all other in-batch
                   captions as negatives; the text->image direction is the same logits.

Every other objective (region/patch, dense, keywords, translated, counterfactual, geometry)
is switched off, so the total loss is *exactly* the single global SigLIP term.

GPU policy: run with ``CUDA_VISIBLE_DEVICES=1,2`` (GPUs 1 & 2; GPU 0 is the user's LLM
server and must stay untouched).
"""
from __future__ import annotations
import argparse, math, os
from datetime import datetime
from pathlib import Path

import lightning.pytorch as pl
import torch

from main import CLIPLightningModule, _load_weights_into_model
from data_global import GlobalDataModule

torch.set_float32_matmul_precision("high")

INIT_CKPT = "/home/susanket/esri-vlm/esri-vlm/final-stage1/checkpoints/epoch=345-step=2043822.ckpt"
DATA_ROOT = "/data/susanket/vlm/sft2-global"
OUT_DIR = "/home/susanket/esri-vlm/esri-vlm/final-stage2-global"


def global_cfg(lr: float, warmup: int, weight_decay: float) -> dict:
    """stage-1 architecture (matches the checkpoint) + GLOBAL image<->caption objective only."""
    return dict(
        # ---- frozen towers: precomputed embeddings, backbones NOT loaded ----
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
        # ---- optimiser ----
        learning_rate=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup,
        # ---- objective: GLOBAL image<->caption only ----
        loss_type="siglip",
        use_mrl=False,
        mrl_dims=[64, 128, 256],
        use_masks=False,
        use_hard_negatives=False,
        use_keywords=False,
        w_global=1.0,
        w_translated=0.0,
        w_translated_consistency=0.0,
        w_dense=0.0,
        w_dense_cap=0.0,
        w_dense_cap_cf=0.0,
        w_region=0.0,
        w_region_t2i=0.0,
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
        monitor_every_n_steps=100,
        monitor_recall_ks=[1, 10, 50],
        monitor_grad_objectives=None,
    )


def quick_r1(model: CLIPLightningModule, batch: dict, device: torch.device):
    """In-batch image<->caption recall@1 for one batch (i2t and t2i), sanity check."""
    model.eval()
    with torch.no_grad():
        cls = model.model.encode_image(batch["image_emb"].to(device))
        img = torch.nn.functional.normalize(cls, dim=-1)
        txt = model.text_group(batch, "global_emb", "global_tokens")
        s = img @ txt.t()
        B = s.shape[0]
        ar = torch.arange(B, device=device)
        i2t_rank = (s > s[ar, ar].unsqueeze(1)).sum(1) + 1
        t2i_rank = (s > s[ar, ar].unsqueeze(0)).sum(1) + 1
        return float((i2t_rank == 1).float().mean().item()), float((t2i_rank == 1).float().mean().item())


def check_grads(model: CLIPLightningModule):
    total = [n for n, p in model.model.named_parameters() if p.requires_grad]
    withg = [n for n, p in model.model.named_parameters() if p.requires_grad and p.grad is not None]
    return len(withg), len(total), [n for n in total if n not in set(withg)]


def _split_sizes(root: str) -> dict:
    import numpy as np
    out = {}
    for tag in ("train", "val"):
        p = f"{root}/{tag}_cls_emb.npy"
        if os.path.isfile(p):
            out[tag] = int(np.load(p, mmap_mode="r").shape[0])
    return out


def smoke(a: argparse.Namespace) -> None:
    device = torch.device("cuda:0")  # = physical GPU 1 under CUDA_VISIBLE_DEVICES=1,2
    batch_size = min(a.batch_size, 512)
    print(f"[smoke] building global model (embed_dim=256, mlp, siglip) on {device}")
    model = CLIPLightningModule(**global_cfg(a.lr, a.warmup, a.weight_decay))
    _load_weights_into_model(model, a.init_ckpt)
    n_train = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    print(f"[smoke] loaded stage-1 weights; trainable params: {n_train:,}")
    dm = GlobalDataModule(root=a.data_root, batch_size=batch_size, num_workers=a.num_workers, seed=a.seed)
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    B = batch["image_emb"].shape[0]
    print(f"[smoke] batch: image_emb {tuple(batch['image_emb'].shape)} | "
          f"global_emb {tuple(batch['global_emb'].shape)}")
    batch = {k: v.to(device) for k, v in batch.items()}
    model.to(device); model.train()
    total, losses, img, _ = model.common_step(batch, 0)
    total.backward()
    print(f"[smoke] total loss = {float(total):.6f}")
    for name, value in losses.items():
        print(f"        {name:14s} = {float(value):.6f}")
    n_withg, n_train_, nograd = check_grads(model)
    print(f"[smoke] params with grad: {n_withg}/{n_train_}" + (f"  MISSING: {nograd}" if nograd else "  (all trained)"))
    if not math.isfinite(float(total)):
        raise SystemExit("[smoke] NON-FINITE loss")
    if n_withg != n_train_:
        raise SystemExit(f"[smoke] {n_train_ - n_withg} params got no grad")
    r_i2t, r_t2i = quick_r1(model, batch, device)
    print(f"[smoke] in-batch image<->caption R@1: i2t={r_i2t:.3f} t2i={r_t2i:.3f} (B={B})")
    print("[smoke] OK - forward/backward/loss path is sound")


def train(a: argparse.Namespace) -> None:
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"final-stage2-global-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print("[train] building global model (embed_dim=256, mlp, siglip)")
    model = CLIPLightningModule(**global_cfg(a.lr, a.warmup, a.weight_decay))
    _load_weights_into_model(model, a.init_ckpt)
    n_train = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    print(f"[train] loaded stage-1 weights from {a.init_ckpt}")
    print(f"[train] trainable params: {n_train:,} (both MLP heads + logit_scale/bias)")
    print(f"[train] objective: GLOBAL image<->caption (in-batch negatives)")
    print(f"[train] lr={a.lr} warmup={a.warmup} weight_decay={a.weight_decay} "
          f"batch/GPU={a.batch_size} max_epochs={a.max_epochs}")
    dm = GlobalDataModule(root=a.data_root, batch_size=a.batch_size, num_workers=a.num_workers, seed=a.seed)
    sizes = _split_sizes(a.data_root)
    steps_per_epoch = max(1, math.ceil(sizes["train"] / a.batch_size))
    print(f"[train] ~{sizes['train']} train / {sizes['val']} val -> ~{steps_per_epoch} steps/epoch -> "
          f"~{steps_per_epoch * a.max_epochs} total steps")

    callbacks = [pl.callbacks.ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints"), filename="final-stage2-global",
        monitor="val_loss", mode="min", save_top_k=1, save_last=True)]

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    logger = None
    if a.use_wandb and local_rank == 0:
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(project="esri-vlm", name=run_name,
            tags=["sft2", "global", "final-stage2-global", "dinov2", "qwen30.6", "siglip", "mlp-only"],
            offline=bool(a.wandb_offline), save_dir=str(out_dir), log_model=False)
        hparams = {f"model/{k}": v for k, v in dict(model.hparams).items()}
        hparams.update({"data/batch_size": a.batch_size, "data/train_size": sizes["train"],
                        "data/val_size": sizes["val"], "data/root": a.data_root,
                        "trainer/precision": "bf16-mixed", "trainer/devices": a.devices,
                        "trainer/max_epochs": a.max_epochs, "trainer/lr": a.lr,
                        "trainer/warmup": a.warmup, "trainer/weight_decay": a.weight_decay,
                        "init_ckpt": a.init_ckpt})
        logger.log_hyperparams(hparams)
        print(f"[train] wandb run: {run_name} (project esri-vlm)")
    elif a.use_wandb:
        logger = False
        print(f"[train] rank {local_rank}: skipping wandb init (rank 0 owns the run)")
    else:
        logger = pl.loggers.CSVLogger(save_dir=str(out_dir), name="logs")

    trainer = pl.Trainer(accelerator="gpu", devices=a.devices, strategy="ddp", precision="bf16-mixed",
                         max_epochs=a.max_epochs, callbacks=callbacks, logger=logger,
                         log_every_n_steps=10, default_root_dir=str(out_dir), num_sanity_val_steps=2,
                         accumulate_grad_batches=1, enable_progress_bar=True, enable_model_summary=True)
    trainer.fit(model, datamodule=dm)
    print("[train] DONE")
    print(f"[train] checkpoints dir: {out_dir / 'checkpoints'}")
    for f in sorted((out_dir / "checkpoints").glob("*.ckpt")):
        print(f"            - {f.name}  ({f.stat().st_size / 1e6:.1f} MB)")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init_ckpt", default=INIT_CKPT)
    ap.add_argument("--data_root", default=DATA_ROOT)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--batch_size", type=int, default=4096, help="per-GPU batch size (DDP)")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--devices", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--use_wandb", action="store_true", default=True)
    ap.add_argument("--no_wandb", dest="use_wandb", action="store_false")
    ap.add_argument("--wandb_offline", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if not os.path.isfile(a.init_ckpt):
        raise SystemExit(f"stage-1 checkpoint not found: {a.init_ckpt}")
    for tag in ("train", "val"):
        for f in ("cls_emb", "txt_emb"):
            if not os.path.isfile(f"{a.data_root}/{tag}_{f}.npy"):
                raise SystemExit(f"missing precomputed array: {a.data_root}/{tag}_{f}.npy "
                                 f"(run preprocess/sft2_global_prep.py first)")
    smoke(a) if a.smoke else train(a)
