"""Full fine-tuning of CLIP (openai/clip-vit-large-patch14) on datav0.

Losses (all switchable via config / CLI):
  * global  - in-batch image<->dense-caption contrastive (CLIP-style)
  * cf      - margin loss: dense caption must beat the counterfactual (cf) caption
  * mask    - patch-level margin loss on object masks (fg vs bg wrt object text)

Launch (4 GPUs, the usual 2/4/5/7):
    cd /home/ssarkar/esri-vlm
    HF_HOME=/data/ssarkar/hf_cache HF_HUB_OFFLINE=1 \
    CUDA_VISIBLE_DEVICES=2,4,5,7 \
    torchrun --nproc_per_node=4 --master_port=29500 src/train.py \
        --epochs 1 --batch_size 256

Single GPU:
    HF_HOME=/data/ssarkar/hf_cache CUDA_VISIBLE_DEVICES=3 \
    python src/train.py --epochs 1 --batch_size 256

Disable a loss:  --no-use_cf   or   --w_mask 0
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

# Pin the HF cache (CLIP weights) and stay offline. MUST be set before transformers import.
os.environ.setdefault("HF_HOME", "/data/ssarkar/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer, CLIPConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import functools                                                 # noqa: E402
from config import TrainConfig                                   # noqa: E402
from data import DataV0, collate, list_blocks                    # noqa: E402
from losses import TotalLoss                                     # noqa: E402
from model import CLIP                                            # noqa: E402


def make_collate(patch_grid: int, max_tokens: int):
    """Picklable collate (module-level; lambdas are not picklable under forkserver)."""
    return functools.partial(collate, patch_grid=patch_grid, max_tokens=max_tokens)


def _worker_init(seed: int, rank: int, worker_id: int):
    torch.manual_seed(seed + rank * 1000 + worker_id)


def make_worker_init(seed: int, rank: int):
    return functools.partial(_worker_init, seed, rank)


# ---------------------------------------------------------------------------
# CLI (auto-generated from TrainConfig; bools get --flag / --no-flag pairs)
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Full CLIP fine-tuning on datav0")
    for f in dataclasses.fields(TrainConfig):
        name, default = f.name, f.default
        if isinstance(default, bool):
            g = p.add_mutually_exclusive_group()
            g.add_argument(f"--{name}", dest=name, action="store_true", default=default)
            g.add_argument(f"--no-{name}", dest=name, action="store_false")
        elif default is None:
            p.add_argument(f"--{name}", default=None)
        elif isinstance(default, (int, float)):
            p.add_argument(f"--{name}", type=type(default), default=default)
        elif isinstance(default, tuple):
            p.add_argument(f"--{name}", type=str, default=",".join(map(str, default)))
        else:
            p.add_argument(f"--{name}", type=str, default=default)
    return p


def parse_args(argv=None) -> TrainConfig:
    a = vars(build_parser().parse_args(argv))
    if a.get("blocks"):
        a["blocks"] = [s.strip() for s in a["blocks"].split(",") if s.strip()]
    if isinstance(a.get("betas"), str):
        a["betas"] = tuple(float(x) for x in a["betas"].split(","))
    return TrainConfig(**a)


# ---------------------------------------------------------------------------
# scheduler: linear warmup + cosine decay down to lr * min_lr_frac
# ---------------------------------------------------------------------------
class WarmupCosine:
    def __init__(self, optimizer, warmup: int, total: int, min_frac: float):
        self.warmup = max(1, warmup)
        self.total = max(1, total)
        self.min_frac = min_frac
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._lr_lambda)
        self._step = 0

    def _lr_lambda(self, step: int) -> float:
        if step < self.warmup:
            return (step + 1) / self.warmup
        p = min(max((step - self.warmup) / max(1, self.total - self.warmup), 0.0), 1.0)
        return self.min_frac + (1.0 - self.min_frac) * 0.5 * (1.0 + math.cos(math.pi * p))

    def step(self):
        self.scheduler.step()
        self._step += 1

    @property
    def lr(self) -> float:
        return self.scheduler.get_last_lr()[0]


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def _recall_at_k(sim: torch.Tensor, k: int) -> float:
    k = min(k, sim.size(1))
    topk = sim.topk(k, dim=1).indices
    hits = (topk == torch.arange(sim.size(0), device=sim.device)[:, None]).any(dim=1)
    return hits.float().mean().item()


@torch.no_grad()
def validate(core: CLIP, val_ds: DataV0, cfg: TrainConfig, device) -> dict:
    """Global R@1/5 (i2t & t2i), cf-win rate on a held-out slice."""
    core.eval()
    loader = DataLoader(
        val_ds, batch_size=min(64, val_ds.__len__()), shuffle=False, num_workers=0,
        collate_fn=make_collate(val_ds.patch_grid, val_ds.max_tokens),
    )
    imgs, txts, cfs = [], [], []
    for batch in loader:
        px = batch["pixels"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img, _ = core.images(px)
            txt = core.text(batch["ids"].to(device))
            cf = core.text(batch["cf_ids"].to(device))
        imgs.append(img.float().cpu())
        txts.append(txt.float().cpu())
        cfs.append(cf.float().cpu())

    img_all = torch.cat(imgs)
    txt_all = torch.cat(txts)
    cf_all = torch.cat(cfs)
    sim = img_all @ txt_all.t()

    s_dense = (img_all * txt_all).sum(-1)
    s_cf = (img_all * cf_all).sum(-1)
    out = {
        "val/r@1_i2t": round(_recall_at_k(sim, 1), 4),
        "val/r@5_i2t": round(_recall_at_k(sim, 5), 4),
        "val/r@1_t2i": round(_recall_at_k(sim.t(), 1), 4),
        "val/cf_win_rate": round((s_dense > s_cf).float().mean().item(), 4),
        "val/n_samples": int(sim.size(0)),
    }
    core.train()
    return out


# ---------------------------------------------------------------------------
# checkpointing / logging
# ---------------------------------------------------------------------------
def save_checkpoint(path: str, core: CLIP, optimizer, step: int, epoch: int, cfg: TrainConfig):
    state = {
        "step": step,
        "epoch": epoch,
        "config": cfg.to_dict(),
        "model": core.state_dict(),
        "optimizer": optimizer.state_dict(),
        "logit_scale": float(core.model.logit_scale.detach().cpu()),
    }
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def prune_old(ckpt_dir: str, keep: int):
    if not keep:
        return
    files = sorted(Path(ckpt_dir).glob("step*.ckpt"), key=lambda p: int(p.stem.split("=")[-1]))
    for f in files[:-keep] if len(files) > keep else []:
        f.unlink(missing_ok=True)


def log_line(path: str, rank: int, payload: dict):
    if rank != 0:
        return
    with open(path, "a") as fh:
        fh.write(json.dumps(payload) + "\n")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    cfg = parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    ddp = world > 1 and torch.cuda.is_available()

    torch.manual_seed(cfg.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if ddp:
        dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    out_dir = Path(cfg.out)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data -----------------------------------------------------------
    all_blocks = list_blocks(cfg.data_root)
    train_blocks = cfg.blocks or [b for b in all_blocks if b != cfg.val_block]
    assert train_blocks, f"no training blocks found under {cfg.data_root}"
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    _patch = CLIPConfig.from_pretrained(cfg.model_name).vision_config.patch_size
    patch_grid = cfg.image_size // _patch  # ViT-L/14 @224 -> 16

    train_ds = DataV0(
        cfg.data_root, train_blocks, tokenizer,
        image_size=cfg.image_size, caption_max_tokens=cfg.caption_max_tokens,
        patch_grid=patch_grid, use_masks=cfg.use_mask, row_group_cache=cfg.row_group_cache,
    )
    val_ds = None
    if cfg.val_block and cfg.val_block in all_blocks:
        val_ds = DataV0(
            cfg.data_root, [cfg.val_block], tokenizer,
            image_size=cfg.image_size, caption_max_tokens=cfg.caption_max_tokens,
            patch_grid=patch_grid, use_masks=cfg.use_mask, row_group_cache=cfg.row_group_cache,
            max_rows=cfg.val_samples,
        )

    dl_kwargs = dict(
        batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True,
        drop_last=True, persistent_workers=cfg.num_workers > 0,
        worker_init_fn=make_worker_init(cfg.seed, rank),
        collate_fn=make_collate(patch_grid, cfg.caption_max_tokens),
    )
    if ddp:
        sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True)
        train_loader = DataLoader(train_ds, sampler=sampler, **dl_kwargs)
    else:
        sampler = None
        train_loader = DataLoader(train_ds, shuffle=True, **dl_kwargs)

    # ---- model ----------------------------------------------------------
    core = CLIP(cfg.model_name, freeze_vision=cfg.freeze_vision, freeze_text=cfg.freeze_text).to(device)
    n_train = sum(p.numel() for p in core.parameters() if p.requires_grad)
    if rank == 0:
        print(f"[cfg] {json.dumps(cfg.to_dict(), indent=2)}", flush=True)
        print(f"[model] {cfg.model_name} | trainable {n_train / 1e6:.1f}M | embed_dim={core.embed_dim} "
              f"| patch_grid={core.patch_grid} | train blocks={train_blocks}", flush=True)

    loss_fn = TotalLoss(cfg, core.logit_scale)
    optimizer = torch.optim.AdamW(core.param_groups(cfg.weight_decay), lr=cfg.lr, betas=cfg.betas)

    steps_per_epoch = max(1, len(train_loader) // cfg.grad_accum)
    total_steps = cfg.max_steps if cfg.max_steps > 0 else steps_per_epoch * max(1, cfg.epochs)
    sched = WarmupCosine(optimizer, cfg.warmup_steps, total_steps, cfg.min_lr_frac)

    # ---- resume ---------------------------------------------------------
    start_step = 0
    if cfg.resume:
        state = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        core.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state.get("step", 0))
        if rank == 0:
            print(f"[resume] from {cfg.resume} at step {start_step}", flush=True)

    if ddp:
        model = DDP(core, device_ids=[local_rank], find_unused_parameters=True)
    else:
        model = core

    # ---- training loop --------------------------------------------------
    metrics_path = str(out_dir / "metrics.jsonl")
    ckpt_dir = str(out_dir / "checkpoints")
    model.train()
    step = start_step
    epoch = 0
    running: dict = {}
    t0 = time.time()
    stop = False

    while not stop:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in train_loader:
            pixels = batch["pixels"].to(device, non_blocking=True)
            ids = batch["ids"].to(device, non_blocking=True)
            cf_ids = batch["cf_ids"].to(device, non_blocking=True)
            masks = batch["masks"].to(device, non_blocking=True)
            obj_ids = batch["obj_ids"].to(device, non_blocking=True)
            has_mask = batch["has_mask"].to(device, non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                img, patches = core.images(pixels)
                txt = core.text(ids)
                cf_txt = core.text(cf_ids)
                obj_emb = core.text(obj_ids) if (cfg.use_mask and obj_ids.size(1) > 0) else None
                loss, parts = loss_fn(img, patches, txt, cf_txt, masks, obj_emb, has_mask)
            (loss / cfg.grad_accum).backward()

            for k, v in parts.items():
                running[k] = running.get(k, 0.0) + float(v)
            running["total"] = running.get("total", 0.0) + float(loss)

            if (step + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in core.parameters() if p.requires_grad], cfg.grad_clip)
                optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if rank == 0 and step % cfg.log_every == 0:
                    it = cfg.log_every * cfg.grad_accum * world
                    sps = it / max(time.time() - t0, 1e-9)
                    avg = {k: v / cfg.log_every for k, v in running.items()}
                    print(f"step {step}/{total_steps} | "
                          + " ".join(f"{k}={v:.4f}" for k, v in avg.items())
                          + f" | lr={sched.lr:.2e} | {sps:.1f} it/s", flush=True)
                    log_line(metrics_path, rank, {"step": step, **avg, "lr": sched.lr})
                    running = {}
                    t0 = time.time()

                if rank == 0 and cfg.val_every_steps and step % cfg.val_every_steps == 0 and val_ds is not None:
                    v = validate(core, val_ds, cfg, device)
                    print(f"[val@{step}] {v}", flush=True)
                    log_line(metrics_path, rank, {"step": step, **v})

                if rank == 0 and cfg.save_every_steps and step % cfg.save_every_steps == 0:
                    os.makedirs(ckpt_dir, exist_ok=True)
                    save_checkpoint(os.path.join(ckpt_dir, f"step={step}.ckpt"), core, optimizer, step, epoch, cfg)
                    prune_old(ckpt_dir, cfg.keep_last_n)

                if step >= total_steps:
                    stop = True
                    break

        epoch += 1
        if rank == 0:
            os.makedirs(ckpt_dir, exist_ok=True)
            save_checkpoint(os.path.join(ckpt_dir, f"step={step}.ckpt"), core, optimizer, step, epoch, cfg)
            save_checkpoint(os.path.join(ckpt_dir, "last.ckpt"), core, optimizer, step, epoch, cfg)
            prune_old(ckpt_dir, cfg.keep_last_n)
            if val_ds is not None:
                v = validate(core, val_ds, cfg, device)
                print(f"[val@epoch{epoch}] {v}", flush=True)
                log_line(metrics_path, rank, {"step": step, "epoch": epoch, **v})
        model.train()
        if epoch >= cfg.epochs and cfg.max_steps == 0:
            stop = True

    if rank == 0:
        print(f"[done] step {step} | checkpoints under {ckpt_dir}", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
