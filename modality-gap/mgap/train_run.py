"""E2 worker: train the CLIP-style projection heads (frozen DINOv2-vits14 + Qwen3-Emb-0.6B
backbones, whose outputs are the cached sft_feat features) on the block_07 training pool.

Two loss families (plan §2.3 / E2 temperature ablation):
  * tau  = fixed-temperature symmetric softmax contrastive (CLIP loss)  -> 6 runs
  * siglip = learnable logit_scale + logit_bias, sigmoid loss (production-style) -> 1 run

Launched with torchrun (4 GPUs).  Every run uses the same seed, data pool, batch size and
number of steps; only the temperature/loss family changes.

    torchrun --nproc_per_node=4 mgap/train_run.py --run_name tau_0.07 --tau 0.07 \
        --steps 20000 --batch 512 --lr 5e-4 --out_dir /data/.../experiment_02/checkpoints
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402
from model import build_projection  # noqa: E402  (src/model.py)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", required=True)
    p.add_argument("--loss", choices=["infonce", "siglip"], default="infonce")
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--steps", type=int, default=C.E2_STEPS)
    p.add_argument("--batch", type=int, default=C.E2_BATCH)
    p.add_argument("--lr", type=float, default=C.E2_LR)
    p.add_argument("--wd", type=float, default=C.E2_WD)
    p.add_argument("--warmup", type=int, default=C.E2_WARMUP)
    p.add_argument("--min_lr_ratio", type=float, default=C.E2_MIN_LR_RATIO)
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--progress_points", type=int, nargs="+", default=C.PROGRESS_POINTS)
    return p.parse_args()


def build_model(args, device):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    proj_type = "mlp"
    kw = dict(projection_type=proj_type, dropout=0.0, num_layers=1, num_heads=8, ff_dim=1024)
    img_proj = build_projection(384, C.EMBED_DIM, **kw).to(device)
    txt_proj = build_projection(1024, C.EMBED_DIM, **kw).to(device)
    if args.loss == "infonce":
        scale = torch.tensor(math.log(1.0 / args.tau), device=device)  # fixed, not a parameter
        bias = None
    else:  # siglip: learnable scale + bias (production-style), init tau=0.07 / bias=-10
        scale = torch.nn.Parameter(torch.tensor(math.log(1.0 / args.tau), device=device))
        bias = torch.nn.Parameter(torch.tensor(-10.0, device=device))
    return img_proj, txt_proj, scale, bias


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        f = step / max(1, args.warmup)
    else:
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        f = args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return args.lr * f


def main() -> None:
    args = parse_args()
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    img_proj, txt_proj, scale, bias = build_model(args, device)
    params = [p for m in (img_proj, txt_proj) for p in m.parameters() if p.requires_grad]
    if bias is not None:
        params += [scale, bias]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=args.wd)

    # ---- data: fixed pool D (block_07, excludes analysis subsets), global seeded order,
    # ---- rank-r takes every r-th index (deterministic across runs).
    subsets = dict(np.load(C.COMMON / "subsets.npz"))
    pool = subsets["D"]
    order = np.random.permutation(len(pool))          # seeded by np.random.seed above
    my_rows = pool[order[rank::world]]
    img_f = np.load(f"{C.SFT_FEAT}/image.npy", mmap_mode="r")
    txt_f = np.load(f"{C.SFT_FEAT}/text.npy", mmap_mode="r")

    out_root = Path(args.out_dir) / args.run_name
    out_root.mkdir(parents=True, exist_ok=True)

    if rank == 0:
        with open(out_root / "run_config.json", "w") as f:
            json.dump(vars(args) | {"world": world, "pool": int(len(pool))}, f, indent=2)

    # DDP wrap (replicas identical by construction; broadcast from rank 0 for safety)
    img_proj = DDP(img_proj, device_ids=[rank])
    txt_proj = DDP(txt_proj, device_ids=[rank])

    def save(pct: int) -> None:
        st = {
            "image_proj": img_proj.module.state_dict(),
            "text_proj": txt_proj.module.state_dict(),
            "logit_scale": scale.detach().cpu(),
            "logit_bias": bias.detach().cpu() if bias is not None else None,
            "step": step,
            "tau": args.tau if args.loss == "infonce" else None,
            "loss_family": args.loss,
            "run": args.run_name,
        }
        torch.save(st, out_root / f"p{pct:03d}.ckpt")

    log_path = out_root / "log.jsonl"
    step = 0
    save(0)  # initialization checkpoint
    t0 = time.time()
    arange = torch.arange(args.batch, device=device)
    while step < args.steps:
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)

        start = (step * args.batch) % len(my_rows)
        sel = np.take(my_rows, (start + np.arange(args.batch)) % len(my_rows))
        img = torch.from_numpy(np.asarray(img_f[sel], dtype=np.float32)).to(device, non_blocking=True)
        txt = torch.from_numpy(np.asarray(txt_f[sel], dtype=np.float32)).to(device, non_blocking=True)

        z_img = F.normalize(img_proj(img), dim=-1)
        z_txt = F.normalize(txt_proj(txt), dim=-1)
        sim = z_img @ z_txt.T

        if args.loss == "infonce":
            logits = sim / args.tau
            loss = 0.5 * (F.cross_entropy(logits, arange) + F.cross_entropy(logits.T, arange))
        else:
            y = 2.0 * torch.eye(args.batch, device=device) - 1.0
            z = scale.exp() * sim + (bias if bias is not None else 0.0)
            loss = -F.logsigmoid(y * z).sum() / args.batch

        if not torch.isfinite(loss):
            loss = 0.0 * z_img.sum()
        loss.backward()
        opt.step()

        if rank == 0 and (step % 200 == 0 or step + 1 >= args.steps):
            rec = {"step": step, "loss": float(loss.detach().cpu()),
                   "lr": opt.param_groups[0]["lr"],
                   "diag_sim": float(sim.diagonal().mean().detach().cpu())}
            if bias is not None:
                rec["logit_scale"] = float(scale.detach().cpu())
                rec["logit_bias"] = float(bias.detach().cpu())
            rec["tau_effective"] = float(np.exp(-rec.get("logit_scale", math.log(1 / args.tau))))
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

        step += 1
        pct = int(100 * step / args.steps)
        if pct in args.progress_points and pct > 0 and (step == args.steps or
                int(100 * (step - 1) / args.steps) not in args.progress_points):
            save(pct)
        if rank == 0 and step % 2000 == 0:
            print(f"[{args.run_name}] step {step}/{args.steps} "
                  f"({100*step/args.steps:.0f}%) loss={float(loss):.4f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
        dist.barrier()

    if rank == 0:
        print(f"[{args.run_name}] done in {time.time()-t0:.0f}s", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
