#!/usr/bin/env python3
"""Precompute DINOv2-ViT-L/14 (CLS + 256 patches) features for data-change-v2.

Same feature recipe as the stage-1 ``image-l/`` store (``preprocess/datav2_dino_l_reenc.py``):
224x224 bilinear resize, ImageNet mean/std, fp16 ``forward_features``,
``[x_norm_clstoken | x_norm_patchtokens]`` -> (257, 1024). So the omya10lg stage-1
checkpoint (trained on those features) sees the same token distribution.

Layout written (row ``i`` == row ``i`` of ``captions/captions_{split}.jsonl``, same
order as the existing ViT-S ``emb/`` store)::

    out_dir/{split}_{before|after}/shard_{sid:04d}.npy   (rows, 257, 1024) fp16
    out_dir/meta.json

One process per GPU pulls (split, frame, shard) units off a shared queue and writes
each shard file itself -- no two processes touch one file, and a shard whose file
already exists at the exact expected size is skipped, so the run is resumable.

    cd /home/ssarkar/esri-vlm/src-change
    python precompute_dino_l.py \
        --data_dir /data/common/ssarkar/change-detect-captions/data-change-v2 \
        --out_dir  /data/common/ssarkar/change-detect-captions/data-change-v2/image-l \
        --gpus 2,4 --batch 512 --workers 8
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from multiprocessing import JoinableQueue, Pool, get_context

import numpy as np
import torch
from PIL import Image
from numpy.lib import format as nfmt

SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DIM = 1024            # DINOv2 ViT-L/14 feature dim
N_TOKENS = 257        # 1 CLS + 256 patches
ROW_BYTES = N_TOKENS * DIM * 2
F16_DESCR = np.dtype(np.float16).str  # '<f2'


def header_size(n_rows: int) -> int:
    buf = io.BytesIO()
    nfmt.write_array_header_1_0(
        buf, {"shape": (n_rows, N_TOKENS, DIM), "fortran_order": False, "descr": F16_DESCR})
    return buf.tell()


def expected_file_size(n_rows: int) -> int:
    return header_size(n_rows) + n_rows * ROW_BYTES


def load_ids(data_dir: str, split: str, limit: int = 0) -> list:
    p = os.path.join(data_dir, "captions", f"captions_{split}.jsonl")
    with open(p, encoding="utf-8") as f:
        ids = [json.loads(line)["id"] for line in f]
    return ids[:limit] if limit else ids


def _decode(paths: list) -> np.ndarray:
    imgs = np.empty((len(paths), SIZE, SIZE, 3), dtype=np.uint8)
    for j, p in enumerate(paths):
        im = Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        imgs[j] = np.asarray(im, dtype=np.uint8)
    return imgs


def worker(rank: int, gpu: int, units: JoinableQueue, args: argparse.Namespace) -> None:
    # NOTE: workers are SPAWNED (not forked) -- a parent that has created torch's thread pool
    # (128 threads here) leaves locks held by dead threads behind in a forked child, which
    # deadlocks it on its first torch call. Spawned children start clean and load the model
    # from the local hub cache (the parent pre-downloads the weights, so no download race).
    device = torch.device(f"cuda:{gpu}")
    print(f"[precomp g{rank}] loading DINOv2-L/14 on {device} ...", flush=True)
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", pretrained=True)
    model.eval().to(device, torch.float16)
    print(f"[precomp g{rank}] model ready", flush=True)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    pool = Pool(args.workers)
    ids_cache: dict[tuple, list] = {}
    done_rows = 0
    n_shards = 0
    t_start = time.time()
    try:
        while True:
            unit = units.get()
            if unit is None:
                break  # poison pill from the parent (all units done)
            split, frame, sid, r0, r1 = unit
            n = r1 - r0
            ids = ids_cache.get(split)
            if ids is None:
                ids = ids_cache[split] = load_ids(args.data_dir, split, args.limit)
            out_path = os.path.join(args.out_dir, f"{split}_{frame}", f"shard_{sid:04d}.npy")
            if os.path.isfile(out_path) and os.path.getsize(out_path) == expected_file_size(n):
                units.task_done()
                continue  # already written (resume)
            if os.path.isfile(out_path):
                os.remove(out_path)  # partial file from a crashed run: redo
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            ok = False
            try:
                t0 = time.time()
                fh = open(out_path, "wb")
                nfmt.write_array_header_1_0(
                    fh, {"shape": (n, N_TOKENS, DIM), "fortran_order": False, "descr": F16_DESCR})
                paths = [os.path.join(args.images_dir, f"{ids[i]}_{frame}.png") for i in range(r0, r1)]
                B = args.batch
                tasks = [paths[i:i + B] for i in range(0, n, B)]

                window = min(args.workers * 2, len(tasks))
                in_flight = [pool.apply_async(_decode, (t,)) for t in tasks[:window]]
                next_i = window
                for t in range(len(tasks)):
                    imgs = in_flight.pop(0).get()
                    x = torch.from_numpy(np.ascontiguousarray(imgs)).to(device).permute(0, 3, 1, 2).float() / 255.0
                    x = ((x - mean) / std).to(torch.float16)
                    with torch.inference_mode():
                        out = model.forward_features(x)
                    cat = torch.cat([out["x_norm_clstoken"].unsqueeze(1), out["x_norm_patchtokens"]], dim=1)
                    emb16 = np.ascontiguousarray(cat.half().cpu().numpy())  # (B,257,1024) f16
                    del x, out, cat, imgs
                    fh.write(emb16)
                    del emb16
                    if next_i < len(tasks):
                        in_flight.append(pool.apply_async(_decode, (tasks[next_i],)))
                        next_i += 1
                fh.close()
                ok = True
            finally:
                units.task_done()  # never leave a unit pending (would hang the parent's q.join())
                if not ok:
                    raise

            done_rows += n
            n_shards += 1
            if n_shards % 4 == 0 or n < args.shard_size:
                dt = time.time() - t_start
                print(f"[precomp g{rank}] {split}/{frame} shard {sid:04d} done  "
                      f"({done_rows:,} rows, {done_rows/max(dt, 1e-9):,.0f} rows/s)", flush=True)
    finally:
        pool.close()
        pool.join()
        dt = time.time() - t_start
        print(f"[precomp g{rank}] finished {done_rows:,} rows in {dt/60:.1f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", required=True,
                    help="data-change-v2 root (has captions/captions_{split}.jsonl and images/)")
    ap.add_argument("--out_dir", required=True,
                    help="where to write image-l shards + meta.json")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--gpus", default="2,4", help="comma-separated GPU ids")
    ap.add_argument("--shard_size", type=int, default=131_072)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8, help="decode workers per GPU process")
    ap.add_argument("--limit", type=int, default=0, help="cap rows per split (smoke test); 0 = all")
    a = ap.parse_args()

    splits = [s for s in a.splits.split(",") if s]
    gpus = [int(g) for g in a.gpus.split(",") if g]
    a.images_dir = os.path.join(a.data_dir, "images")
    os.makedirs(a.out_dir, exist_ok=True)

    # counts per split (jsonl rows, honoring --limit)
    counts = {s: len(load_ids(a.data_dir, s, a.limit)) for s in splits}
    n_units = sum((counts[s] + a.shard_size - 1) // a.shard_size * 2 for s in splits)
    gb = sum(counts.values()) * 2 * ROW_BYTES / 2**30
    print(f"[precomp] splits={{{', '.join(f'{s}: {counts[s]:,}' for s in splits)}}}  "
          f"{n_units} shard units, ~{gb:,.0f} GB output, gpus={gpus}", flush=True)

    # Fetch the weights once in the parent (CPU) so the forked workers don't race on the download.
    print("[precomp] ensuring DINOv2-L weights are cached ...", flush=True)
    torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", pretrained=True)

    # Build the work queue (units are disjoint; each shard file is written by exactly one worker).
    ctx = get_context("spawn")  # see worker(): fork deadlocks behind the parent's torch thread pool
    q: JoinableQueue = ctx.JoinableQueue()
    for s in splits:
        n = counts[s]
        n_sh = (n + a.shard_size - 1) // a.shard_size
        for sid in range(n_sh):
            for frame in ("before", "after"):
                r0 = sid * a.shard_size
                r1 = min(n, (sid + 1) * a.shard_size)
                q.put((s, frame, sid, r0, r1))

    procs = [ctx.Process(target=worker, args=(rank, gpus[rank % len(gpus)], q, a),
                         name=f"precomp-{rank}") for rank in range(len(gpus))]
    for p in procs:
        p.start()
    q.join()  # blocks until every unit has been task_done()
    for _ in procs:
        q.put(None)  # one poison pill per worker
    for p in procs:
        p.join()
    q.close()
    dead = [f"{p.name} (exit {p.exitcode})" for p in procs if p.exitcode != 0]
    if dead:
        raise SystemExit(f"[precomp] worker(s) crashed: {dead} (re-run to resume; done shards are skipped)")

    meta = {
        "model": "dinov2_vitl14 (torch.hub, pretrained)",
        "size": SIZE,
        "mean": list(MEAN),
        "std": list(STD),
        "n_tokens": N_TOKENS,
        "dim": DIM,
        "dtype": "float16",
        "shard_size": a.shard_size,
        "frames": ["before", "after"],
        "splits": counts,
        "row_order": "row i == row i of captions/captions_{split}.jsonl",
    }
    with open(os.path.join(a.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[precomp] DONE; wrote meta.json -> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
