#!/usr/bin/env python3
"""Re-encode datav2 images with DINOv2 ViT-L/14 -> fp16 (257, 1024) shard files.

Pipeline (per GPU process):
  * A multiprocessing.Pool decodes/resizes images in parallel workers (overlapped with the GPU
    forward via apply_async), reading image bytes from /data/susanket/vlm/datav2/image-XX.parquet.
  * The main process runs DINOv2 ViT-L/14 (CLS + 256 patches, 224x224, ImageNet norm, fp16).
  * Embeddings (257, 1024) fp16 accumulate in a RAM shard buffer, flushed to
    `--out_dir/shard_XXXX.npy` every `--shard_size` images.
  * A manifest fragment (file_name -> [shard_id, offset]) is written for this process.

Run as ONE process per GPU, each handling a disjoint set of sources and a contiguous range of
global shard ids. Together they produce one ordered shard sequence + a merged manifest.

  GPU A: image-00,01,02     shards 0..29
  GPU B: image-03,04,05,06  shards 30..60
"""
from __future__ import annotations
import os, io, json, time, argparse
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from multiprocessing import Pool

SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DIM = 1024          # DINOv2 ViT-L/14 feature dim
N_TOKENS = 257      # 1 CLS + 256 patches


def load_dino_l(device):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", pretrained=True)
    return model.eval().to(device, torch.float16)


def decode_one(b: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR),
                      dtype=np.uint8)  # (224, 224, 3)


def decode_chunk(chunk):
    bl, nl = chunk
    imgs = np.stack([decode_one(b) for b in bl], axis=0)  # (B, 224, 224, 3) u8
    return imgs, nl


def read_source(path):
    t = pq.ParquetFile(path).read(columns=["image_bytes", "file_name"])
    return t.column("image_bytes").to_pylist(), t.column("file_name").to_pylist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--shard_start", type=int, default=0)
    ap.add_argument("--shard_size", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--src_dir", default="/data/susanket/vlm/datav2")
    ap.add_argument("--out_dir", default="/data/susanket/vlm/datav2/image-l")
    ap.add_argument("--manifest_out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    device = torch.device("cuda:0")
    print(f"[reenc] loading DINOv2-L/14 on {device} ...", flush=True)
    model = load_dino_l(device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    os.makedirs(a.out_dir, exist_ok=True)
    sources = a.sources.split(",")

    shard_arr = np.empty((a.shard_size, N_TOKENS, DIM), dtype=np.float16)
    shard_names = [None] * a.shard_size
    pos = 0
    shard_id = a.shard_start
    manifest: dict[str, list[int]] = {}
    done = 0
    t_start = time.time()

    def flush(full: bool):
        nonlocal shard_arr, shard_names, pos, shard_id
        n = a.shard_size if full else pos
        if n == 0:
            return
        path = f"{a.out_dir}/shard_{shard_id:04d}.npy"
        if not (os.path.exists(path) and os.path.getsize(path) > 1000):
            np.save(path, shard_arr[:n])
        for i in range(n):
            manifest[shard_names[i]] = [shard_id, i]
        print(f"[reenc]   shard {shard_id}: {n} imgs -> {path}", flush=True)
        shard_arr = np.empty((a.shard_size, N_TOKENS, DIM), dtype=np.float16)
        shard_names = [None] * a.shard_size
        pos = 0
        shard_id += 1

    def add(emb: np.ndarray, names: list[str]):
        nonlocal pos
        n = emb.shape[0]; i = 0
        while i < n:
            if pos == a.shard_size:
                flush(full=True)
            take = min(a.shard_size - pos, n - i)
            shard_arr[pos:pos + take] = emb[i:i + take]
            shard_names[pos:pos + take] = names[i:i + take]
            pos += take; i += take

    pool = Pool(a.num_workers)
    B = a.batch
    for src in sources:
        f = f"{a.src_dir}/{src}.parquet"
        print(f"[reenc] === {src}: reading source ===", flush=True)
        bytes_list, names_list = read_source(f)
        n = len(bytes_list)
        if a.limit:
            n = min(n, max(0, a.limit - done))
            bytes_list, names_list = bytes_list[:n], names_list[:n]
        chunks = [(bytes_list[i:i + B], names_list[i:i + B]) for i in range(0, n, B)]
        # submit a bounded window of decode tasks, get results in order, forward on GPU
        window = a.num_workers * 2
        pending = []
        for i in range(min(window, len(chunks))):
            pending.append(pool.apply_async(decode_chunk, [chunks[i]]))
        next_i = min(window, len(chunks))
        while pending:
            r = pending.pop(0).get()          # next decoded batch (in order)
            imgs, names = r
            x = torch.from_numpy(np.ascontiguousarray(imgs)).to(device).permute(0, 3, 1, 2) \
                .float() / 255.0
            x = ((x - mean) / std).to(torch.float16)
            with torch.inference_mode():
                out = model.forward_features(x)
            cat = torch.cat([out["x_norm_clstoken"].unsqueeze(1), out["x_norm_patchtokens"]], dim=1)
            emb = cat.float().cpu().numpy()
            del x, imgs
            add(emb, names)
            del emb
            done += len(names)
            if next_i < len(chunks):
                pending.append(pool.apply_async(decode_chunk, [chunks[next_i]]))
                next_i += 1
            if a.limit and done >= a.limit:
                # cancel remaining pending
                for p in pending:
                    p._job = None
                pending = []
                break
            rate = done / max(time.time() - t_start, 1e-6)
            print(f"[reenc]   {src} {done:,} imgs  {rate:,.0f} img/s  (shard {shard_id}, pos {pos})", flush=True)
        del bytes_list, names_list, chunks
        torch.cuda.empty_cache()
        if a.limit and done >= a.limit:
            break
    pool.close(); pool.join()
    flush(full=False)

    with open(a.manifest_out, "w") as fh:
        json.dump(manifest, fh)
    dt = time.time() - t_start
    print(f"[reenc] DONE {done:,} images in {dt/60:.1f} min  manifest={a.manifest_out} ({len(manifest)} entries)", flush=True)


if __name__ == "__main__":
    main()
