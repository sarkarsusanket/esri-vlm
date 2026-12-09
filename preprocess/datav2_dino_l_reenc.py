#!/usr/bin/env python3
"""Re-encode datav2 images with DINOv2 ViT-L/14 -> fp16 (N, 257, 1024) shard files.

Pipeline (one process per GPU):
  * A multiprocessing.Pool decodes/resizes image batches in parallel workers, kept ahead of the
    GPU via a bounded apply_async window (so decode overlaps the forward).
  * The main process runs DINOv2 ViT-L/14 (CLS + 256 patches, 224x224, ImageNet norm, fp16) and
    takes the fp16 (B, 257, 1024) output straight off the GPU (no float32 round-trip).
  * Each fp16 batch is written directly into the current shard .npy file (header written up front,
    rows appended in order). No big RAM buffer, no tobytes() copy. Shard boundaries are handled
    inline. A manifest (file_name -> [shard_id, offset]) fragment is written for this process.

Run as ONE process per GPU. Each process handles a disjoint set of sources and a contiguous range
of global shard ids; the two together produce one ordered shard sequence + a merged manifest.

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
from numpy.lib import format as nfmt

SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DIM = 1024          # DINOv2 ViT-L/14 feature dim
N_TOKENS = 257      # 1 CLS + 256 patches
F16_DESCR = np.dtype(np.float16).str  # '<f2'  (numpy 2.x .descr returns a list; use .str)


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


class ShardWriter:
    """Appends fp16 (B, 257, 1024) batches to ordered .npy shards, handling boundaries + manifest."""

    def __init__(self, out_dir: str, shard_start: int, shard_size: int, n_total: int):
        self.out_dir = out_dir
        self.manifest: dict[str, list[int]] = {}
        # Precompute the shard layout for this process (contiguous ids from shard_start).
        self.layout: list[tuple[int, int]] = []
        sid, remaining = shard_start, n_total
        while remaining > 0:
            cnt = min(shard_size, remaining)
            self.layout.append((sid, cnt))
            sid += 1
            remaining -= cnt
        self.li = 0
        self.cur_sid = self.cur_cnt = 0
        self.pos = 0
        self.fh = None
        if self.layout:
            self._open()

    def _open(self):
        self.cur_sid, self.cur_cnt = self.layout[self.li]
        path = f"{self.out_dir}/shard_{self.cur_sid:04d}.npy"
        self.fh = open(path, "wb")
        nfmt.write_array_header_1_0(self.fh, {
            "shape": (self.cur_cnt, N_TOKENS, DIM),
            "fortran_order": False,
            "descr": F16_DESCR,
        })
        self.pos = 0
        return path

    def add(self, emb: np.ndarray, names: list[str]):
        # emb: (B, 257, 1024) float16, C-contiguous
        i, B = 0, emb.shape[0]
        while i < B:
            room = self.cur_cnt - self.pos
            take = min(B - i, room)
            self.fh.write(emb[i:i + take])
            for j in range(take):
                self.manifest[names[i + j]] = [self.cur_sid, self.pos + j]
            self.pos += take
            i += take
            if self.pos == self.cur_cnt:
                self.fh.close()
                self.li += 1
                if self.li < len(self.layout):
                    self._open()
                else:
                    self.fh = None

    def finish(self):
        if self.fh is not None:
            self.fh.close()
            self.fh = None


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
    ap.add_argument("--limit", type=int, default=0, help="stop after N images (test); 0 = all")
    a = ap.parse_args()

    device = torch.device("cuda:0")  # physical GPU chosen via CUDA_VISIBLE_DEVICES
    print(f"[reenc] loading DINOv2-L/14 on {device} ...", flush=True)
    model = load_dino_l(device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    os.makedirs(a.out_dir, exist_ok=True)
    sources = [s for s in a.sources.split(",") if s]

    # Total images this process will write (to lay out shards, incl. a possibly partial last one).
    n_total = 0
    for src in sources:
        n_total += pq.ParquetFile(f"{a.src_dir}/{src}.parquet").metadata.num_rows
    if a.limit:
        n_total = min(n_total, a.limit)
    n_shards = (n_total + a.shard_size - 1) // a.shard_size
    print(f"[reenc] {n_total:,} images -> shards {a.shard_start}..{a.shard_start + n_shards - 1} "
          f"({n_shards} files, shard_size={a.shard_size})", flush=True)

    writer = ShardWriter(a.out_dir, a.shard_start, a.shard_size, n_total)
    pool = Pool(a.num_workers)
    B = a.batch
    window = a.num_workers * 2
    done = 0
    t_start = time.time()
    n_batches = 0
    t_get = t_fwd = t_wr = 0.0

    for src in sources:
        f = f"{a.src_dir}/{src}.parquet"
        print(f"[reenc] === {src} ===", flush=True)
        t = pq.ParquetFile(f).read(columns=["image_bytes", "file_name"])
        bytes_list = t.column("image_bytes").to_pylist()
        names_list = t.column("file_name").to_pylist()
        del t
        n = len(bytes_list)
        if a.limit:
            n = min(n, max(0, a.limit - done))
            bytes_list, names_list = bytes_list[:n], names_list[:n]
        tasks = [(bytes_list[i:i + B], names_list[i:i + B]) for i in range(0, n, B)]
        del bytes_list, names_list

        in_flight: list = []
        next_i = 0
        for i in range(min(window, len(tasks))):
            in_flight.append(pool.apply_async(decode_chunk, [tasks[i]]))
        next_i = min(window, len(tasks))

        while in_flight or next_i < len(tasks):
            _t0 = time.time()
            imgs, names = in_flight.pop(0).get()
            _t1 = time.time()
            t_get += _t1 - _t0

            x = torch.from_numpy(np.ascontiguousarray(imgs)).to(device).permute(0, 3, 1, 2).float() / 255.0
            x = ((x - mean) / std).to(torch.float16)
            with torch.inference_mode():
                out = model.forward_features(x)
            cat = torch.cat([out["x_norm_clstoken"].unsqueeze(1), out["x_norm_patchtokens"]], dim=1)
            emb16 = np.ascontiguousarray(cat.half().cpu().numpy())  # (B,257,1024) f16
            del x, out, cat, imgs
            t_fwd += time.time() - _t1

            n_batch = len(names)
            _t2 = time.time()
            writer.add(emb16, names)
            t_wr += time.time() - _t2
            del emb16, names

            done += n_batch
            if next_i < len(tasks):
                in_flight.append(pool.apply_async(decode_chunk, [tasks[next_i]]))
                next_i += 1
            n_batches += 1
            if a.limit and done >= a.limit:
                break
            if n_batches % 8 == 0:
                dt = time.time() - t_start
                print(f"[reenc]   {src} {done:,} imgs  {done/dt:,.0f} img/s  "
                      f"(shard {writer.cur_sid}, pos {writer.pos}/{writer.cur_cnt})  "
                      f"[get {t_get/n_batches*1000:.0f} fwd {t_fwd/n_batches*1000:.0f} "
                      f"wr {t_wr/n_batches*1000:.0f} ms/batch]", flush=True)
        if a.limit and done >= a.limit:
            break

    pool.close(); pool.join()
    writer.finish()

    with open(a.manifest_out, "w") as fh:
        json.dump(writer.manifest, fh)
    dt = time.time() - t_start
    print(f"[reenc] DONE {done:,} images in {dt/60:.1f} min  ({done/dt:,.0f} img/s avg)  "
          f"manifest={a.manifest_out} ({len(writer.manifest)} entries)", flush=True)


if __name__ == "__main__":
    main()
