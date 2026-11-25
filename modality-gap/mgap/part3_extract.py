"""Part 3 stage 1: backbone feature extraction for ALL eval/eval.py benchmarks.

Runs 4 GPU workers (one per device). Each worker loads the frozen DINOv2 ViT-S/14
and Qwen3-Embedding-0.6B towers (fp16/bf16) and extracts:
  - image features: x_norm_clstoken (384-d)  for every benchmark image
  - text features:  last-token hidden state (1024-d) for class names / captions
using the exact conventions of sft/precompute.py (224px direct resize, /255,
ImageNet mean/std), so the features are in the same space as /data/susanket/vlm/sft_feat.

Output (cached, heavy data on /data):
  results/common/bench_all_backbone/{bench}_img.npy   (N, 384) float32
  results/common/bench_all_backbone/{bench}_txt.npy   (M, 1024) float32
  results/common/bench_all_backbone/{bench}_labels.npy / {bench}_classes.json / {bench}_meta.json
  results/part3/gap_scaling_full_eval/logs/worker{g}.log, {bench}.done.json

Usage:
    python mgap/part3_extract.py [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import part3_common as P3  # noqa: E402


ASSIGN = {
    0: ["RSICB128", "UCM"],
    1: ["CLRS", "RSSCN7"],
    2: ["NWPU_images", "RSITMD"],
    3: ["WHU-RS19", "Optimal31", "RSC11"],
}


def list_class_bench(bench: str) -> tuple[list[str], list[int], list[str]]:
    root = P3.BENCH_ROOT / "image-class" / bench
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    paths, labels = [], []
    for ci, c in enumerate(classes):
        for p in sorted((root / c).iterdir()):
            if p.suffix.lower() in P3.IMG_EXTS:
                paths.append(str(p))
                labels.append(ci)
    return paths, labels, classes


def worker(g: int, bench_list: list[str], force: bool, log_path: Path) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import part3_common as P3w  # noqa: F401

    import torch
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(f"[gpu{g}] {m}", flush=True)

    t0 = time.time()
    dino, tokenizer, text_model = P3.load_towers(device, dtype)
    log(f"towers loaded in {time.time()-t0:.1f}s")

    IMG_BATCH, TXT_BATCH, READ_BATCH = 128, 128, 512
    for bench in bench_list:
        out = P3.BACKBONE_CACHE
        out.mkdir(parents=True, exist_ok=True)
        done_f = out / f"{bench}.done.json"
        if done_f.exists() and not force:
            log(f"{bench}: already done, skipping")
            continue
        tb = time.time()
        if bench in P3w.BENCH_CLASS:
            paths, labels, classes = list_class_bench(bench)
            n = len(paths)
            log(f"{bench}: {n} images, {len(classes)} classes")
            img = np.zeros((n, 384), dtype=np.float32)
            valid_n = 0
            for c0 in range(0, n, IMG_BATCH):
                chunk = paths[c0:c0 + IMG_BATCH]
                decoded = P3w.decode_files_batch(chunk, n_threads=16)
                feats, valid = P3w.embed_images_batch(decoded, dino, device, dtype, n_threads=16)
                img[c0:c0 + len(chunk)] = feats
                valid_n += int(valid.sum())
            txt = P3w.embed_texts_batch([c.replace("_", " ") for c in classes], tokenizer, text_model, device)
        else:
            pqf = str(P3.BENCH_ROOT / "image-cap" / f"{bench}.parquet")
            n = pq.ParquetFile(pqf).metadata.num_rows
            log(f"{bench}: {n} caption rows")
            pf = pq.ParquetFile(pqf)
            img = np.zeros((n, 384), dtype=np.float32)
            txt = np.zeros((n, 1024), dtype=np.float32)
            valid_n = 0
            pos = 0
            for b in pf.iter_batches(batch_size=READ_BATCH, columns=["image", "caption"]):
                col = b.column(0)
                if b.schema.field(0).type.__class__.__name__ == "StructType":
                    import pyarrow.compute as pc
                    col = pc.struct_field(col, "bytes")
                raws = col.to_pylist()
                caps = [str(x) for x in b.column(1).to_pylist()]
                chunk_n = len(raws)
                for c0 in range(0, chunk_n, IMG_BATCH):
                    r = raws[c0:c0 + IMG_BATCH]
                    cp = caps[c0:c0 + IMG_BATCH]
                    decoded = P3w.decode_bytes_batch(r, device, n_threads=16)
                    feats, valid = P3w.embed_images_batch(decoded, dino, device, dtype)
                    img[pos + c0:pos + c0 + len(r)] = feats
                    valid_n += int(valid.sum())
                    txt[pos + c0:pos + c0 + len(cp)] = P3w.embed_texts_batch(cp, tokenizer, text_model, device)
                pos += chunk_n
            labels = None
            classes = None

        np.save(out / f"{bench}_img.npy", img)
        np.save(out / f"{bench}_txt.npy", txt)
        if labels is not None:
            np.save(out / f"{bench}_labels.npy", np.asarray(labels, dtype=np.int64))
        if classes is not None:
            with open(out / f"{bench}_classes.json", "w") as f:
                json.dump(classes, f)
        meta = {"bench": bench, "type": "class" if bench in P3w.BENCH_CLASS else "caption",
                "n_img": int(img.shape[0]), "n_txt": int(txt.shape[0]),
                "n_decoded": int(valid_n), "img_dim": 384, "txt_dim": 1024,
                "image_model": "dinov2_vits14 (x_norm_clstoken)",
                "text_model": "Qwen3-Embedding-0.6B (last-token, ctx 256)",
                "preprocess": "224px direct resize BILINEAR, /255, ImageNet mean/std (sft/precompute.py conventions)",
                "seconds": round(time.time() - tb, 1)}
        with open(out / f"{bench}_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        with open(done_f, "w") as f:
            json.dump({"bench": bench, **meta}, f, indent=2)
        log(f"{bench}: done in {time.time()-tb:.1f}s ({valid_n}/{img.shape[0]} decoded)")
    log("worker finished")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    args = ap.parse_args()

    P3.BACKBONE_CACHE.mkdir(parents=True, exist_ok=True)
    P3.p3_dir("logs").mkdir(parents=True, exist_ok=True)

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    procs = []
    for g in args.gpus:
        log_path = P3.p3_dir("logs") / f"worker{g}.log"
        p = ctx.Process(target=worker, args=(g, ASSIGN[g], args.force, log_path))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"worker exited with {p.exitcode}; see logs/")

    missing = [b for b in P3.ALL_BENCHES if not (P3.BACKBONE_CACHE / f"{b}.done.json").exists()]
    if missing:
        raise RuntimeError(f"missing benchmarks: {missing}")
    print("All benchmarks extracted:")
    for b in P3.ALL_BENCHES:
        m = json.load(open(P3.BACKBONE_CACHE / f"{b}_meta.json"))
        print(f"  {b:14s} img={m['n_img']:6d} txt={m['n_txt']:6d} decoded={m['n_decoded']} ({m['seconds']}s)")


if __name__ == "__main__":
    main()
