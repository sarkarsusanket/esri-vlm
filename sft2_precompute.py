#!/usr/bin/env python
"""Compute SFT feats for an sft2 parquet and append them into the sft2-global/ store.

Matches the existing ``sft2-global/`` convention exactly (built from test2.parquet):

    train_cls_emb.npy   (N, 384)  fp16   DINOv2 ViT-S/14 ``x_norm_clstoken``
    train_txt_emb.npy   (N, 1024) fp16   Qwen3-Embedding-0.6B EOS last-token hidden
    train_captions.json  [N]       caption strings, one per row

This script reads one parquet (image bytes + caption), runs the frozen backbones once,
and **appends** the new rows to the ``train_*`` arrays. It is idempotent: a
``sources.json`` manifest records which parquets have been folded in, so re-running
does not duplicate rows (override with ``--force``).

Conventions are identical to ``sft/precompute.py``:
  * image  : decode -> resize 224 (bilinear) -> /255 -> ImageNet mean/std -> DINOv2 CLS
  * text   : Qwen3 tokenizer (left-pad, max 256) -> last-token (EOS) hidden state
  * rows whose image cannot be decoded are dropped (same as the existing store)

Usage (GPU 1; keep GPU 0 = LLM server and GPU 3 = deblina untouched)::

    CUDA_VISIBLE_DEVICES=1 python sft2_precompute.py \
        --parquet /data/susanket/vlm/sft2/gitrsclip.parquet \
        --store   /data/susanket/vlm/sft2-global
    # dry run (report row count + schema, embed nothing):
    CUDA_VISIBLE_DEVICES=1 python sft2_precompute.py --parquet .../gitrsclip.parquet --dry-run
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.io import ImageReadMode, decode_jpeg

SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DINOV2_REPO = "facebookresearch/dinov2"
DINO_WEIGHTS = "/data/susanket/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"
TEXT_MODEL = "Qwen/Qwen3-Embedding-0.6B"


# --------------------------------------------------------------------------- image decode
def _cpu_decode(raw: bytes) -> Optional[torch.Tensor]:
    try:
        img = Image.open(io.BytesIO(raw))
        img = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float()
    except Exception:
        return None


def _gpu_resize(im: torch.Tensor) -> torch.Tensor:
    return F.interpolate(im.unsqueeze(0).float(), size=(SIZE, SIZE),
                         mode="bilinear", antialias=True, align_corners=False)[0]


def decode_batch(raws: List[bytes], device: torch.device,
                 cpu_pool: ThreadPoolExecutor) -> List[Optional[torch.Tensor]]:
    out: List[Optional[torch.Tensor]] = [None] * len(raws)
    is_cuda = device.type == "cuda"
    jpg = [i for i, b in enumerate(raws)
           if is_cuda and isinstance(b, (bytes, bytearray)) and b[:2] == b"\xff\xd8"]
    if jpg:
        datas = [torch.frombuffer(raws[i], dtype=torch.uint8) for i in jpg]
        try:
            decoded = decode_jpeg(datas, device=device, mode=ImageReadMode.RGB)
            for i, im in zip(jpg, decoded):
                out[i] = _gpu_resize(im)
        except Exception:
            for i, d in zip(jpg, datas):
                try:
                    out[i] = _gpu_resize(decode_jpeg(d, device=device, mode=ImageReadMode.RGB))
                except Exception:
                    out[i] = None
    for i in [j for j in range(len(raws)) if out[j] is None]:
        t = cpu_pool.submit(_cpu_decode, raws[i]).result()
        if t is not None:
            out[i] = t.to(device, non_blocking=True).float()
    return out


# --------------------------------------------------------------------------- towers
def embed_images(raws: List[bytes], dino, device, dtype, mean, std, cpu_pool):
    decoded = decode_batch(raws, device, cpu_pool)
    valid = [d is not None for d in decoded]
    dim = int(getattr(dino, "embed_dim", 384))
    feats = np.zeros((len(raws), dim), dtype=np.float16)
    keep = [i for i, d in enumerate(decoded) if d is not None]
    if keep:
        x = torch.stack([decoded[i] for i in keep]).div_(255.0)
        x = ((x - mean) / std).to(dtype)
        with torch.inference_mode():
            cls = dino.forward_features(x)["x_norm_clstoken"].float().cpu().numpy()
        feats[keep] = cls.astype(np.float16, copy=False)
    return feats, valid


def embed_text(texts: List[str], tokenizer, model, device, context_length) -> np.ndarray:
    enc = tokenizer(texts, padding=True, truncation=True, max_length=context_length,
                    return_tensors="pt")
    enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()
           if k in ("input_ids", "attention_mask")}
    with torch.inference_mode():
        hidden = model(**enc).last_hidden_state
        if tokenizer.padding_side == "left":
            e = hidden[:, -1]
        else:
            last = enc["attention_mask"].sum(dim=1) - 1
            e = hidden[torch.arange(hidden.shape[0], device=device), last]
    return e.float().cpu().numpy().astype(np.float16, copy=False)


# --------------------------------------------------------------------------- io helpers
def _atomic_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, help="sft2 parquet to compute feats for")
    ap.add_argument("--store", default="/data/susanket/vlm/sft2-global",
                    help="sft2-global store dir to append into")
    ap.add_argument("--split", default="train", choices=["train", "val"],
                    help="which split's arrays to append to (default: train)")
    ap.add_argument("--image_col", default="image")
    ap.add_argument("--caption_col", default="caption")
    ap.add_argument("--batch_size", type=int, default=256, help="images/texts per GPU step")
    ap.add_argument("--read_batch", type=int, default=2048, help="parquet rows read at a time")
    ap.add_argument("--cpu_threads", type=int, default=min(32, os.cpu_count() or 8))
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--context_length", type=int, default=256)
    ap.add_argument("--limit_rows", type=int, default=0, help="debug: only first N rows")
    ap.add_argument("--dry-run", action="store_true", help="report rows/schema; embed nothing")
    ap.add_argument("--force", action="store_true", help="append even if already in sources.json")
    a = ap.parse_args()

    parquet = Path(a.parquet)
    store = Path(a.store)
    assert parquet.is_file(), f"{parquet} not found"
    pf = pq.ParquetFile(parquet)
    schema = pf.schema_arrow
    assert a.image_col in schema.names, f"image col {a.image_col!r} not in {schema.names}"
    assert a.caption_col in schema.names, f"caption col {a.caption_col!r} not in {schema.names}"
    n_rows = pf.metadata.num_rows
    print(f"[sft2_precompute] {parquet.name}: {n_rows} rows | "
          f"image={a.image_col} caption={a.caption_col} | store={store} split={a.split}")

    # ---- idempotency guard --------------------------------------------------
    src_path = store / "sources.json"
    sources = json.load(open(src_path)) if src_path.is_file() else {"appended": []}
    done = {os.path.basename(s["file"]) for s in sources.get("appended", [])}
    if parquet.name in done and not a.force:
        print(f"[sft2_precompute] {parquet.name} already appended "
              f"(see {src_path}); use --force to append again. Exiting.")
        return
    if a.dry_run:
        print(f"[sft2_precompute] DRY RUN: would compute feats for {n_rows} rows. "
              f"No files touched.")
        return

    # ---- load existing store arrays (to append to) --------------------------
    cls_key, txt_key, cap_key = (f"{a.split}_cls_emb.npy", f"{a.split}_txt_emb.npy",
                                 f"{a.split}_captions.json")
    old_cls = np.load(store / cls_key) if (store / cls_key).is_file() else None
    old_txt = np.load(store / txt_key) if (store / txt_key).is_file() else None
    old_cap = json.load(open(store / cap_key)) if (store / cap_key).is_file() else []
    if old_cls is None or old_txt is None:
        # no baseline arrays -> start fresh (dims inferred from the models below)
        old_cls = old_txt = None
        print(f"[sft2_precompute] {cls_key}/{txt_key} absent; will create them")
    else:
        print(f"[sft2_precompute] existing {a.split}: {len(old_cap)} rows "
              f"(cls {old_cls.shape}, txt {old_txt.shape})")

    # ---- load towers --------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if a.dtype == "fp16" else torch.bfloat16
    if device.type == "cpu":
        dtype = torch.float32
    print(f"[sft2_precompute] loading DINOv2-ViT-S/14 + {TEXT_MODEL} on {device} ({dtype})")

    try:
        dino = torch.hub.load(DINOV2_REPO, "dinov2_vits14", trust_repo=True)
    except TypeError:
        dino = torch.hub.load(DINOV2_REPO, "dinov2_vits14")
    dino = dino.eval().to(device, dtype)
    dino_dim = int(getattr(dino, "embed_dim", 384))

    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    text_model = AutoModel.from_pretrained(TEXT_MODEL, torch_dtype=dtype,
                                           attn_implementation="sdpa").to(device).eval()
    txt_dim = int(text_model.config.hidden_size)
    print(f"[sft2_precompute] dims: dino={dino_dim} text={txt_dim}")

    if old_cls is None:
        old_cls = np.zeros((0, dino_dim), np.float16)
        old_txt = np.zeros((0, txt_dim), np.float16)
    assert old_cls.shape[1] == dino_dim, f"store cls dim {old_cls.shape[1]} != {dino_dim}"
    assert old_txt.shape[1] == txt_dim, f"store txt dim {old_txt.shape[1]} != {txt_dim}"

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    # ---- stream the parquet: compute feats for valid rows -------------------
    new_cls_chunks: List[np.ndarray] = []
    new_txt_chunks: List[np.ndarray] = []
    new_caps: List[str] = []
    n_seen = n_dropped_img = n_dropped_cap = 0
    t0 = time.time()
    with ThreadPoolExecutor(a.cpu_threads) as cpu_pool:
        for b in pf.iter_batches(batch_size=a.read_batch,
                                columns=[a.image_col, a.caption_col]):
            imgs = b.column(0).to_pylist()
            caps = b.column(1).to_pylist()
            # keep rows with a non-empty caption (matches the existing store)
            keep = [i for i, c in enumerate(caps)
                    if c is not None and str(c).strip() != ""]
            if a.limit_rows:
                keep = keep[: max(0, a.limit_rows - len(new_caps))]
            if not keep:
                continue
            raws = [imgs[i] for i in keep]
            texts = [str(caps[i]).strip() for i in keep]
            n_seen += len(keep)
            # batch the GPU work
            for s in range(0, len(raws), a.batch_size):
                e = min(s + a.batch_size, len(raws))
                feats, valid = embed_images(raws[s:e], dino, device, dtype, mean, std, cpu_pool)
                n_dropped_img += int((~np.asarray(valid)).sum())
                sel = [j for j, v in enumerate(valid) if v]
                if not sel:
                    continue
                sel_text = [texts[s + j] for j in sel]
                tfeats = embed_text(sel_text, tokenizer, text_model, device, a.context_length)
                new_cls_chunks.append(feats[sel])
                new_txt_chunks.append(tfeats)
                new_caps.extend(sel_text)
            if n_seen % 200000 < a.read_batch:
                el = time.time() - t0
                print(f"[sft2_precompute] {n_seen} rows  {n_seen / el:.0f} r/s  "
                      f"elapsed {el / 60:.1f}m  (dropped_img={n_dropped_img})", flush=True)

    if not new_cls_chunks:
        raise RuntimeError("no usable rows (all images or captions empty?)")

    new_cls = np.concatenate(new_cls_chunks, axis=0)          # (M, 384)
    new_txt = np.concatenate(new_txt_chunks, axis=0)          # (M, 1024)
    M = new_cls.shape[0]
    print(f"[sft2_precompute] computed {M} rows in {time.time() - t0:.1f}s "
          f"(cls {new_cls.shape}, txt {new_txt.shape}, dropped_img={n_dropped_img})")

    # ---- append + write atomically -----------------------------------------
    store.mkdir(parents=True, exist_ok=True)
    out_cls = np.concatenate([old_cls, new_cls], axis=0) if old_cls.shape[0] else new_cls
    out_txt = np.concatenate([old_txt, new_txt], axis=0) if old_txt.shape[0] else new_txt
    out_caps = list(old_cap) + new_caps
    assert out_cls.shape[0] == out_txt.shape[0] == len(out_caps), \
        f"misaligned: cls={out_cls.shape[0]} txt={out_txt.shape[0]} caps={len(out_caps)}"

    _atomic_npy(store / cls_key, out_cls)
    _atomic_npy(store / txt_key, out_txt)
    _atomic_json(store / cap_key, out_caps)
    print(f"[sft2_precompute] wrote {cls_key} {out_cls.shape} + {txt_key} {out_txt.shape} "
          f"+ {cap_key} [{len(out_caps)}]")

    # ---- manifest -----------------------------------------------------------
    sources.setdefault("appended", []).append({
        "file": str(parquet),
        "split": a.split,
        "rows_added": int(M),
        "dropped_img": int(n_dropped_img),
        "total_rows_after": int(out_cls.shape[0]),
        "added_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    _atomic_json(src_path, sources)
    print(f"[sft2_precompute] DONE. store {a.split} now has {out_cls.shape[0]} rows "
          f"(was {old_cls.shape[0]}). manifest -> {src_path}")


if __name__ == "__main__":
    main()
