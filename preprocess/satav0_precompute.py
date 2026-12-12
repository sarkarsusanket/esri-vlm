#!/usr/bin/env python3
"""Pre-compute the frozen-tower embeddings for the datav0 dataset (block_XX.parquet).

Inputs  : /data/ssarkar/vlm/datav0/block_XX.parquet   (image bytes + summary/dense/cf captions)
Outputs : /data/ssarkar/vlm/datav0/   (next to the block parquets)
    block_XX/summary/<name>.npy             (1, 1024)   fp16   Qwen EOS state of the summary
    block_XX/dense_caption/<name>.npy       (1+S, 1024) fp16   row 0 = whole paragraph, rows 1..S = sentences
    block_XX/cf_dense_caption/<name>.npy    (1+S, 1024) fp16   same layout
    image-l/shard_XXXX.npy                  (N, 1024)  fp16   DINOv2 ViT-L/14 CLS token (only)
    image-l/manifest.json                   {"<name>": [shard_id, offset], ...}

Text layout matches precompute_eos.py (datav1); the image store uses the same
shard + manifest convention as the datav2 image-l store, but CLS-only.

Both phases are resumable (existing .npy files / manifest entries are skipped), and
duplicate img_names (block_08 has ~2% of them, identical bytes) are de-duplicated
first-occurrence-wins on BOTH sides so the two stores always agree on name -> embedding.

Run (single GPU, e.g. GPU 3):
    CUDA_VISIBLE_DEVICES=3 python satav0_precompute.py --phase all
    CUDA_VISIBLE_DEVICES=3 python satav0_precompute.py --phase text --limit 2000   # smoke test
"""
from __future__ import annotations

import os

# offline: pin the local HF cache (Qwen3-Embedding-0.6B) and never touch the network
os.environ.setdefault("HF_HOME", "/data/ssarkar/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import io
import json
import logging
import queue
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from numpy.lib import format as nfmt
from PIL import Image
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DIM = 1024                       # DINOv2-L and Qwen3-Embedding-0.6B hidden size
F16_DESCR = np.dtype(np.float16).str   # '<f2'
TEXT_COLS = ("summary", "dense_caption", "cf_dense_caption")
PARAGRAPH_COLS = {"dense_caption", "cf_dense_caption"}
_SENT_SPLIT = re.compile(r"((?<=[.!?])\s+)")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text.strip())[0::2] if s.strip()]


def texts_for(col: str, text: str) -> list[str]:
    t = text.strip()
    return [t] + split_sentences(t) if col in PARAGRAPH_COLS else [t]


def stem_of(name: str) -> str:
    return os.path.splitext(os.path.basename(str(name)))[0]


# ============================================================================= text
class Embedder:
    """Qwen3-Embedding-0.6B last-token (EOS) pooling, same convention as precompute_eos.py."""

    def __init__(self, model_name: str, device: str, dtype: str = "bfloat16", attn: str = "sdpa",
                 max_length: int = 1024, max_tokens: int = 262144, max_bs: int = 2048):
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.device = torch, torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name, torch_dtype=getattr(torch, dtype), attn_implementation=attn
        ).to(self.device).eval()
        self.eos = self.tok.eos_token_id
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos
        self.dim = self.model.config.hidden_size
        self.max_length, self.max_tokens, self.max_bs = max_length, max_tokens, max_bs
        assert self.dim == DIM, f"expected hidden size {DIM}, got {self.dim}"
        logging.info("loaded %s on %s (dim=%d, eos_id=%s)", model_name, device, self.dim, self.eos)

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        ids = self.tok(texts, add_special_tokens=False, truncation=True,
                       max_length=self.max_length - 1)["input_ids"]
        for x in ids:
            x.append(self.eos)             # explicit EOS: the pooled token
        return ids

    def plan_batches(self, ids: list[list[int]]) -> list[list[int]]:
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        batches, cur = [], []
        for i in order:
            if cur and ((len(cur) + 1) * len(ids[cur[0]]) > self.max_tokens or len(cur) >= self.max_bs):
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
        return batches

    def embed(self, ids: list[list[int]], batches: list[list[int]]) -> np.ndarray:
        torch = self.torch
        out = torch.empty((len(ids), self.dim), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            for b in batches:
                seqs = [np.asarray(ids[i], dtype=np.int64) for i in b]
                B, L = len(seqs), max(s.shape[0] for s in seqs)
                # vectorized ragged -> right-padded (no per-sequence python loop)
                flat = np.concatenate(seqs) if B else np.empty(0, dtype=np.int64)
                lens = np.array([s.shape[0] for s in seqs], dtype=np.int64)
                offsets = np.concatenate(([0], np.cumsum(lens)))
                if B:
                    pos = np.arange(len(flat))
                    rows = np.searchsorted(offsets, pos, side="right") - 1
                    arr = np.full((B, L), self.pad, dtype=np.int64)
                    arr[rows, pos - offsets[rows]] = flat
                else:
                    arr = np.empty((0, L), dtype=np.int64)
                mask = (np.arange(L)[None, :] < lens[:, None]).astype(np.int64)
                x = torch.from_numpy(arr).to(self.device, non_blocking=True)
                m = torch.from_numpy(mask).to(self.device, non_blocking=True)
                h = self.model(input_ids=x, attention_mask=m).last_hidden_state
                last = torch.from_numpy(lens - 1).to(self.device)
                out[torch.tensor(b, device=self.device)] = h[torch.arange(B, device=self.device), last].float()
        return out.cpu().numpy()


class Saver:
    """Bounded async atomic .npy writes (tmp -> rename)."""

    def __init__(self, threads: int = 8, max_pending: int = 512):
        self.pool = ThreadPoolExecutor(threads)
        self.sem = threading.Semaphore(max_pending)
        self.err: BaseException | None = None

    @staticmethod
    def _write(path: str, arr: np.ndarray) -> None:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            np.save(f, arr, allow_pickle=False)
        os.replace(tmp, path)

    def _done(self, fut) -> None:
        self.sem.release()
        if fut.exception() and self.err is None:
            self.err = fut.exception()

    def save(self, path: str, arr: np.ndarray) -> None:
        if self.err:
            raise self.err
        self.sem.acquire()
        self.pool.submit(self._write, path, arr).add_done_callback(self._done)

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        if self.err:
            raise self.err


def run_text_phase(input_dir: Path, out_root: Path, blocks: list[Path], a) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    emb = Embedder(a.model_name, str(device), max_tokens=a.max_tokens, max_bs=a.max_bs)
    saver = Saver(threads=8)
    dtype = np.float16
    total_written = 0
    try:
        for block in blocks:
            t0 = time.time()
            pf = pq.ParquetFile(block)
            schema = pf.schema_arrow.names
            cols = [c for c in TEXT_COLS if c in schema]
            base = out_root / block.stem
            for c in cols:
                (base / c).mkdir(parents=True, exist_ok=True)
            existing = {c: set(os.listdir(base / c)) for c in cols}

            seen: set[str] = set()          # first-occurrence-wins de-dup (per block; blocks are disjoint)
            chunk: list[tuple[str, dict[str, list[str]]]] = []
            n_dup = n_empty = 0

            def flush() -> int:
                nonlocal chunk
                if not chunk:
                    return 0
                tasks = []
                for stem, tbc in chunk:
                    for c in cols:
                        fname = f"{stem}.npy"
                        if fname in existing[c] or c not in tbc:
                            continue
                        tasks.append((c, fname, tbc[c]))
                        existing[c].add(fname)
                chunk = []
                if not tasks:
                    return 0
                uniq: dict[str, int] = {}
                items = [(c, f, [uniq.setdefault(t, len(uniq)) for t in texts]) for c, f, texts in tasks]
                ids = emb.tokenize(list(uniq))
                vec = emb.embed(ids, emb.plan_batches(ids))
                for c, fname, idxs in items:
                    saver.save(str(base / c / fname), vec[idxs].astype(dtype))
                return len(tasks)

            for rg in tqdm(range(pf.metadata.num_row_groups), desc=f"text {block.name}", leave=False):
                t = pf.read_row_group(rg, columns=["img_name"] + cols)
                names = t.column("img_name").to_pylist()
                data = {c: t.column(c).to_pylist() for c in cols}
                del t
                for i in range(len(names)):
                    if a.limit and len(seen) >= a.limit:
                        break
                    stem = stem_of(names[i])
                    if stem in seen:
                        n_dup += 1
                        continue
                    tbc = {}
                    for c in cols:
                        v = data[c][i]
                        if isinstance(v, str) and v.strip():
                            tbc[c] = texts_for(c, v)
                    if not tbc:
                        n_empty += 1
                        continue            # don't claim the name; a later duplicate with text may still win
                    seen.add(stem)
                    chunk.append((stem, tbc))
                    if len(chunk) >= a.chunk_rows:
                        total_written += flush()
                if a.limit and len(seen) >= a.limit:
                    break
            total_written += flush()
            dt = time.time() - t0
            logging.info("[text] %s: %d names (%d dup skipped, %d empty), %.0fs",
                         block.name, len(seen), n_dup, n_empty, dt)
    finally:
        saver.close()
    logging.info("[text] phase done, %d arrays written", total_written)


# ============================================================================= image
class ClsShardWriter:
    """Appends fp16 (B, DIM) CLS rows to ordered .npy shards + per-name manifest (jsonl fragment)."""

    def __init__(self, out_dir: str, shard_start: int, shard_size: int, n_total: int, frag_path: str | None):
        self.out_dir = out_dir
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
        self.last_path = None
        self.manifest: dict[str, list[int]] = {}
        self.frag = open(frag_path, "a") if frag_path else None
        if self.layout:
            self._open()

    def _open(self):
        self.cur_sid, self.cur_cnt = self.layout[self.li]
        path = f"{self.out_dir}/shard_{self.cur_sid:04d}.npy"
        self.fh = open(path, "wb")
        nfmt.write_array_header_1_0(self.fh, {
            "shape": (self.cur_cnt, DIM),
            "fortran_order": False,
            "descr": F16_DESCR,
        })
        self.pos = 0
        self.last_path = path

    def add(self, emb: np.ndarray, names: list[str]) -> None:
        # emb: (B, DIM) float16 C-contiguous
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
        if self.frag is not None:
            self.frag.write("".join(f"{json.dumps({n: self.manifest[n]})}\n" for n in names))
            self.frag.flush()

    def finish(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None
        if self.frag is not None:
            self.frag.close()
            self.frag = None
        # if the last shard was declared larger than what was written (skips / crash),
        # rewrite it with its true row count so np.load works
        if self.last_path is not None and self.pos < self.cur_cnt:
            self._fix_last(self.last_path, self.pos)

    @staticmethod
    def _fix_last(path: str, actual: int) -> None:
        with open(path, "rb") as f:
            f.seek(6)
            ver = f.read(1)
            hlen = int.from_bytes(f.read(2 if ver == b"\x01" else 4), "big")
            off = 6 + 1 + (2 if ver == b"\x01" else 4) + hlen
            if ver == b"\x01":
                off += (64 - off % 64) % 64  # numpy v1.0 pads the header to a multiple of 64
            f.seek(off)
            raw = f.read()
        arr = np.frombuffer(raw[:actual * DIM * 2], dtype=np.float16).reshape(actual, DIM)
        tmp = path + ".rewrite.tmp.npy"  # .npy suffix: np.save keeps the name as-is
        with open(tmp, "wb") as f:
            np.save(f, np.ascontiguousarray(arr), allow_pickle=False)
        os.replace(tmp, path)
        logging.info("[image] rewrote %s with actual shape %s", path, (actual, DIM))


def load_dino_l(device) -> torch.nn.Module:
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", pretrained=True)
    return model.eval().to(device, torch.float16)


def cpu_decode(b: bytes):
    try:
        img = Image.open(io.BytesIO(b))
        img = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)   # (3,H,W) uint8
    except Exception:
        return None


def gpu_resize(im: torch.Tensor, device) -> torch.Tensor:
    return F.interpolate(im.unsqueeze(0).float().to(device), size=(SIZE, SIZE),
                         mode="bilinear", antialias=True, align_corners=False)[0]


def decode_batch(raws: list[bytes], device, cpu_pool) -> list[torch.Tensor | None]:
    """(3,224,224) float 0..255 on `device`, or None for failures. GPU nvJPEG + CPU fallback."""
    from torchvision.io import ImageReadMode, decode_jpeg
    out: list[torch.Tensor | None] = [None] * len(raws)
    if device.type != "cuda":
        for i, b in enumerate(raws):
            t = cpu_decode(b)
            if t is not None:
                out[i] = t.to(device).float()
        return out
    jpg = [i for i, b in enumerate(raws) if b[:2] == b"\xff\xd8"]
    if jpg:
        datas = [torch.frombuffer(raws[i], dtype=torch.uint8) for i in jpg]
        try:
            decoded = decode_jpeg(datas, device=device, mode=ImageReadMode.RGB)
            for i, im in zip(jpg, decoded):
                out[i] = gpu_resize(im, device)
        except Exception:
            for i, d in zip(jpg, datas):
                try:
                    out[i] = gpu_resize(decode_jpeg(d, device=device, mode=ImageReadMode.RGB), device)
                except Exception:
                    out[i] = None
    rest = [i for i in range(len(raws)) if out[i] is None]
    if rest:
        for i, t in zip(rest, cpu_pool.map(cpu_decode, [raws[i] for i in rest])):
            if t is not None:
                out[i] = t.to(device).float()
    return out


def producer(pf, B: int, q, seen: set[str], limit: int = 0) -> None:
    """Row-group -> queue batches of (raw_bytes, stem); de-dups against `seen` (first-occurrence-wins)."""
    try:
        pending_b: list[bytes] = []
        pending_n: list[str] = []
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=["img_name", "image"])
            names = t.column("img_name").to_pylist()
            imgs = t.column("image").to_pylist()
            del t
            for i in range(len(names)):
                if limit and len(seen) >= limit:
                    break
                stem = stem_of(names[i])
                if stem in seen or not imgs[i]:
                    continue
                seen.add(stem)
                pending_b.append(imgs[i])
                pending_n.append(stem)
                if len(pending_b) >= B:
                    q.put((pending_b, pending_n))
                    pending_b, pending_n = [], []
            if limit and len(seen) >= limit:
                break
        if pending_b:
            q.put((pending_b, pending_n))
    finally:
        q.put(None)


def load_existing_manifest(l_dir: Path) -> tuple[dict[str, list[int]], int]:
    """Union of manifest.json + any per-block .jsonl fragments; returns (manifest, next_shard_id)."""
    manifest: dict[str, list[int]] = {}
    main = l_dir / "manifest.json"
    if main.is_file():
        with open(main, encoding="utf-8") as f:
            manifest.update(json.load(f))
    for frag in sorted(l_dir.glob("manifest.*.jsonl")):
        with open(frag, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    k, v = next(iter(json.loads(line).items()))
                    manifest[k] = v
    max_sid = -1
    if manifest:
        max_sid = max(v[0] for v in manifest.values())
    return manifest, max_sid + 1


def pre_scan_remaining(blocks: list[Path], seen: set[str], limit: int = 0) -> int:
    """Count names the image phase will embed (unique, not already in the manifest)."""
    n = 0
    for block in blocks:
        pf = pq.ParquetFile(block)
        local: set[str] = set()
        for rg in range(pf.metadata.num_row_groups):
            names = pf.read_row_group(rg, columns=["img_name"]).column("img_name").to_pylist()
            for nm in names:
                s = stem_of(nm)
                if s not in local and s not in seen:
                    local.add(s)
                    n += 1
                    if limit and n >= limit:
                        return limit
    return n


def run_image_phase(input_dir: Path, out_root: Path, blocks: list[Path], a) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logging.info("[image] loading DINOv2-L/14 on %s ...", device)
    model = load_dino_l(device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    l_dir = Path(a.image_l_dir) if a.image_l_dir else out_root / "image-l"
    l_dir.mkdir(parents=True, exist_ok=True)
    manifest, shard_start = load_existing_manifest(l_dir)
    seen = set(manifest)
    n_total = pre_scan_remaining(blocks, seen, a.limit)
    logging.info("[image] %d images to embed (%d already in manifest), shards from %d",
                 n_total, len(manifest), shard_start)
    if n_total == 0:
        logging.info("[image] nothing to do")
        return

    writer = ClsShardWriter(str(l_dir), shard_start, a.shard_size, n_total,
                            frag_path=None)   # fragments are written per block below
    q: queue.Queue = queue.Queue(maxsize=8)
    cpu_pool = ThreadPoolExecutor(a.cpu_threads)
    pbar = tqdm(total=n_total, desc="DINOv2-L CLS", unit="img")
    t_start = time.time()
    n_done = n_skip_decode = 0
    n_batches = 0
    try:
        for block in blocks:
            frag = l_dir / f"manifest.{block.stem}.jsonl"
            # (re)attach the writer's fragment for this block
            if writer.frag is None:
                writer.frag = open(frag, "a")
            else:
                writer.frag.close()
                writer.frag = open(frag, "a")
            block_before = len(seen)
            pt = threading.Thread(target=producer, args=(pq.ParquetFile(block), a.batch, q, seen, a.limit),
                                  daemon=True)
            pt.start()
            while True:
                item = q.get()
                if item is None:
                    break
                raws, names = item
                decoded = decode_batch(raws, device, cpu_pool)
                keep = [i for i, d in enumerate(decoded) if d is not None]
                if not keep:
                    n_skip_decode += len(names)
                    pbar.update(len(names))
                    continue
                x = torch.stack([decoded[i] for i in keep]).div_(255)
                x = ((x - mean) / std).to(torch.float16)
                with torch.inference_mode():
                    out = model.forward_features(x)
                emb = np.ascontiguousarray(out["x_norm_clstoken"].half().cpu().numpy())  # (B, 1024) f16
                writer.add(emb, [names[i] for i in keep])
                n_done += len(keep)
                pbar.update(len(names))
                n_batches += 1
                if n_batches % 16 == 0:
                    dt = time.time() - t_start
                    logging.info("[image] %s: %s img, %s img/s", block.name, f"{n_done:,}",
                                 f"{n_done/max(dt,1e-6):,.0f}")
            pt.join()
            # merge this block's fragment into the main manifest (crash-safe resume)
            if writer.frag is not None:
                writer.frag.close()
            frag_manifest = {}
            if frag.is_file():
                with open(frag, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            k, v = next(iter(json.loads(line).items()))
                            frag_manifest[k] = v
            if frag_manifest:
                manifest.update(frag_manifest)
                tmp = l_dir / "manifest.json.tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(manifest, f)
                os.replace(tmp, l_dir / "manifest.json")
            frag.unlink(missing_ok=True)
            logging.info("[image] %s: +%d new (total manifest %d)", block.name,
                         len(seen) - block_before, len(manifest))
    finally:
        pbar.close()
        writer.finish()
        cpu_pool.shutdown(wait=True)
    dt = time.time() - t_start
    logging.info("[image] DONE %s %s %s %s", f"{n_done:,} new", f"{len(manifest):,} manifest entries",
                 f"{dt/60:.1f} min", f"({n_skip_decode} undecodable skipped)")


# ============================================================================= main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="/data/ssarkar/vlm/datav0")
    ap.add_argument("--output", default="/data/ssarkar/vlm/datav0")
    ap.add_argument("--phase", default="all", choices=["all", "text", "image"])
    ap.add_argument("--blocks", default="", help="comma list of block names, e.g. block_01 (default: all)")
    ap.add_argument("--model_name", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--chunk_rows", type=int, default=16384, help="text rows per GPU chunk")
    ap.add_argument("--max_tokens", type=int, default=262144, help="padded-token budget per text batch")
    ap.add_argument("--max_bs", type=int, default=2048, help="max sequences per text batch")
    ap.add_argument("--batch", type=int, default=1024, help="image decode/forward batch")
    ap.add_argument("--shard_size", type=int, default=100_000, help="rows per image-l shard")
    ap.add_argument("--image_l_dir", default=None,
                    help="image shard store dir (default: <output>/image-l); give each parallel process its own")
    ap.add_argument("--cpu_threads", type=int, default=16, help="CPU decode fallback threads")
    ap.add_argument("--limit", type=int, default=0, help="cap names per block (smoke test); 0 = all")
    a = ap.parse_args()

    input_dir, out_root = Path(a.input), Path(a.output)
    blocks = sorted(input_dir.glob("block_*.parquet"))
    if a.blocks:
        want = {b.strip() for b in a.blocks.split(",") if b.strip()}
        blocks = [b for b in blocks if b.stem in want]
    if not blocks:
        raise SystemExit(f"no block_*.parquet found in {input_dir}")
    logging.info("input=%s output=%s blocks=%s phase=%s limit=%d",
                 input_dir, out_root, [b.name for b in blocks], a.phase, a.limit)
    out_root.mkdir(parents=True, exist_ok=True)

    if a.phase in ("all", "text"):
        run_text_phase(input_dir, out_root, blocks, a)
    if a.phase in ("all", "image"):
        run_image_phase(input_dir, out_root, blocks, a)
    logging.info("all done -> %s", out_root)


if __name__ == "__main__":
    main()
