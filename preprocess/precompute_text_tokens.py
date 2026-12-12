#!/usr/bin/env python3
"""Pre-compute FULL per-token Qwen3-Embedding-0.6B hidden states for the datav0 summaries.

For the v2 training (2-layer transformer text adapter over ALL tokens), each summary text
"t1 t2 ... tn" (with an explicit EOS appended: "t1 ... tn EOS") is stored as its whole
hidden-state sequence (L, 1024) fp16, L = n+1 - unlike the earlier EOS-only stores.

Inputs  : /data/ssarkar/vlm/datav0/block_XX.parquet   (img_name + summary)
Outputs : <store_dir>/
    shard_XXXX.npy            (N, 1024)  fp16   token rows, concatenated across names in write order
    manifest.json             {stem: [shard_id, start_row, length], ...}
    manifest.<block>.jsonl    per-block fragments (merged into manifest.json per block, crash-safe)

De-duplication is first-occurrence-wins by name stem (blocks are disjoint), identical to the
precomputed EOS stores and the training index. Resumable: names already in the manifest are
skipped and a partial trailing shard is continued.

Run (one process per GPU, disjoint blocks, each with its own store dir)::

    CUDA_VISIBLE_DEVICES=2 python precompute_text_tokens.py --blocks block_01,block_02,block_11 \
        --store_dir /data/ssarkar/vlm/datav0/text-tokens-gpu2
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HOME", "/data/ssarkar/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import ast
import json
import logging
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from numpy.lib import format as nfmt
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DIM = 1024
F16_DESCR = np.dtype(np.float16).str  # '<f2'


def stem_of(name: str) -> str:
    return os.path.splitext(os.path.basename(str(name)))[0]


# --------------------------------------------------------------------------- embedder
class TokenEmbedder:
    """Qwen3-Embedding-0.6B full-sequence: returns ALL token hidden states (right-padded inputs,
    explicit EOS appended as the last stored token) - same conventions as the EOS stores."""

    def __init__(self, model_name: str, device: str, dtype: str = "bfloat16", attn: str = "sdpa",
                 max_length: int = 128, max_tokens: int = 262144, max_bs: int = 2048):
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.device = torch, torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name, torch_dtype=getattr(torch, dtype), attn_implementation=attn
        ).to(self.device).eval()
        self.eos = self.tok.eos_token_id
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos
        self.dim = self.model.config.hidden_size
        assert self.dim == DIM, f"expected hidden size {DIM}, got {self.dim}"
        self.max_length, self.max_tokens, self.max_bs = max_length, max_tokens, max_bs
        logging.info("loaded %s on %s (dim=%d, eos_id=%s)", model_name, device, self.dim, self.eos)

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        ids = self.tok(texts, add_special_tokens=False, truncation=True,
                       max_length=self.max_length - 1)["input_ids"]
        return [x + [self.eos] for x in ids]  # explicit EOS = last token of the stored sequence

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

    def embed_tokens(self, ids: list[list[int]], batches: list[list[int]]):
        """Returns (flat (total_L, DIM) float16 C-contiguous, lens int32 aligned with `ids`).

        NOTE: `batches` reorders sequences (length-sorted), so results are scattered back to the
        ORIGINAL index slots (prefix sums of `lens`) - the flat row for `ids[i]` is
        ``flat[starts[i]:starts[i] + lens[i]]``.
        """
        torch = self.torch
        lens = np.fromiter((len(x) for x in ids), dtype=np.int32, count=len(ids))
        total = int(lens.sum()) if len(ids) else 0
        starts = np.concatenate(([0], np.cumsum(lens[:-1]))) if len(ids) else np.zeros(1, dtype=np.int64)
        out = np.zeros((total, self.dim), dtype=np.float16)
        with torch.inference_mode():
            for b in batches:
                seqs = [np.asarray(ids[i], dtype=np.int64) for i in b]
                B, L = len(seqs), max(s.shape[0] for s in seqs)
                blens = lens[np.asarray(b, dtype=np.intp)]  # b is a non-contiguous subset
                flat = np.concatenate(seqs)
                offs = np.concatenate(([0], np.cumsum(blens)))
                pos = np.arange(len(flat))
                rows = np.searchsorted(offs, pos, side="right") - 1
                arr = np.full((B, L), self.pad, dtype=np.int64)
                arr[rows, pos - offs[rows]] = flat
                mask = (np.arange(L)[None, :] < blens[:, None]).astype(np.int64)
                x = torch.from_numpy(arr).to(self.device, non_blocking=True)
                m = torch.from_numpy(mask).to(self.device, non_blocking=True)
                h = self.model(input_ids=x, attention_mask=m).last_hidden_state  # (B, L, DIM) bf16
                for r, i in enumerate(b):
                    i = int(i)
                    l = int(lens[i])
                    out[int(starts[i]):int(starts[i]) + l] = h[r, :l].half().cpu().numpy()
        return np.ascontiguousarray(out), lens


# --------------------------------------------------------------------------- shard writer
class TokenShardWriter:
    """Appends token rows to ordered (N, 1024) fp16 shards; manifest[name] = [shard, start, len].

    Shards are declared with a nominal row count and the final partial shard's header is fixed on
    finish (npy stores the shape in the header). Resume: existing shards + manifest are picked up
    and a partial trailing shard is continued.
    """

    def __init__(self, out_dir: str, shard_size: int = 1_000_000):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.manifest: dict[str, list[int]] = {}
        self.frag: "Path | None" = None
        self.fh = None
        self.sid = 0
        self.pos = 0

        main = self.out_dir / "manifest.json"
        if main.is_file():
            with open(main, encoding="utf-8") as f:
                self.manifest.update(json.load(f))
        existing = sorted(self.out_dir.glob("shard_*.npy"))
        if existing:
            last = existing[-1]
            last_sid = int(last.stem.split("_")[1])
            rows = min(self._shard_rows(last), self._actual_rows(last))
            if rows < self.shard_size:
                # partial trailing shard: continue appending to it
                self.sid, self.pos = last_sid, rows
                self.fh = open(last, "ab")
                logging.info("[writer] resuming partial shard %s at row %d", last.name, rows)
        self.next_sid = (int(existing[-1].stem.split("_")[1]) + 1) if existing else 0

    @staticmethod
    def _data_offset(path: Path) -> int:
        """Byte offset where the array data starts (magic + ver + hlen + header, incl. v1.0 padding)."""
        with open(path, "rb") as f:
            f.seek(6)
            ver = f.read(1)
            hlen = int.from_bytes(f.read(2 if ver == b"\x01" else 4), "big")
        off = 6 + 1 + (2 if ver == b"\x01" else 4) + hlen
        if ver == b"\x01":
            off += (64 - off % 64) % 64  # numpy v1.0 pads the header to a multiple of 64 bytes
        return off

    @classmethod
    def _shard_rows(cls, path: Path) -> int:
        with open(path, "rb") as f:
            f.seek(6)
            ver = f.read(1)
            hlen = int.from_bytes(f.read(2 if ver == b"\x01" else 4), "big")
            raw = f.read(hlen).decode("latin1")
            header = ast.literal_eval(raw[raw.index("{"):raw.rindex("}") + 1])
        return int(header["shape"][0])

    @classmethod
    def _actual_rows(cls, path: Path) -> int:
        """Rows actually present, from the file size (robust for partially written shards)."""
        size = path.stat().st_size
        return (size - cls._data_offset(path)) // (DIM * 2)

    def _open_shard(self) -> None:
        path = self.out_dir / f"shard_{self.sid:04d}.npy"
        self.fh = open(path, "wb")
        nfmt.write_array_header_1_0(self.fh, {
            "shape": (self.shard_size, DIM),
            "fortran_order": False,
            "descr": F16_DESCR,
        })
        self.pos = 0

    def set_fragment(self, frag_path: str) -> None:
        self.frag = Path(frag_path)

    def add(self, rows: np.ndarray, names: list[str], lens: np.ndarray) -> int:
        """rows (T, DIM) f16 C-contiguous; names/lens aligned. Skips names already in the manifest."""
        i = 0
        written = 0
        frag_fh = open(self.frag, "a") if self.frag is not None else None
        frag_lines: list[str] = []
        for name, l in zip(names, lens):
            l = int(l)
            if name in self.manifest:
                i += l
                continue
            if self.fh is None:
                self.sid = self.next_sid
                self.next_sid += 1
                self._open_shard()
            while l > self.shard_size - self.pos:  # name doesn't fit in the current shard
                self.fh.close()
                self.sid += 1
                self._open_shard()
            start = self.pos
            self.fh.write(rows[i:i + l])
            self.manifest[name] = [self.sid, start, l]
            self.pos += l
            i += l
            written += 1
            if frag_fh is not None:
                frag_lines.append(json.dumps({name: self.manifest[name]}) + "\n")
                if len(frag_lines) >= 65536:
                    frag_fh.write("".join(frag_lines))
                    frag_fh.flush()
                    frag_lines = []
        if frag_fh is not None:
            frag_fh.write("".join(frag_lines))
            frag_fh.flush()
            frag_fh.close()
        return written

    def merge_fragment(self) -> None:
        """Fold the current block's jsonl fragment into manifest.json (crash-safe), then drop it."""
        if self.frag is None or not self.frag.is_file():
            return
        frag_manifest: dict[str, list[int]] = {}
        with open(self.frag, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    k, v = next(iter(json.loads(line).items()))
                    frag_manifest[k] = v
        self.manifest.update(frag_manifest)
        tmp = self.out_dir / "manifest.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f)
        os.replace(tmp, self.out_dir / "manifest.json")
        self.frag.unlink(missing_ok=True)
        self.frag = None

    def finish(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None
        last = self.out_dir / f"shard_{self.sid:04d}.npy"
        if last.is_file() and self.pos < self.shard_size:
            self._rewrite_header(last, self.pos)

    @classmethod
    def _rewrite_header(cls, path: Path, actual_rows: int) -> None:
        off = cls._data_offset(path)
        with open(path, "rb") as f:
            f.seek(off)
            raw = f.read()
        arr = np.frombuffer(raw[:actual_rows * DIM * 2], dtype=np.float16).reshape(actual_rows, DIM)
        tmp = path.with_suffix(path.suffix + ".tmp.npy")  # .npy suffix: np.save keeps the name as-is
        with open(tmp, "wb") as f:
            np.save(f, np.ascontiguousarray(arr), allow_pickle=False)
        os.replace(tmp, path)
        logging.info("[writer] fixed header of %s -> %d rows", path.name, actual_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="/data/ssarkar/vlm/datav0")
    ap.add_argument("--store_dir", required=True)
    ap.add_argument("--blocks", default="", help="comma list of block names (default: all)")
    ap.add_argument("--model_name", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--chunk_rows", type=int, default=16384)
    ap.add_argument("--shard_size", type=int, default=1_000_000, help="tokens per shard (~2 GB)")
    ap.add_argument("--limit", type=int, default=0, help="cap names added in this run (smoke); 0 = all")
    a = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    emb = TokenEmbedder(a.model_name, str(device))
    writer = TokenShardWriter(a.store_dir, shard_size=a.shard_size)

    input_dir = Path(a.input)
    blocks = sorted(input_dir.glob("block_*.parquet"))
    if a.blocks:
        want = {b.strip() for b in a.blocks.split(",") if b.strip()}
        blocks = [b for b in blocks if b.stem in want]
    if not blocks:
        raise SystemExit(f"no block_*.parquet matched in {input_dir}")
    logging.info("input=%s store=%s blocks=%s limit=%d manifest_so_far=%d",
                 input_dir, a.store_dir, [b.name for b in blocks], a.limit, len(writer.manifest))

    run_new = 0
    for block in blocks:
        t0 = time.time()
        pf = pq.ParquetFile(block)
        writer.set_fragment(str(Path(a.store_dir) / f"manifest.{block.stem}.jsonl"))
        chunk: list[tuple[str, str]] = []
        n_dup = n_empty = 0
        stopped = False

        def flush() -> None:
            nonlocal chunk
            if not chunk:
                return
            stems = [c[0] for c in chunk]
            texts = [c[1] for c in chunk]
            chunk = []
            ids = emb.tokenize(texts)
            flat, lens = emb.embed_tokens(ids, emb.plan_batches(ids))
            run_new_local = writer.add(flat, stems, lens)
            logging.debug("flushed %d names", run_new_local)

        for rg in tqdm(range(pf.metadata.num_row_groups), desc=f"text-tokens {block.name}", leave=False):
            t = pf.read_row_group(rg, columns=["img_name", "summary"])
            names = t.column("img_name").to_pylist()
            sums = t.column("summary").to_pylist()
            del t
            for i in range(len(names)):
                st = stem_of(names[i])
                if st in writer.manifest:
                    n_dup += 1
                    continue
                s = sums[i]
                if not (isinstance(s, str) and s.strip()):
                    n_empty += 1
                    continue
                if a.limit and run_new + len(chunk) >= a.limit:
                    remaining = max(0, a.limit - run_new)
                    chunk = chunk[:remaining]
                    stopped = True
                    break
                chunk.append((st, s.strip()))
                if len(chunk) >= a.chunk_rows:
                    before = len(writer.manifest)
                    flush()
                    run_new += len(writer.manifest) - before
                    if a.limit and run_new >= a.limit:
                        stopped = True
                        break
            if stopped:
                break
        if chunk:
            before = len(writer.manifest)
            flush()
            run_new += len(writer.manifest) - before
        writer.merge_fragment()
        logging.info("[text-tokens] %s: +%d new this block (%d dup skipped, %d empty), %.0fs "
                     "-> manifest %d", block.name, run_new, n_dup, n_empty, time.time() - t0,
                     len(writer.manifest))
        if a.limit and run_new >= a.limit:
            break

    writer.finish()
    logging.info("[text-tokens] DONE +%d new names in this run, %d manifest entries -> %s",
                 run_new, len(writer.manifest), a.store_dir)


if __name__ == "__main__":
    main()
