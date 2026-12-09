"""Precompute the frozen-tower features for the RSRCC change dataset.

For every split, reads `captions/captions_{split}.jsonl` (row i: before/after image
paths + caption) and writes, in the same row order:

    <out>/<split>_before.npy   (N, 1 + P, 384) fp16   DINOv2 vit-s14 [CLS + patches] @ 224
    <out>/<split>_after.npy    (N, 1 + P, 384) fp16
    <out>/<split>_caption.npy  (N, 1024)        fp16   Qwen3-Embedding-0.6B EOS state

Both backbones stay frozen afterwards, so these arrays are constants of the
training run.

Design (crash-safe): image indices are sharded across the given GPUs, one process
per GPU; each worker saves its own shard with a plain np.save (fully flushed file),
and the parent concatenates the saved shards into the final arrays. A worker that
dies simply leaves no shard file, and the next round reassigns its indices.

    python preprocess/precompute_change.py \
        --data /data/susanket/vlm/data-change --splits train val test --gpus 1,2,3
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

RES = 224
GRID = RES // 14          # 16
P = GRID * GRID           # 256 patches
HIDDEN = 384             # DINOv2 vit-s14
TEXT_DIM = 1024          # Qwen3-Embedding-0.6B
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_rows(jsonl: Path) -> List[Tuple[str, str, str]]:
    rows = []
    with open(jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows.append((r["before"], r["after"], r["caption"]))
    return rows


def _decode(path: str, size: int) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)
    t = arr.transpose(2, 0, 1) / 255.0
    return (t - MEAN) / STD


def _image_worker(gpu: int, round_no: int, shard: List[int], rows: list, out_dir: str,
                  split: str, batch: int, decode_workers: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch

    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                              pretrained=True, trust_repo=True).cuda()
    backbone.half().eval()

    m = len(shard)
    out_b = np.empty((m, 1 + P, HIDDEN), dtype=np.float16)
    out_a = np.empty((m, 1 + P, HIDDEN), dtype=np.float16)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        for s in range(0, m, batch):
            chunk = shard[s:s + batch]
            fb = [pool.submit(_decode, rows[i][0], RES) for i in chunk]
            fa = [pool.submit(_decode, rows[i][1], RES) for i in chunk]
            xb = torch.from_numpy(np.stack([f.result() for f in fb])).cuda().half()
            xa = torch.from_numpy(np.stack([f.result() for f in fa])).cuda().half()
            with torch.no_grad():
                ob = backbone.forward_features(xb)
                oa = backbone.forward_features(xa)
                out_b[s:s + len(chunk)] = torch.cat(
                    [ob["x_norm_clstoken"].unsqueeze(1), ob["x_norm_patchtokens"]], dim=1
                ).cpu().numpy().astype(np.float16)
                out_a[s:s + len(chunk)] = torch.cat(
                    [oa["x_norm_clstoken"].unsqueeze(1), oa["x_norm_patchtokens"]], dim=1
                ).cpu().numpy().astype(np.float16)
            if (s // batch) % 8 == 0:
                print(f"[img gpu{gpu} r{round_no}] {s + len(chunk)}/{m}  "
                      f"{(time.time() - t0):.0f}s", flush=True)

    # plain file writes: fully flushed before the process exits
    b_dir = Path(out_dir) / f"{split}_shards"
    b_dir.mkdir(parents=True, exist_ok=True)
    np.save(b_dir / f"before_r{round_no}_g{gpu}.npy", out_b)
    np.save(b_dir / f"after_r{round_no}_g{gpu}.npy", out_a)
    print(f"[img gpu{gpu} r{round_no}] DONE {m} rows in {time.time() - t0:.0f}s -> saved", flush=True)


def _text_worker(gpu: int, rows: list, out_path: str, batch: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B",
                                      torch_dtype=torch.bfloat16).cuda().eval()
    texts = [r[2] for r in rows]
    out = np.empty((len(rows), TEXT_DIM), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            ch = texts[s:s + batch]
            enc = tok(ch, padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            h = model(**enc).last_hidden_state[:, -1]  # left padding -> last token is the EOS
            out[s:s + len(ch)] = h.half().cpu().numpy().astype(np.float16)
    np.save(out_path, out)
    print(f"[text gpu{gpu}] DONE {len(texts)} captions in {time.time() - t0:.0f}s -> saved", flush=True)


def _npy_ok(path: Path, shape: tuple, dtype: np.dtype) -> bool:
    """Valid .npy, right shape/dtype, and real (non-zero, finite) content at a few rows."""
    if not path.exists():
        return False
    try:
        a = np.load(path, mmap_mode="r")
        if tuple(a.shape) != tuple(shape) or a.dtype != dtype:
            return False
        n = a.shape[0]
        for i in (0, n // 2, n - 1):
            row = np.asarray(a[i]).astype(np.float32)
            if not (np.isfinite(row).all() and bool(row != 0).any()):
                return False
        return True
    except Exception:
        return False


def _assemble(out: Path, split: str, all_idx: List[int],
              manifest: List[Tuple[int, int, List[int]]]) -> None:
    """Concatenate the saved worker shards (round, gpu, indices) into the final arrays."""
    shards_dir = out / f"{split}_shards"
    have = {
        (round_no, gpu): sorted(indices)
        for (round_no, gpu, indices) in manifest
        if (shards_dir / f"before_r{round_no}_g{gpu}.npy").exists()
        and (shards_dir / f"after_r{round_no}_g{gpu}.npy").exists()
    }
    covered = sorted(set(i for idxs in have.values() for i in idxs))
    if covered != all_idx:
        raise RuntimeError(f"{split}: shards cover {len(covered)}/{len(all_idx)} rows "
                           f"({len(all_idx) - len(covered)} missing); retry")

    # index -> (round, gpu, position within that shard), in all_idx order
    pos_of: dict = {}
    for (r, g, _idxs) in manifest:
        if (r, g) not in have:
            continue
        for j, i in enumerate(have[(r, g)]):
            pos_of[i] = (r, g, j)

    for final_name in (f"{split}_before.npy", f"{split}_after.npy"):
        final = out / final_name
        if _npy_ok(final, (len(all_idx), 1 + P, HIDDEN), np.dtype(np.float16)):
            print(f"[{split}] {final_name}: already complete, skipping assembly", flush=True)
            continue
        final.unlink(missing_ok=True)
        which = "before" if final_name.endswith("before.npy") else "after"
        buf = np.empty((len(all_idx), 1 + P, HIDDEN), dtype=np.float16)
        for i, idx in enumerate(all_idx):
            r, g, j = pos_of[idx]
            buf[i] = np.asarray(np.load(shards_dir / f"{which}_r{r}_g{g}.npy", mmap_mode="r")[j])
            if (i + 1) % 10000 == 0:
                print(f"[{split}] {final_name}: assembled {i + 1}/{len(all_idx)}", flush=True)
        tmp = final.with_name(final.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.lib.format.write_array(fh, buf, allow_pickle=False)
        os.replace(tmp, final)


def precompute_split(split: str, data: Path, out: Path, gpus: List[int],
                     batch: int, decode_workers: int, rounds: int = 3) -> None:
    rows = load_rows(data / "captions" / f"captions_{split}.jsonl")
    n = len(rows)
    print(f"[{split}] {n} rows", flush=True)
    out.mkdir(parents=True, exist_ok=True)

    b_path = out / f"{split}_before.npy"
    a_path = out / f"{split}_after.npy"
    c_path = out / f"{split}_caption.npy"
    all_idx = list(range(n))

    # ---- text stage (one GPU, in parallel with the image stage) ----
    text_ok = _npy_ok(c_path, (n, TEXT_DIM), np.dtype(np.float16))
    text_proc = None
    if not text_ok:
        c_path.unlink(missing_ok=True)
        text_proc = mp.Process(target=_text_worker, args=(gpus[0], rows, str(c_path), 512),
                               name=f"text-{split}")
        text_proc.start()

    # ---- image stage: rounds of GPU shards; workers save shard files ----
    manifest: List[Tuple[int, int, List[int]]] = []  # (round, gpu, indices)
    for rnd in range(1, rounds + 1):
        # which indices are already covered by saved shards?
        covered: set = set()
        for (r, g, idxs) in manifest:
            sd = out / f"{split}_shards"
            if (sd / f"before_r{r}_g{g}.npy").exists() and (sd / f"after_r{r}_g{g}.npy").exists():
                covered.update(idxs)
        missing = [i for i in all_idx if i not in covered]
        if not missing:
            break
        if rnd > 1:
            print(f"[{split}] round {rnd}: {len(missing)} rows still missing, reassigning",
                  flush=True)
        procs = []
        for k, g in enumerate(gpus):
            shard = missing[k::len(gpus)]
            if not shard:
                continue
            manifest.append((rnd, g, shard))
            pr = mp.Process(target=_image_worker,
                            args=(g, rnd, shard, rows, str(out), split, batch, decode_workers),
                            name=f"img-{split}-r{rnd}-g{g}")
            pr.start()
            procs.append(pr)
        for pr in procs:
            pr.join()
        for pr in procs:
            if pr.exitcode != 0:
                print(f"[{split}] worker {pr.name} died (exit {pr.exitcode}); "
                      f"its rows will be reassigned next round", flush=True)

    # ---- assemble final arrays from the saved shards ----
    _assemble(out, split, all_idx, manifest)

    if text_proc is not None:
        text_proc.join()

    # ---- verify ----
    b = np.load(b_path, mmap_mode="r")
    a = np.load(a_path, mmap_mode="r")
    c = np.load(c_path, mmap_mode="r")
    assert b.shape == (n, 1 + P, HIDDEN) and a.shape == (n, 1 + P, HIDDEN) and c.shape == (n, TEXT_DIM)
    for i in (0, n // 2, n - 1):
        rb, ra, rc = np.asarray(b[i]), np.asarray(a[i]), np.asarray(c[i])
        assert np.isfinite(rb).all() and (rb != 0).any(), f"{split} row {i} before corrupt"
        assert np.isfinite(ra).all() and (ra != 0).any(), f"{split} row {i} after corrupt"
        assert np.isfinite(rc).all() and (rc != 0).any(), f"{split} row {i} caption corrupt"
    # full non-zero coverage
    for name, arr in (("before", b), ("after", a), ("caption", c)):
        bad = 0
        for i in range(0, n, max(1, n // 200)):
            if not (np.asarray(arr[i]) != 0).any():
                bad += 1
        if bad:
            raise RuntimeError(f"{split}: {name} has {bad} zero rows in a 200-row sample")
    print(f"[{split}] OK  before{b.shape} after{a.shape} caption{c.shape}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/data/susanket/vlm/data-change")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--out", default=None, help="output dir (default: <data>/emb)")
    ap.add_argument("--gpus", default="1,2,3", help="comma-separated GPU indices")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--decode_workers", type=int, default=32)
    args = ap.parse_args()

    out = Path(args.out or str(Path(args.data) / "emb"))
    out.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    mp.set_start_method("spawn", force=True)
    t0 = time.time()
    for split in args.splits:
        precompute_split(split, Path(args.data), out, gpus, args.batch, args.decode_workers)
    print(f"ALL DONE in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
