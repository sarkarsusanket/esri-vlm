#!/usr/bin/env python3
"""Dense captioning with Qwen3-VL-8B-Instruct on an H100 using vLLM.

Same pipeline as generate_caption_internvl.py (batch parquet processing,
resumable via progress JSONL, one retry pass with light sampling), with the
Qwen-specific prompt construction:

- The image is passed as a chat *content part* and the Qwen chat template
  inserts the image placeholder token. Do NOT put a literal "<image>" tag
  in the text (that is the InternVL convention).
- Qwen3-VL-8B-Instruct is a non-thinking instruct model: no thinking flag
  is needed (its chat template has no enable_thinking branch).

Parallelization (multiple GPUs, even a single parquet file):
    Row-level sharding: shard S of N processes the rows where
    row_index % N == S and writes caption-XX.shard-S-of-N.parquet.
    Launch one process per GPU, then merge:

      for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python3 generate_caption_qwen3vl8b.py \
            --input_dir /path/to/parquet_dir --num_shards 4 --shard $i &
      done
      wait
      python3 generate_caption_qwen3vl8b.py --input_dir /path/to/parquet_dir --merge

    With N=1 (default) the output is plain caption-XX.parquet, exactly like
    the InternVL script, so existing downstream code keeps working.

Troubleshooting:
    "Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist"
    at engine startup: your vLLM's FlashInfer sampling backend JIT-compiles a
    CUDA kernel on first use and needs the CUDA *toolkit* (nvcc). Either
        export VLLM_USE_FLASHINFER_SAMPLING=0     # use the native sampler, no nvcc needed
    or make nvcc available (export CUDA_HOME=<dir containing bin/nvcc>, or
    conda install -c nvidia cuda-toolkit).

Install:
    pip install vllm pyarrow pandas pillow tqdm

Run:
    python generate_caption_qwen3vl8b.py --input_dir /path/to/parquet_dir
"""
from __future__ import annotations

import os
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# Qwen3-VL-8B lives here (bench-verified). Respect an existing HF_HOME if set.
os.environ.setdefault("HF_HOME", "/data/susanket/hf_cache")

import argparse
import io
import json
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

FORBIDDEN = (
    "black background", "cannot determine", "cannot see",
    "image processing", "language model", "provided image", "unable to",
)

# Identical to the production InternVL prompt, minus the leading "<image>\n"
# (the image is a separate chat content part for Qwen models).
PROMPT = (
    "Provide a detailed and exhaustive dense caption for this image. "
    "Analyze the visual content across background, main foreground subjects, "
    "spatial layouts, textures, colors, and contextual relationships. Keep "
    "in mind that this is an aerial image. The key elements should be a list of objects "
    "present in the image, and visible like 'pool', 'red building', 'black building'...\n"
    "Also don't mention something by inventing, or assuming, unless you see an object.\n"
    "Return only this exact JSON shape: "
    '{"summary":"<one sentence summary>","dense_caption":"<detailed paragraph>",'
    '"key_elements":["<element 1>","<element 2>"]}'
)


def fit_gpu_mem_util(requested: float) -> float:
    """Auto-lower gpu_mem_util when other processes occupy the target GPU.

    On shared machines (LM Studio servers, other training jobs) less memory
    is free than on a fresh GPU, and vLLM hard-fails at startup when
    gpu_mem_util x total > free. Check with nvidia-smi and fit.
    """
    import subprocess
    try:
        cudas = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        idxs = None
        if cudas.strip():
            idxs = [int(x) for x in cudas.split(",") if x.strip()]
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            text=True, timeout=20).strip().splitlines()
        rows = [tuple(int(v) for v in l.split(",")[:2]) for l in out if "," in l]
        if idxs is not None:
            rows = [rows[i] for i in idxs if i < len(rows)] or rows
        if not rows:
            return requested
        total, used = min(rows, key=lambda r: r[0] - r[1])  # least-free eligible GPU
        free_gib = (total - used) / 1024.0
        target_gib = requested * total / 1024.0
        if target_gib > free_gib:
            fitted = max(0.30, (free_gib * 0.95) / (total / 1024.0))  # ~5% headroom
            logging.info("GPU has only %.1f GiB free (other processes hold %.1f GiB); "
                         "lowering gpu_mem_util %.2f -> %.2f",
                         free_gib, used / 1024.0, requested, fitted)
            return fitted
    except Exception as e:  # noqa: BLE001
        logging.warning("GPU free-memory pre-check failed (%s); using requested gpu_mem_util", e)
    return requested


def clean_text(v: Any) -> str:
    return " ".join(str(v or "").split()).strip(" \t\r\n\"'")


def parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    for cand in (text, m.group(0) if m else None):
        if cand:
            try:
                return json.loads(cand)
            except json.JSONDecodeError:
                pass
    raise ValueError("Failed to parse valid JSON object.")


def parse_dense_caption(raw: str) -> dict[str, Any]:
    obj = parse_json_object(raw)
    summary = clean_text(obj.get("summary", ""))
    caption = clean_text(obj.get("dense_caption", ""))
    elements = obj.get("key_elements", [])
    if not isinstance(elements, list) or len(elements) < 2:
        raise ValueError("key_elements must be a list with at least 2 items")
    if len(summary) < 10 or len(caption) < 30:
        raise ValueError("Caption or summary is too short")
    low = caption.casefold()
    if any(p in low for p in FORBIDDEN):
        raise ValueError("Dense caption contains prohibited meta text")
    return {"summary": summary, "dense_caption": caption,
            "key_elements": [clean_text(e) for e in elements]}


def decode(item: tuple[str, Any]):
    name, raw = item
    try:
        b = raw["bytes"] if isinstance(raw, dict) else raw
        img = Image.open(io.BytesIO(b))
        img.load()
        return name, img.convert("RGB"), None
    except Exception as e:  # noqa: BLE001
        return name, None, str(e)


def iter_chunks(path: Path, img_col: str, name_col: str, chunk: int,
                skip: set[str], num_shards: int = 1, shard: int = 0):
    pf = pq.ParquetFile(path)
    cols = [img_col] + ([name_col] if name_col in pf.schema_arrow.names else [])
    counter = 0
    for rb in pf.iter_batches(batch_size=chunk, columns=cols):
        imgs = rb.column(img_col).to_pylist()
        names = (rb.column(name_col).to_pylist() if name_col in cols
                 else [f"image_{counter + i}" for i in range(len(imgs))])
        pairs = []
        for i, (n, v) in enumerate(zip(names, imgs)):
            if num_shards > 1 and (counter + i) % num_shards != shard:
                continue
            if n in skip:
                continue
            pairs.append((n, v))
        counter += len(imgs)
        if pairs:
            yield pairs


def build_requests(tok, pil_items):
    # Qwen style: image as a content part; the chat template inserts the
    # image placeholder token, which vLLM's mm processor expands.
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
        tokenize=False, add_generation_prompt=True,
    )
    return [{"prompt": prompt, "multi_modal_data": {"image": img}} for _, img in pil_items]


def run(llm, tok, sp, pil_items):
    outs = llm.generate(build_requests(tok, pil_items), sp, use_tqdm=False)
    res = []
    for (name, _), o in zip(pil_items, outs):
        text = o.outputs[0].text
        try:
            res.append({"file_name": name, "status": "ok", "error": None, **parse_dense_caption(text)})
        except Exception as e:  # noqa: BLE001
            res.append({"file_name": name, "status": "failed", "error": str(e),
                        "summary": "", "dense_caption": "", "key_elements": []})
    return res


def process_single_parquet(
    input_file: Path,
    output_file: Path,
    llm: Any,
    tok: Any,
    sp: Any,
    sp_retry: Any,
    args: argparse.Namespace,
    pool: ThreadPoolExecutor,
) -> None:
    logging.info("Starting processing: %s -> %s (shard %d/%d)",
                 input_file.name, output_file.name, args.shard, args.num_shards)
    progress = output_file.with_suffix(".progress.jsonl")
    done: dict[str, dict] = {}
    if progress.exists():
        for line in progress.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["file_name"]] = r
        logging.info("Resuming %s: %d rows already done", input_file.name, len(done))

    total = pq.ParquetFile(input_file).metadata.num_rows
    if args.num_shards > 1:
        total = math.ceil(total / args.num_shards)
    pbar = tqdm(total=total, initial=len(done), desc=f"Captioning {input_file.name}")

    with open(progress, "a") as pf:
        chunks = iter_chunks(input_file, args.image_column, args.file_name_column,
                             args.chunk_size, set(done), args.num_shards, args.shard)
        for pairs in chunks:
            decoded = list(pool.map(decode, pairs))
            ok = [(n, im) for n, im, e in decoded if im is not None]
            bad = [{"file_name": n, "status": "failed", "error": e, "summary": "",
                    "dense_caption": "", "key_elements": []} for n, im, e in decoded if im is None]

            results = run(llm, tok, sp, ok) if ok else []

            # Retry pass for failures
            imgs = dict(ok)
            retry = [(r["file_name"], imgs[r["file_name"]]) for r in results if r["status"] == "failed"]
            if retry:
                fixed = {r["file_name"]: r for r in run(llm, tok, sp_retry, retry)}
                results = [fixed.get(r["file_name"], r) if r["status"] == "failed" else r for r in results]

            for r in results + bad:
                done[r["file_name"]] = r
                pf.write(json.dumps(r) + "\n")
            pf.flush()
            pbar.update(len(pairs))

    pbar.close()

    # Save final Parquet output and clean up progress JSONL file
    import pandas as pd
    final = pd.DataFrame(list(done.values()))
    final.to_parquet(output_file, index=False)
    if progress.exists():
        progress.unlink()

    n_fail = int((final["status"] == "failed").sum())
    logging.info("Completed %s: %d rows (%d failed) -> %s", input_file.name, len(final), n_fail, output_file.name)


def shard_output_path(input_file: Path, num_shards: int, shard: int) -> Path:
    output_name = input_file.name.replace("image", "caption", 1)  # image-00.parquet -> caption-00.parquet
    if num_shards <= 1:
        return input_file.parent / output_name
    stem = output_name[: -len(".parquet")]
    return input_file.parent / f"{stem}.shard-{shard}-of-{num_shards}.parquet"


def merge_shards(input_dir: Path) -> None:
    """Combine caption-*.shard-I-of-N.parquet shards into caption-*.parquet."""
    import pandas as pd
    shard_files = sorted(input_dir.glob("**/caption-*.shard-*-of-*.parquet"))
    if not shard_files:
        logging.info("No shard files to merge in %s", input_dir)
        return
    groups: dict[tuple[Path, str, int], list[Path]] = {}
    for f in shard_files:
        m = re.match(r"^(.+)\.shard-(\d+)-of-(\d+)\.parquet$", f.name)
        if not m:
            continue
        groups.setdefault((f.parent, m.group(1), int(m.group(3))), []).append(f)

    for (parent, base_name, n), files in sorted(groups.items()):
        if len(files) != n:
            logging.warning("Shard group %s incomplete (%d/%d) — skipping", base_name, len(files), n)
            continue
        frames = [pd.read_parquet(f) for f in sorted(files)]
        out = pd.concat(frames, ignore_index=True)
        final = parent / f"{base_name}.parquet"
        out.to_parquet(final, index=False)
        for f in files:
            f.unlink()
        logging.info("Merged %d shards -> %s (%d rows)", n, final, len(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Directory containing image parquets (e.g. image-00.parquet)")
    ap.add_argument("--image_column", default="image_bytes")
    ap.add_argument("--file_name_column", default="file_name")
    ap.add_argument("--model_name", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--chunk_size", type=int, default=1024, help="Images submitted to vLLM at once.")
    ap.add_argument("--max_new_tokens", type=int, default=400)
    ap.add_argument("--max_num_seqs", type=int, default=256)
    ap.add_argument("--gpu_mem_util", type=float, default=0.92)
    ap.add_argument("--decode_threads", type=int, default=32)
    ap.add_argument("--num_shards", type=int, default=1, help="Number of parallel shards (one per GPU process).")
    ap.add_argument("--shard", type=int, default=0, help="This process's shard index, 0-based.")
    ap.add_argument("--merge", action="store_true", help="Merge caption-*.shard-*-of-*.parquet into caption-*.parquet and exit.")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)

    if args.merge:
        merge_shards(input_dir)
        return

    if args.num_shards > 1 and not (0 <= args.shard < args.num_shards):
        raise SystemExit(f"--shard must be in [0, {args.num_shards - 1}], got {args.shard}")

    # Target all parquet files starting with "image-" or named "image*.parquet"
    all_image_files = sorted(input_dir.glob("**/image*.parquet"))

    if not all_image_files:
        logging.warning("No image parquet files found matching 'image*.parquet' in %s", input_dir)
        return

    # Filter out files that already have completed outputs (for this shard)
    pending_files = []
    for img_path in all_image_files:
        output_path = shard_output_path(img_path, args.num_shards, args.shard)
        if output_path.exists():
            logging.info("Skipping finished file: %s", output_path.name)
            continue
        pending_files.append((img_path, output_path))

    if not pending_files:
        logging.info("All image parquets have already been processed for shard %d/%d!",
                     args.shard, args.num_shards)
        return

    logging.info("Found %d pending parquet file(s) to process (shard %d/%d).",
                 len(pending_files), args.shard, args.num_shards)

    from vllm import LLM, SamplingParams

    # Auto-lower gpu_mem_util if other processes occupy the target GPU.
    args.gpu_mem_util = fit_gpu_mem_util(args.gpu_mem_util)

    # Load model ONCE outside the loop to avoid reload overhead
    llm = LLM(
        model=args.model_name,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=args.gpu_mem_util,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=32768,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 1},
    )
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    sp_retry = SamplingParams(temperature=0.3, top_p=0.9, max_tokens=args.max_new_tokens + 200)

    with ThreadPoolExecutor(args.decode_threads) as pool:
        for input_file, output_file in pending_files:
            process_single_parquet(input_file, output_file, llm, tok, sp, sp_retry, args, pool)

    if args.num_shards > 1:
        logging.info("Shard %d/%d done. When all shards finish, run --merge to combine outputs.",
                     args.shard, args.num_shards)


if __name__ == "__main__":
    main()
