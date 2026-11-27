#!/usr/bin/env python3
"""Dense captioning with Qwen3.5-9B (thinking mode OFF) across all GPUs via multiprocessing."""
from __future__ import annotations

import os

os.environ.setdefault("HF_HOME", "/data/susanket/hf_cache")

import argparse
import io
import json
import logging
import multiprocessing as mp
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

FORBIDDEN = (
    "black background", "cannot determine", "cannot see",
    "image processing", "language model", "provided image", "unable to",
)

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


def get_gpu_indices() -> list[int]:
    """Return physical GPU indices to use, honoring CUDA_VISIBLE_DEVICES if set."""
    env_val = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env_val:
        idxs = [int(x.strip()) for x in env_val.split(",") if x.strip()]
        if idxs:
            return idxs
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            timeout=15,
        ).strip().splitlines()
        idxs = [int(line.strip()) for line in out if line.strip().isdigit()]
        if idxs:
            return idxs
    except Exception:  # noqa: BLE001
        pass
    import torch
    return list(range(torch.cuda.device_count()))


def fit_gpu_mem_util(requested: float, physical_gpu_idx: int) -> float:
    """Auto-lower gpu_mem_util if other processes already occupy this GPU."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            text=True,
            timeout=20,
        ).strip().splitlines()
        for line in out:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and int(parts[0]) == physical_gpu_idx:
                total, used = int(parts[1]), int(parts[2])
                free_gib = (total - used) / 1024.0
                target_gib = requested * total / 1024.0
                if target_gib > free_gib:
                    fitted = max(0.30, (free_gib * 0.95) / (total / 1024.0))
                    logging.info(
                        "[GPU %d] %.1f GiB free (%.1f GiB used); lowering gpu_mem_util %.2f -> %.2f",
                        physical_gpu_idx, free_gib, used / 1024.0, requested, fitted,
                    )
                    return fitted
                return requested
    except Exception as e:  # noqa: BLE001
        logging.warning("[GPU %d] Free-memory check failed (%s); keeping %.2f", physical_gpu_idx, e, requested)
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
    return {
        "summary": summary,
        "dense_caption": caption,
        "key_elements": [clean_text(e) for e in elements],
    }


def decode(item: tuple[str, Any]):
    name, raw = item
    try:
        b = raw["bytes"] if isinstance(raw, dict) else raw
        img = Image.open(io.BytesIO(b))
        img.load()
        return name, img.convert("RGB"), None
    except Exception as e:  # noqa: BLE001
        return name, None, str(e)


def iter_file_batches(path: Path, img_col: str, name_col: str, chunk_size: int, skip: set[str]):
    """Yield (start_row, [(name, raw_img), ...]) batches for a parquet file."""
    pf = pq.ParquetFile(path)
    cols = [img_col] + ([name_col] if name_col in pf.schema_arrow.names else [])
    row_offset = 0
    for rb in pf.iter_batches(batch_size=chunk_size, columns=cols):
        imgs = rb.column(img_col).to_pylist()
        names = (
            rb.column(name_col).to_pylist()
            if name_col in cols
            else [f"image_{row_offset + i}" for i in range(len(imgs))]
        )
        pairs = [(n, v) for n, v in zip(names, imgs) if n not in skip]
        start = row_offset
        row_offset += len(imgs)
        if pairs:
            yield start, pairs


def build_requests(tok, pil_items):
    # enable_thinking=False must be a direct kwarg to apply_chat_template.
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return [{"prompt": prompt, "multi_modal_data": {"image": img}} for _, img in pil_items]


def run_batch(llm, tok, sp, pil_items):
    outs = llm.generate(build_requests(tok, pil_items), sp, use_tqdm=False)
    res = []
    for (name, _), o in zip(pil_items, outs):
        text = o.outputs[0].text
        try:
            res.append({"file_name": name, "status": "ok", "error": None, **parse_dense_caption(text)})
        except Exception as e:  # noqa: BLE001
            res.append({
                "file_name": name,
                "status": "failed",
                "error": str(e),
                "summary": "",
                "dense_caption": "",
                "key_elements": [],
            })
    return res


def output_path_for(input_file: Path) -> Path:
    return input_file.parent / input_file.name.replace("image", "caption", 1)


def worker_progress_path(output_file: Path, worker_id: int) -> Path:
    return output_file.with_suffix(f".w{worker_id}.progress.jsonl")


def process_batch_pairs(pairs, llm, tok, sp, sp_retry, pool):
    decoded = list(pool.map(decode, pairs))
    ok = [(n, im) for n, im, e in decoded if im is not None]
    bad = [
        {"file_name": n, "status": "failed", "error": e, "summary": "",
         "dense_caption": "", "key_elements": []}
        for n, im, e in decoded if im is None
    ]
    results = run_batch(llm, tok, sp, ok) if ok else []

    imgs = dict(ok)
    retry = [(r["file_name"], imgs[r["file_name"]]) for r in results if r["status"] == "failed"]
    if retry:
        fixed = {r["file_name"]: r for r in run_batch(llm, tok, sp_retry, retry)}
        results = [fixed.get(r["file_name"], r) if r["status"] == "failed" else r for r in results]

    return results + bad


def finalize_parquet(input_file: Path, output_file: Path, num_workers: int) -> None:
    """Merge per-worker progress files into final caption parquet and clean up temp files."""
    merged: dict[str, dict] = {}
    for wid in range(num_workers):
        p = worker_progress_path(output_file, wid)
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    merged[rec["file_name"]] = rec

    final_df = pd.DataFrame(list(merged.values()))
    final_df.to_parquet(output_file, index=False)

    for wid in range(num_workers):
        p = worker_progress_path(output_file, wid)
        if p.exists():
            p.unlink()

    n_fail = int((final_df["status"] == "failed").sum()) if not final_df.empty else 0
    logging.info("Wrote %s (%d rows, %d failed) from %s", output_file.name, len(final_df), n_fail, input_file.name)


def gpu_worker(
    worker_id: int,
    physical_gpu_idx: int,
    task_queue: mp.Queue,
    done_queue: mp.Queue,
    args: argparse.Namespace,
) -> None:
    # Isolate this worker to its single assigned GPU before importing torch/vllm.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_gpu_idx)

    from vllm import LLM, SamplingParams

    mem_util = fit_gpu_mem_util(args.gpu_mem_util, physical_gpu_idx)
    logging.info("[Worker %d -> GPU %d] Loading %s (gpu_mem_util=%.2f)",
                 worker_id, physical_gpu_idx, args.model_name, mem_util)

    llm = LLM(
        model=args.model_name,
        tensor_parallel_size=1,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=mem_util,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=32768,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 1},
    )
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    sp_retry = SamplingParams(temperature=0.3, top_p=0.9, max_tokens=args.max_new_tokens + 200)

    with ThreadPoolExecutor(args.decode_threads) as pool:
        while True:
            msg = task_queue.get()
            if msg is None:  # Poison pill: shut down
                break

            kind = msg[0]
            if kind == "file":
                _, in_str, out_str, skip_list = msg
                in_path, out_path = Path(in_str), Path(out_str)
                skip = set(skip_list)
                prog_path = worker_progress_path(out_path, worker_id)
                with open(prog_path, "a") as pf:
                    for _, pairs in iter_file_batches(in_path, args.image_column, args.file_name_column, args.chunk_size, skip):
                        rows = process_batch_pairs(pairs, llm, tok, sp, sp_retry, pool)
                        for r in rows:
                            pf.write(json.dumps(r) + "\n")
                        pf.flush()
                        done_queue.put(("progress", out_str, len(pairs)))
                done_queue.put(("file_done", in_str, out_str))

            elif kind == "batch":
                _, out_str, pairs = msg
                out_path = Path(out_str)
                prog_path = worker_progress_path(out_path, worker_id)
                rows = process_batch_pairs(pairs, llm, tok, sp, sp_retry, pool)
                with open(prog_path, "a") as pf:
                    for r in rows:
                        pf.write(json.dumps(r) + "\n")
                    pf.flush()
                done_queue.put(("progress", out_str, len(pairs)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Directory containing image parquets (e.g. image-00.parquet)")
    ap.add_argument("--image_column", default="image_bytes")
    ap.add_argument("--file_name_column", default="file_name")
    ap.add_argument("--model_name", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--chunk_size", type=int, default=1024, help="Rows per batch sent to a worker.")
    ap.add_argument("--max_new_tokens", type=int, default=400)
    ap.add_argument("--max_num_seqs", type=int, default=256)
    ap.add_argument("--gpu_mem_util", type=float, default=0.92)
    ap.add_argument("--decode_threads", type=int, default=16, help="Decode threads per GPU worker.")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    all_image_files = sorted(input_dir.glob("**/image*.parquet"))
    if not all_image_files:
        logging.warning("No image parquet files found matching 'image*.parquet' in %s", input_dir)
        return

    pending: list[tuple[Path, Path]] = []
    for img_path in all_image_files:
        out_path = output_path_for(img_path)
        if out_path.exists():
            logging.info("Skipping already completed output: %s", out_path.name)
            continue
        pending.append((img_path, out_path))

    if not pending:
        logging.info("All image parquets already have outputs in %s.", input_dir)
        return

    gpu_indices = get_gpu_indices()
    num_workers = len(gpu_indices)
    if num_workers == 0:
        raise RuntimeError("No GPUs found.")

    logging.info("Spawning %d GPU worker(s) across GPUs %s for %d file(s).",
                 num_workers, gpu_indices, len(pending))

    ctx = mp.get_context("spawn")
    task_queue: mp.Queue = ctx.Queue(maxsize=num_workers * 4)
    done_queue: mp.Queue = ctx.Queue()

    workers = []
    for wid, phys_gpu in enumerate(gpu_indices):
        p = ctx.Process(target=gpu_worker, args=(wid, phys_gpu, task_queue, done_queue, args))
        p.start()
        workers.append(p)

    try:
        # Collect any existing partial progress from prior interrupted runs
        already_done_by_file: dict[str, set[str]] = {}
        for in_path, out_path in pending:
            seen: set[str] = set()
            for wid in range(num_workers):
                p = worker_progress_path(out_path, wid)
                if p.exists():
                    for line in p.read_text().splitlines():
                        if line.strip():
                            seen.add(json.loads(line)["file_name"])
            already_done_by_file[str(out_path)] = seen

        if len(pending) >= num_workers:
            # File-level dynamic distribution: workers pull whole files from the queue
            total_rows = sum(pq.ParquetFile(inp).metadata.num_rows for inp, _ in pending)
            initial_done = sum(len(v) for v in already_done_by_file.values())
            pbar = tqdm(total=total_rows, initial=initial_done, desc="Captioning parquets")

            for in_path, out_path in pending:
                task_queue.put(("file", str(in_path), str(out_path), list(already_done_by_file[str(out_path)])))

            remaining_files = len(pending)
            file_map = {str(out_path): in_path for in_path, out_path in pending}
            while remaining_files > 0:
                kind, a, b = done_queue.get()
                if kind == "progress":
                    pbar.update(b)
                elif kind == "file_done":
                    in_str, out_str = a, b
                    finalize_parquet(Path(in_str), Path(out_str), num_workers)
                    remaining_files -= 1
            pbar.close()
        else:
            # Fewer files than GPUs: stream chunks dynamically across all GPUs
            for in_path, out_path in pending:
                total_rows = pq.ParquetFile(in_path).metadata.num_rows
                init_done = len(already_done_by_file[str(out_path)])
                pbar = tqdm(total=total_rows, initial=init_done, desc=f"Captioning {in_path.name}")

                in_flight = 0
                for _, pairs in iter_file_batches(
                    in_path, args.image_column, args.file_name_column,
                    args.chunk_size, already_done_by_file[str(out_path)],
                ):
                    task_queue.put(("batch", str(out_path), pairs))
                    in_flight += 1
                    while in_flight >= num_workers * 2:
                        kind, _, count = done_queue.get()
                        if kind == "progress":
                            pbar.update(count)
                            in_flight -= 1

                while in_flight > 0:
                    kind, _, count = done_queue.get()
                    if kind == "progress":
                        pbar.update(count)
                        in_flight -= 1

                pbar.close()
                finalize_parquet(in_path, out_path, num_workers)
    finally:
        for _ in workers:
            task_queue.put(None)
        for p in workers:
            p.join()


if __name__ == "__main__":
    main()