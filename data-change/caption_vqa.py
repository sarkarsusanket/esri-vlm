"""Convert RSRCC VQA records into single-fact captions using the local qwen3.5 (LM Studio).

The VQA (question + answer) is the ONLY source of facts; images are never used.
Each caption is one or two sentences, each sentence exactly one fact, in present
tense, e.g.:

    Q: In the western section of the neighborhood, has a tree been planted at the
       front corner of a residential lot near the curved street?   A: Yes
    -> a new tree is planted at the front corner of a residential lot near the
       curved street in the western section

Notes:
  * the model is a *thinking* model: reasoning tokens are generated before the
    answer and cannot be disabled, so max_tokens must leave headroom for them
    (default 1024). A response with empty content means the budget was exhausted
    by reasoning -> we retry once with a larger budget.
  * resume-safe: output is a JSONL of completed records; already-captioned ids
    are skipped on re-run.
  * failures after all retries are logged to <out>.failed.jsonl (id + error) so
    they can be inspected and re-run.

Usage:
    python caption_vqa.py --split train --limit 20 --out captions_train_sample20.jsonl
    python caption_vqa.py --split train                      # full run (resumable)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API = os.environ.get("VQA_API", "http://localhost:1234/v1/chat/completions")
MODEL = os.environ.get("VQA_MODEL", "qwen/qwen3.8-27b")
DATA = Path("/data/susanket/vlm/data-change")

SYSTEM = """You convert a visual question-answering (VQA) record about a change between two satellite/aerial images (before and after) into a short factual caption.
Rules:
1. The question and the answer are the ONLY sources of facts. Do not add, infer, or assume anything not stated in them.
2. Write the caption as a neutral statement of fact about the change, in present tense, e.g. 'a new tree is planted at the front corner of the residential lot in the western section'.
3. Use one or two sentences; each sentence is exactly one fact.
4. For a No answer, state that the described change did NOT occur, using only the words of the question.
5. Keep the location and details exactly as given. Do not mention that this came from a question or an answer.
6. Output ONLY the caption text, nothing else."""


def user_prompt(rec: dict) -> str:
    if rec["answer_type"] == "mc":
        answer = rec["answer_resolved"]
    else:
        answer = "Yes" if rec["answer_resolved"] == "yes" else "No"
    return f"**Question:** {rec['question']}\n\n**Answer:** {answer}"


def call_llm(user: str, max_tokens: int = 1024, timeout: int = 180, no_think: bool = False) -> str:
    body = {
        "model": MODEL,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
    }
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        API, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    if not content:
        raise RuntimeError(
            f"empty content (finish={d['choices'][0].get('finish_reason')}, "
            f"reasoning_chars={len(msg.get('reasoning_content') or '')})"
        )
    return content


THINKING_LEAK = re.compile(r"(?i)^\s*(thinking process|let me (think|analyze|break))|^\s*\d+\.\s+\*\*")


def caption_one(rec: dict) -> dict:
    user = user_prompt(rec)
    force_no_think = os.environ.get("VQA_NO_THINK") == "1"
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            # attempts escalate: normal -> no-thinking (some builds leak reasoning into content)
            no_think = force_no_think or attempt >= 2
            caption = call_llm(user, max_tokens=1024, no_think=no_think)
            if THINKING_LEAK.search(caption) or len(caption) > 600:
                raise RuntimeError(f"thinking leaked / implausible length ({len(caption)} chars)")
            out = dict(rec)
            out.pop("text", None)  # keep the flat record lean; raw text stays in vqa_*.jsonl
            out["caption"] = caption
            out["model"] = MODEL
            return out
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{rec['id']}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--input", default="", help="override input jsonl (default vqa_<split>.jsonl)")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0, help="deterministic sample order when --limit")
    args = ap.parse_args()

    in_path = Path(args.input) if args.input else DATA / f"vqa_{args.split}.jsonl"
    records = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.limit:
        import random

        rng = random.Random(args.seed)
        records = rng.sample(records, min(args.limit, len(records)))

    out_dir = DATA / "captions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / f"captions_{args.split}.jsonl"
    out_path = out_path.resolve()
    failed_path = out_path.with_name(out_path.name + ".failed.jsonl")

    done: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    pending = [r for r in records if r["id"] not in done]
    print(f"[{args.split}] total={len(records)} done={len(done)} pending={len(pending)} out={out_path}")

    t0 = time.time()
    n_ok = n_fail = 0
    lock = threading.Lock()
    with out_path.open("a", encoding="utf-8") as out, failed_path.open("a", encoding="utf-8") as fail:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(caption_one, r): r for r in pending}
            for fut in as_completed(futs):
                rec = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:  # noqa: BLE001
                    with lock:
                        n_fail += 1
                        fail.write(json.dumps({"id": rec["id"], "error": str(e)}, ensure_ascii=False) + "\n")
                        fail.flush()
                        print(f"  FAIL {rec['id']}: {e}", file=sys.stderr)
                    continue
                with lock:
                    n_ok += 1
                    out.write(json.dumps(res, ensure_ascii=False) + "\n")
                    out.flush()
                    if (n_ok + n_fail) % 20 == 0:
                        dt = time.time() - t0
                        print(f"  {n_ok + n_fail}/{len(pending)}  {n_ok / dt:.2f} rec/s  ({dt:.0f}s)")
    dt = time.time() - t0
    print(f"done: ok={n_ok} fail={n_fail} in {dt:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
