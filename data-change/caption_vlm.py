"""EXPERIMENT: caption the change with the VLM directly (images in, no VQA).

Contrast with caption_vqa.py: here qwen3.5 *looks* at the before/after pair and
writes a free paragraph about ALL visible changes (the VQA-derived captions
typically state only one fact). Purely for comparison / assessment.

Usage:
    python caption_vlm.py --input /data/susanket/vlm/data-change/vqa_test_sample20.jsonl \
        --out /data/susanket/vlm/data-change/captions/vlm_test_sample20.jsonl [--limit 20]
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API = "http://localhost:1234/v1/chat/completions"
MODEL = "qwen/qwen3.8-27b"

SYSTEM = (
    "You are an expert in remote sensing image analysis. You are shown two "
    "aerial/satellite images of the SAME location taken at two different times: "
    "the first is the BEFORE image, the second is the AFTER image. "
    "Describe ALL visible changes between the two images in one paragraph. "
    "Be specific: what changed, where in the scene, and what replaced what. "
    "Cover every distinct change you can see, not just one. "
    "Do not describe things that did not change, and do not speculate about causes."
)


def b64img(path: str) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def call_vlm(rec: dict, max_tokens: int = 1024, timeout: int = 240) -> str:
    body = json.dumps(
        {
            "model": MODEL,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "BEFORE image:"},
                        {"type": "image_url", "image_url": {"url": b64img(rec["before"])}},
                        {"type": "text", "text": "AFTER image:"},
                        {"type": "image_url", "image_url": {"url": b64img(rec["after"])}},
                        {"type": "text", "text": "List and describe all the changes between the two images."},
                    ],
                },
            ],
        }
    ).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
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


def caption_one(rec: dict) -> dict:
    last_err: Exception | None = None
    budgets = (2048, 4096, 6144)  # image reasoning can be long; escalate if budget exhausted
    for attempt, budget in enumerate(budgets):
        try:
            cap = call_vlm(rec, max_tokens=budget)
            out = dict(rec)
            out.pop("text", None)
            out["vlm_caption"] = cap
            out["model"] = MODEL
            return out
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{rec['id']}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    recs = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
    if args.limit:
        recs = recs[: args.limit]

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path = out_path.with_name(out_path.name + ".failed.jsonl")

    done: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    pending = [r for r in recs if r["id"] not in done]
    print(f"total={len(recs)} done={len(done)} pending={len(pending)} out={out_path}")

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
                    if (n_ok + n_fail) % 5 == 0:
                        dt = time.time() - t0
                        print(f"  {n_ok + n_fail}/{len(pending)}  {n_ok / dt:.2f} rec/s  ({dt:.0f}s)")
    print(f"done: ok={n_ok} fail={n_fail} in {time.time() - t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
