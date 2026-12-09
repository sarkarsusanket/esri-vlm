"""Judge faithfulness of captions against their VQA (no facts may be added).

Uses the local 27B (LM Studio) as judge over captions produced by any model.
Judge contract: strict JSON {"faithful": bool, "added_facts": str}.

Usage:
    python judge_faithfulness.py --vqa vqa_test_sample200.jsonl --caps ab_9b_test200.jsonl \
        --out judge_9b_test200.jsonl [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API = os.environ.get("JUDGE_API", "http://localhost:1234/v1/chat/completions")
JUDGE = os.environ.get("JUDGE_MODEL", "qwen/qwen3.8-27b")

SYSTEM = (
    "You are a strict faithfulness auditor. You are given a VQA (question + correct "
    "answer) about a change between two aerial images, and a candidate caption. "
    "Decide whether the caption states ANY fact that is not contained in the question "
    "or the correct answer (added objects, locations, numbers, conditions, or negations "
    "that flip the meaning). Minor rewording and tense changes are fine. "
    "Respond with ONLY a JSON object: {\"faithful\": true|false, \"added_facts\": \"<the added fact(s), or empty string>\"}."
)


def user_prompt(vqa: dict, caption: str) -> str:
    if vqa["answer_type"] == "mc":
        answer = vqa["answer_resolved"]
    else:
        answer = "Yes" if vqa["answer_resolved"] == "yes" else "No"
    return (
        f"VQA:\n**Question:** {vqa['question']}\n\n**Answer:** {answer}\n\n"
        f"Candidate caption:\n{caption}"
    )


def judge(vqa: dict, caption: str, timeout: int = 120) -> dict:
    body = json.dumps(
        {
            "model": JUDGE,
            "temperature": 0,
            "max_tokens": 300,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_prompt(vqa, caption)},
            ],
        }
    ).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    content = d["choices"][0]["message"].get("content") or ""
    s = content.strip()
    i, j = s.find("{"), s.rfind("}")
    if i == -1 or j == -1:
        raise RuntimeError(f"no JSON in judge response: {s[:200]}")
    return json.loads(s[i : j + 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vqa", required=True)
    ap.add_argument("--caps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    vqa = {r["id"]: r for r in map(json.loads, open(args.vqa))}
    caps = {r["id"]: r for r in map(json.loads, open(args.caps))}
    ids = sorted(set(vqa) & set(caps))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    pending = [i for i in ids if i not in done]
    print(f"total={len(ids)} done={len(done)} pending={len(pending)}")

    t0 = time.time()
    n_ok = 0
    lock = threading.Lock()
    with out_path.open("a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(judge, vqa[i], caps[i]["caption"]): i for i in pending}
            for fut in as_completed(futs):
                rid = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:  # noqa: BLE001
                    res = {"faithful": None, "added_facts": f"JUDGE_ERROR: {e}"}
                rec = {"id": rid, "model": caps[rid]["model"], **res}
                with lock:
                    n_ok += 1
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
    unfaithful = [
        json.loads(l)
        for l in out_path.read_text().splitlines()
        if l.strip() and json.loads(l)["faithful"] is False
    ]
    print(f"judged {n_ok} in {time.time() - t0:.0f}s")
    print(f"unfaithful: {len(unfaithful)}")
    for u in unfaithful[:10]:
        print(f"  {u['id']}: {u['added_facts'][:120]}")


if __name__ == "__main__":
    main()
