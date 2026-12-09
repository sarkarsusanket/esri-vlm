"""Smoke test v2: confirm Qwen3.5-4B via vllm reads a real before|after pair
(side-by-side) and gives a sensible change judgement.

IMPORTANT: all logic lives in main() because vLLM V1 spawns a child process
that re-executes this module with __name__ == "__mp_main__".
"""
import sys, io, json
sys.path.insert(0, "/home/susanket/esri-vlm/preprocess/change_v2")
from common import CORPUS, M4B, IMG, OUT
import pyarrow.parquet as pq
from PIL import Image


def main():
    c = json.loads(open(OUT / "candidate_pairs.jsonl").readline())
    before_fn, after_fn = c["before_file"], c["after_file"]
    print("pair:", c["pair_id"], c["before_year"], "->", c["after_year"], before_fn, after_fn, flush=True)

    need = {before_fn, after_fn}; found = {}
    for i in range(7):
        p = CORPUS / f"image-0{i}.parquet"
        if not p.exists(): continue
        pf = pq.ParquetFile(p)
        for rb in pf.iter_batches(batch_size=200000, columns=["file_name", "image_bytes"]):
            for n, b in zip(rb.column("file_name").to_pylist(), rb.column("image_bytes").to_pylist()):
                if n in need and n not in found: found[n] = b
            if len(found) == len(need): break
        if len(found) == len(need): break
    assert len(found) == 2, f"missing tiles: {need - set(found)}"
    before = Image.open(io.BytesIO(found[before_fn])).convert("RGB")
    after = Image.open(io.BytesIO(found[after_fn])).convert("RGB")
    combo = Image.new("RGB", (before.width * 2 + 8, max(before.height, after.height)), (255, 0, 0))
    combo.paste(before, (0, 0)); combo.paste(after, (before.width + 8, 0))
    combo.save(str(IMG / "smoke_combo.png"))
    print("combo", combo.size, flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=M4B, trust_remote_code=True, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.6, max_num_seqs=8, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 1})
    tok = llm.get_tokenizer()
    PROMPT = (
        "The left half is the BEFORE satellite view and the right half is the AFTER satellite view "
        "of the SAME place, a few years apart. Decide if there is a clear, REAL physical change "
        "(building added/removed, road added/removed, trees added/removed, water appearing/disappearing, "
        "land-use change). Ignore seasonal colour, lighting, shadows, clouds. "
        "Reply EXACTLY two lines: line1 = CHANGED or NOCHANGE ; "
        'line2 = if CHANGED, "TYPE in LOCATION" (e.g. "building in the upper-left area").'
    )
    for label, content in [
        ("styleA (pil in content)", [{"type": "image", "image": combo}, {"type": "text", "text": PROMPT}]),
    ]:
        try:
            msgs = [{"role": "user", "content": content}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
            print(f"\n=== {label} (enable_thinking=False) ===\n<template head> {prompt[:120]!r}")
            out = llm.generate([{"prompt": prompt, "multi_modal_data": {"image": combo}}],
                               SamplingParams(temperature=0.0, max_tokens=60), use_tqdm=False)
            print(f"\n=== {label} OUTPUT ===\n{out[0].outputs[0].text.strip()}")
        except Exception as e:
            print(f"\n=== {label} FAILED: {type(e).__name__}: {str(e)[:200]}")
    print("\nSMOKE TEST DONE", flush=True)


if __name__ == "__main__":
    main()
