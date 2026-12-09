"""Stage 4: caption confirmed-changed pairs with Qwen3.5-9B (vllm).

1-3 factual sentences describing the physical change (what, where, direction),
grounded in the pixels (before|after side-by-side). Resumable via captioned.jsonl.

Output: OUT/captioned.jsonl
  {pair_id, caption, raw}
"""
import json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, IMG, M9B
from PIL import Image

PROMPT = (
    "The left half is the BEFORE satellite view and the right half is the AFTER satellite view "
    "of the SAME place, a few years apart. Describe the physical change between them in 1-3 "
    "factual sentences. State: (1) WHAT changed (a building, road, trees, water body, land use, etc.), "
    "(2) WHERE in the image (e.g. 'in the upper-left area', 'across the centre', 'in the lower-right'), "
    "and (3) the DIRECTION (added / removed / replaced / expanded). Ignore seasonal colour, lighting, "
    "shadows and clouds. Do not comment on image quality or resolution. Be concrete and only state "
    "what is actually visible. Output the sentences only, no preamble, no JSON."
)

def load_combo(pid):
    try:
        b = Image.open(IMG / f"{pid}_before.png").convert("RGB")
        a = Image.open(IMG / f"{pid}_after.png").convert("RGB")
        h = max(b.height, a.height)
        combo = Image.new("RGB", (b.width + a.width + 8, h), (255, 0, 0))
        combo.paste(b, (0, 0)); combo.paste(a, (b.width + 8, 0))
        return pid, combo, None
    except Exception as e:
        return pid, None, str(e)

def main(chunk=96, workers=16, shard=0, nshards=1):
    import shardutil
    # changed pairs from stage 3
    changed = []
    for l in open(OUT / "detected.jsonl"):
        r = json.loads(l)
        if r.get("changed"):
            changed.append(r)
    canon = OUT / "captioned.jsonl"
    done = shardutil.load_done(canon, shard)
    todo = [c for c in changed if c["pair_id"] not in done]
    todo = shardutil.shard_slice(todo, shard, nshards)
    print(f"stage4 [shard {shard}/{nshards}]: {len(changed):,} changed pairs, {len(todo):,} to do", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=M9B, trust_remote_code=True, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.9, max_num_seqs=128, max_num_batched_tokens=32768,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 1})
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=120)
    content = [{"type": "image", "image": "<image>"}, {"type": "text", "text": PROMPT}]
    prompt = tok.apply_chat_template([{"role": "user", "content": content}],
                                    tokenize=False, add_generation_prompt=True, enable_thinking=False)

    outp = shardutil.shard_path(canon, shard) if nshards > 1 else canon
    with open(outp, "a") as out, ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(todo), chunk):
            batch = todo[i:i + chunk]
            decoded = [r for r in pool.map(load_combo, [c["pair_id"] for c in batch]) if r[1] is not None]
            if not decoded:
                continue
            ids = [d[0] for d in decoded]
            reqs = [{"prompt": prompt, "multi_modal_data": {"image": d[1]}} for d in decoded]
            outs = llm.generate(reqs, sp, use_tqdm=False)
            for pid, o in zip(ids, outs):
                cap = " ".join(o.outputs[0].text.split()).strip()
                out.write(json.dumps({"pair_id": pid, "caption": cap, "raw": o.outputs[0].text}) + "\n")
            out.flush()
            if (i // chunk) % 5 == 0:
                print(f"  stage4 {i+len(batch)}/{len(todo)}", flush=True)
    print(f"stage4 [shard {shard}/{nshards}] complete.", flush=True)

if __name__ == "__main__":
    import argparse
    import shardutil
    ap = argparse.ArgumentParser()
    shardutil.add_shard_args(ap)
    a = ap.parse_args()
    main(shard=a.shard, nshards=a.nshards)
