"""Stage 3: fast change detection with Qwen3.5-4B (vllm).

For each candidate pair with complete tiles, build a before|after side-by-side image and ask
the 4B model to decide CHANGED/NOCHANGE and name the change type + rough location.
Resumable via detected.jsonl.

Output: OUT/detected.jsonl
  {pair_id, changed, ctype, location, raw}
"""
import argparse, io, json, re, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, IMG, M4B
from PIL import Image

PROMPT = (
    "The left half is the BEFORE satellite view and the right half is the AFTER satellite view "
    "of the SAME place, 4-12 years apart. Decide if there is a clear, STRUCTURAL, permanent change "
    "to the landscape. VALID changes (pick ONE type from this list): "
    "new building; building removed; new road; road removed; new water body; water body removed; "
    "deforestation (a forest patch cleared to bare ground or field); new trees planted; "
    "land-use change (e.g. field to urban, or urban to field); new parking lot or infrastructure; "
    "new mining or quarry. "
    "STRICTLY INVALID — answer NOCHANGE if the ONLY difference is any of these: seasonal vegetation "
    "or leaf-on/leaf-off, greener or browner crops or grass, snow, soil or water colour, lighting, "
    "shadows, clouds or cloud shadow, image sharpness, or camera/sensor differences. "
    "When in doubt, answer NOCHANGE. "
    "Reply EXACTLY two lines: line1 = CHANGED or NOCHANGE ; "
    'line2 = if CHANGED, "TYPE in LOCATION" using one of the valid types above, e.g. '
    '"new building in the upper-left area", "deforestation across the centre", "new road in the lower-right".'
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

# canonical type set (longest-first so "building removed" beats "new building" etc.)
TYPES = [
    "new parking lot or infrastructure",
    "new water body", "water body removed",
    "new mining or quarry", "new trees planted",
    "building removed", "new building",
    "land-use change", "land use change",
    "new road", "road removed",
    "deforestation",
]

def parse(raw):
    t = (raw or "").strip()
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    first = lines[0].upper() if lines else ""
    changed = "CHANGED" in first and "NOCHANGE" not in first and "NO CHANGE" not in first
    detail = lines[1] if len(lines) > 1 else ""
    if not detail and (" in " in first.lower() or "across" in first.lower()):
        detail = first
    ctype = location = ""
    low = (detail or "").lower()
    if low:
        for typ in TYPES:
            if typ in low:
                ctype = typ.replace("land use change", "land-use change")
                location = low.replace(typ, " ", 1).strip(" ,;-")
                location = re.sub(r"^(in|across|at|near|within)\s+(the\s+)?", "", location).strip()
                break
        else:
            # no canonical type matched: use " in " split as fallback
            if " in " in low:
                ctype, location = [s.strip() for s in low.split(" in ", 1)]
            else:
                ctype = low[:40]
    return changed, ctype, location, t

def main(chunk=128, workers=16, only_changed_out=True, shard=0, nshards=1):
    import shardutil
    pairs = [json.loads(l) for l in open(OUT / "candidate_pairs.jsonl")]
    canon = OUT / "detected.jsonl"
    done = shardutil.load_done(canon, shard)
    todo = [c for c in pairs if c["pair_id"] not in done]
    todo = shardutil.shard_slice(todo, shard, nshards)
    print(f"stage3 [shard {shard}/{nshards}]: {len(pairs):,} pairs, {len(todo):,} to do", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=M4B, trust_remote_code=True, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.9, max_num_seqs=256, max_num_batched_tokens=32768,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 1})
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=60)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)

    outp = shardutil.shard_path(canon, shard) if nshards > 1 else canon
    with open(outp, "a") as out, ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(todo), chunk):
            batch = todo[i:i + chunk]
            decoded = list(pool.map(load_combo, [c["pair_id"] for c in batch]))
            items = [r for r in decoded if r[1] is not None]
            if not items:
                print(f"  stage3 {i+len(batch)}/{len(todo)}  (no decodable images)", flush=True)
                continue
            ids = [it[0] for it in items]
            reqs = [{"prompt": prompt, "multi_modal_data": {"image": it[1]}} for it in items]
            outs = llm.generate(reqs, sp, use_tqdm=False)
            for pid, o in zip(ids, outs):
                changed, ctype, location, raw = parse(o.outputs[0].text)
                rec = {"pair_id": pid, "changed": changed, "ctype": ctype,
                       "location": location, "raw": raw}
                out.write(json.dumps(rec) + "\n")
            out.flush()
            if (i // chunk) % 5 == 0:
                print(f"  stage3 {i+len(batch)}/{len(todo)}", flush=True)
    print(f"stage3 [shard {shard}/{nshards}] complete.", flush=True)

if __name__ == "__main__":
    import argparse
    import shardutil
    ap = argparse.ArgumentParser()
    shardutil.add_shard_args(ap)
    a = ap.parse_args()
    main(shard=a.shard, nshards=a.nshards)
