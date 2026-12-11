#!/usr/bin/env python3
"""Build caption-14.parquet for the eval shard (image-14.parquet) using the EXISTING eval labels.

datav1 caption schema (exact):
  file_name, status, error, summary, dense_caption, key_elements (list),
  cf_dense_caption, cf_edits, cf_status, translated_col, translated_lang

Text derivation (no VLM - labels are the ground truth):
  * class datasets (CLRS, NWPU_images, Optimal31, RSC11, RSICB128, RSSCN7, WHU-RS19):
      label = class folder name
      summary       = "An aerial view of {label}."
      dense_caption = 2 fixed true sentences containing the label
      key_elements  = [label]
      cf_dense      = same sentences with the label swapped for a DIFFERENT class
                      (deterministic, perfect hard negative, no LLM needed)
  * caption datasets (RSICD, RSITMD, UCM):
      dense_caption = the ground-truth caption (light punctuation cleanup)
      summary       = first sentence of the caption
      key_elements  = Qwen2.5-7B-Instruct extraction from the caption (LLM)
      cf_dense      = per-sentence hard-negative edits, same SYSTEM/SHOTS and
                      validation as generate_cf.py (Qwen2.5-7B-Instruct + rule fallback)

translated_col/translated_lang: M2M100-418M translation of the summary into a random
target language per row (same languages as preprocess/translate.py).

Phases (run separately so each can be sharded across GPUs / resumed):
  python preprocess/build_eval_captions.py units          # write unit lists (CPU)
  python preprocess/build_eval_captions.py ke   --rank R --world W   # key_elements LLM (1 GPU each)
  python preprocess/build_eval_captions.py cf   --rank R --world W   # cf sentence edits (1 GPU each)
  python preprocess/build_eval_captions.py translate                                            # M2M100 (1 GPU)
  python preprocess/build_eval_captions.py assemble       # write caption-14.parquet (CPU)
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import random
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent
EVAL_ROOT = Path("/data/ssarkar/vlm/eval")
OUT_ROOT = Path("/data/ssarkar/vlm/datav1")
SHARD_ID = "14"
WORK = Path("/tmp/opencode/eval14")

CLASS_DATASETS = ["CLRS", "NWPU_images", "Optimal31", "RSC11", "RSICB128", "RSSCN7", "WHU-RS19"]
CAP_DATASETS = ["RSICD", "RSITMD", "UCM"]
IMG_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}

LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
TRANSLATE_MODEL = "facebook/m2m100_418M"

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
_SENT_SPLIT = re.compile(r"((?<=[.!?])\s+)")


def sanitize(s: str) -> str:
    return _SAFE.sub("_", s).strip("_")


# ---------------------------------------------------------------------------
# generate_cf.py machinery (SYSTEM/SHOTS/parse/validate) - reuse verbatim
# ---------------------------------------------------------------------------
def _load_generate_cf():
    spec = importlib.util.spec_from_file_location("generate_cf", str(REPO / "preprocess" / "generate_cf.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GC = None


def get_gc():
    global GC
    if GC is None:
        GC = _load_generate_cf()
    return GC


def clean_and_deduplicate_keywords(raw_text: str) -> str:
    """Same cleaning as preprocess/generate-captions.py."""
    if not raw_text:
        return ""
    raw_items = raw_text.split(",")
    cleaned_items = []
    seen = set()
    for item in raw_items:
        cleaned = re.sub(r"[\[\]\(\)\"']", "", item).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            cleaned_items.append(cleaned)
    return ", ".join(cleaned_items)


def clean_caption(t: str) -> str:
    t = " ".join(str(t or "").split())
    t = re.sub(r"([.!?])(?=[A-Za-z])", r"\1 ", t)          # "large.next" -> "large. next"
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\.\s*\.", ".", t)
    t = re.sub(r"(?<=[.!?])\s+([a-z])", lambda m: m.group(1).upper(), t)
    if t and not t[0].isupper():
        t = t[0].upper() + t[1:]
    return t


# ---------------------------------------------------------------------------
# Label collection (same file_name convention as accumulate_eval_images.py)
# ---------------------------------------------------------------------------
def collect_labels() -> dict[str, dict]:
    labels: dict[str, dict] = {}
    for ds in CLASS_DATASETS:
        ds_dir = EVAL_ROOT / "image-class" / ds
        if not ds_dir.is_dir():
            continue
        for cls_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            label = sanitize(cls_dir.name)
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
                    continue
                fn = f"{ds}_{label}_{sanitize(Path(f.name).stem)}"
                labels[fn] = {"kind": "class", "label": label, "ds": ds}
    for ds in CAP_DATASETS:
        p = EVAL_ROOT / "image-cap" / f"{ds}.parquet"
        if not p.exists():
            continue
        t = pq.read_table(str(p), columns=["filename", "caption"]).to_pandas()
        for fn, cap in zip(t["filename"], t["caption"]):
            stem = Path(str(fn)).name
            stem = Path(stem).stem
            labels[f"{ds}_{sanitize(stem)}"] = {"kind": "cap", "caption": str(cap or ""), "ds": ds}

    # disambiguate the known collision the same way accumulate did: lakeshore(868).jpg/.tif
    dup_base = "RSICB128_lakeshore_lakeshore_868"
    if dup_base in labels:
        del labels[dup_base]
        labels[dup_base + "_jpg"] = {"kind": "class", "label": "lakeshore", "ds": "RSICB128"}
        labels[dup_base + "_tif"] = {"kind": "class", "label": "lakeshore", "ds": "RSICB128"}
    return labels


def class_vocabulary() -> list[str]:
    voc: set[str] = set()
    for ds in CLASS_DATASETS:
        ds_dir = EVAL_ROOT / "image-class" / ds
        if not ds_dir.is_dir():
            continue
        voc.update(sanitize(p.name) for p in ds_dir.iterdir() if p.is_dir())
    return sorted(voc)


# ---------------------------------------------------------------------------
# Phase: units
# ---------------------------------------------------------------------------
def phase_units():
    WORK.mkdir(parents=True, exist_ok=True)
    img_names = pq.read_table(str(OUT_ROOT / f"image-{SHARD_ID}.parquet"), columns=["file_name"]).column("file_name").to_pylist()
    labels = collect_labels()
    missing = [n for n in img_names if n not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} image rows have no label, e.g. {missing[:3]}")

    voc = class_vocabulary()
    ke_units, cf_units = [], []
    meta = {}

    for row_idx, fn in enumerate(img_names):
        lab = labels[fn]
        if lab["kind"] == "class":
            label = lab["label"]
            summary = f"An aerial view of {label}."
            dense = (f"This is an overhead aerial image. "
                     f"The scene shows {label} as the dominant land-cover or structure type.")
            key_elements = [label]
            # deterministic hard negative: swap the class for a different one
            i = voc.index(label)
            n = len(voc)
            j = (i + 1 + (zlib.crc32(fn.encode()) % (n - 1))) % n
            swap = voc[j]
            cf = (f"This is an overhead aerial image. "
                  f"The scene shows {swap} as the dominant land-cover or structure type.")
            meta[fn] = {
                "summary": summary, "dense": dense, "key_elements": key_elements,
                "cf": cf,
                "cf_edits": [{"find": label, "replace": swap, "sentence": 1}],
                "cf_status": "ok",
            }
        else:
            cap = clean_caption(lab["caption"])
            parts = _SENT_SPLIT.split(cap)
            sents, seps = parts[0::2], parts[1::2]
            summary = sents[0].strip() if sents else cap
            dense = cap
            meta[fn] = {"summary": summary, "dense": dense, "sentences": sents, "seps": seps}
            ke_units.append({"u": len(ke_units), "row": row_idx, "file_name": fn, "text": cap})
            for j, s in enumerate(sents):
                if len(s.split()) >= 4:
                    types = list(GC_TYPE_WEIGHTS.keys())
                    r = random.Random(zlib.crc32(fn.encode()) + j)
                    cf_units.append({
                        "u": len(cf_units), "row": row_idx, "file_name": fn, "s": j,
                        "text": s, "type": r.choices(types, list(GC_TYPE_WEIGHTS.values()))[0],
                    })

    (WORK / "ke_units.jsonl").write_text("\n".join(json.dumps(u) for u in ke_units) + "\n")
    (WORK / "cf_units.jsonl").write_text("\n".join(json.dumps(u) for u in cf_units) + "\n")
    (WORK / "meta.json").write_text(json.dumps(meta))
    print(f"units: {len(img_names):,} rows | {len(ke_units):,} key-element units | "
          f"{len(cf_units):,} cf sentences | {len(voc)} classes in swap vocabulary")


GC_TYPE_WEIGHTS = {"color": 3.0, "count": 2.0, "direction": 2.0, "material": 1.5, "shape": 1.0,
                   "object": 2.0, "presence": 1.5, "state": 1.0, "relation": 1.0}


# ---------------------------------------------------------------------------
# LLM worker (Qwen2.5-7B-Instruct), one per GPU
# ---------------------------------------------------------------------------
def _build_llm(rank: int):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(rank % 8))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    return tok, model, dev


def _chat_prompt(tok, text: str) -> str:
    try:
        return tok.apply_chat_template([{"role": "user", "content": text}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template([{"role": "user", "content": text}],
                                       tokenize=False, add_generation_prompt=True)


KE_PROMPT = (
    "Given the description of an aerial/satellite image below, list the land cover types, "
    "structures, surface features and geographic concepts it mentions. "
    "Return ONLY a single comma-separated list of short keywords or phrases (1 to 4 words each). "
    "Do NOT include introductory text, labels like 'Keywords:', or markdown. "
    "Format strictly as item1, item2, item3.\n\n"
    "DESCRIPTION: {text}"
)


def phase_llm(task: str, rank: int, world: int, batch_size: int = 64, max_new: int = 96):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(rank % 8))  # before importing generate_cf / torch
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    gc = get_gc()
    units = [json.loads(l) for l in (WORK / f"{task}_units.jsonl").read_text().splitlines() if l.strip()]
    my = units[rank::world]
    out_path = WORK / f"{task}_rank{rank:02d}.jsonl"
    done: dict[int, dict] = {}
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["u"]] = r
    todo = [u for u in my if u["u"] not in done]
    print(f"[{task} rank {rank}/{world}] {len(my)} units, {len(done)} done, {len(todo)} todo", flush=True)

    import torch
    tok, model, dev = _build_llm(rank)
    t0 = time.time()
    with open(out_path, "a") as f:
        for s0 in range(0, len(todo), batch_size):
            chunk = todo[s0:s0 + batch_size]
            if task == "ke":
                prompts = [_chat_prompt(tok, KE_PROMPT.replace("{text}", u["text"])) for u in chunk]
                mnt = 80
            else:
                prompts = [_chat_prompt(tok, gc.user_msg(1, u["type"], u["text"])) for u in chunk]
                mnt = 90
            enc = tok(prompts, add_special_tokens=False, padding=True, truncation=True,
                      max_length=1024, return_tensors="pt").to(dev)
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=mnt, do_sample=True,
                                     temperature=0.5, top_p=0.9, pad_token_id=tok.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for u, raw in zip(chunk, texts):
                r = {"u": u["u"]}
                if task == "ke":
                    items = [x.strip() for x in clean_and_deduplicate_keywords(raw).split(",") if x.strip()]
                    if len(items) < 1:
                        words = [w for w in re.findall(r"[A-Za-z]{4,}", u["text"])
                                 if w.lower() not in {"there", "image", "shown", "scene", "visible",
                                                      "which", "these", "these", "other", "large"}]
                        items = list(dict.fromkeys(w.lower() for w in words))[:8] or ["scene"]
                    r["items"] = items
                else:
                    try:
                        edits = gc.parse_edits(raw)
                        cf, reason = gc.build_cf(u["text"], edits, 1)
                    except ValueError as e:
                        cf, reason = None, str(e)
                    if cf is None:
                        # rule fallback: direction swap, else presence flip "a X" -> "no X"
                        cf, edits = _rule_fallback(u["text"])
                        if cf is None:
                            r.update({"cf": None, "status": "failed:" + reason})
                        else:
                            r.update({"cf": cf, "edits": edits, "status": "fallback_rule"})
                    else:
                        r.update({"cf": cf, "edits": [{"find": a, "replace": b} for a, b in edits],
                                 "status": "ok"})
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if (s0 // batch_size) % 50 == 0:
                f.flush()
                dt = time.time() - t0
                rate = (s0 + len(chunk)) / dt if dt > 0 else 0
                print(f"  [{task} rank {rank}] {s0 + len(chunk)}/{len(todo)} "
                      f"({rate:.0f} units/s)", flush=True)
    print(f"[{task} rank {rank}] done in {time.time()-t0:.0f}s", flush=True)


_DIR_SWAP = {"north": "south", "south": "north", "east": "west", "west": "east",
            "left": "right", "right": "left", "top": "bottom", "bottom": "top",
            "upper": "lower", "lower": "upper", "northern": "southern", "southern": "northern",
            "eastern": "western", "western": "eastern"}


def _rule_fallback(sentence: str):
    low = sentence.lower()
    for a, b in _DIR_SWAP.items():
        m = re.search(r"\b" + a + r"\b", low)
        if m:
            new = sentence[:m.start()] + b + sentence[m.end():]
            return new, [{"find": sentence[m.start():m.end()], "replace": b}]
    m = re.search(r"\b(an?)\s+([A-Za-z][\w-]*)", sentence)
    if m:
        new = sentence[:m.start()] + "no " + m.group(2) + sentence[m.end():]
        return new, [{"find": m.group(1) + " " + m.group(2), "replace": "no " + m.group(2)}]
    return None, []


# ---------------------------------------------------------------------------
# Phase: translate (M2M100)
# ---------------------------------------------------------------------------
LANGUAGES = {
    "French": "fr", "Portuguese": "pt", "German": "de", "Spanish": "es",
    "Hindi": "hi", "Bengali": "bn", "Marathi": "mr", "Tamil": "ta",
    "Telugu": "te", "Simplified Chinese": "zh", "Traditional Chinese": "zh",
    "Cantonese": "yue",
}


def phase_translate():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import torch
    from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
    dev = torch.device("cuda")
    print(f"loading {TRANSLATE_MODEL} on {dev}...", flush=True)
    tok = M2M100Tokenizer.from_pretrained(TRANSLATE_MODEL)
    model = M2M100ForConditionalGeneration.from_pretrained(TRANSLATE_MODEL).to(dev).eval()

    img_names = pq.read_table(str(OUT_ROOT / f"image-{SHARD_ID}.parquet"), columns=["file_name"]).column("file_name").to_pylist()
    meta = json.loads((WORK / "meta.json").read_text())
    out_path = WORK / "translated.json"
    if out_path.exists():
        res = json.loads(out_path.read_text())
        print(f"already translated {len(res)} rows", flush=True)
        return
    lang_names = list(LANGUAGES.keys())
    langs = {fn: random.Random(zlib.crc32(fn.encode())).choice(lang_names) for fn in img_names}

    groups: dict[str, list[int]] = {}
    for i, fn in enumerate(img_names):
        groups.setdefault(langs[fn], []).append(i)

    results: list[str] = [""] * len(img_names)
    t0 = time.time()
    with torch.inference_mode():
        for lang_name, idxs in groups.items():
            code = LANGUAGES[lang_name]
            for s0 in range(0, len(idxs), 512):
                sub_i = idxs[s0:s0 + 512]
                sub_t = [meta[img_names[i]]["summary"] for i in sub_i]
                try:
                    tok.src_lang = "en"
                    enc = tok(sub_t, return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
                    out = model.generate(**enc, forced_bos_token_id=tok.get_lang_id(code), max_length=128)
                    decoded = tok.batch_decode(out, skip_special_tokens=True)
                    for i, d in zip(sub_i, decoded):
                        results[i] = d
                except Exception as e:
                    print(f"  WARN {lang_name}: {e}", flush=True)
            print(f"  {lang_name}: {len(idxs):,} rows (total {time.time()-t0:.0f}s)", flush=True)

    out_path.write_text(json.dumps({"langs": langs, "results": results}))
    print(f"translated {len(img_names):,} rows in {time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------
# Phase: assemble
# ---------------------------------------------------------------------------
def phase_assemble():
    img_names = pq.read_table(str(OUT_ROOT / f"image-{SHARD_ID}.parquet"), columns=["file_name"]).column("file_name").to_pylist()
    meta = json.loads((WORK / "meta.json").read_text())

    def load_task(task):
        res: dict[int, dict] = {}
        for p in sorted(WORK.glob(f"{task}_rank*.jsonl")):
            for l in p.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    res[r["u"]] = r
        return res

    ke_res = load_task("ke")
    cf_res = load_task("cf")
    tr = json.loads((WORK / "translated.json").read_text())
    tr_langs, tr_results = tr["langs"], tr["results"]

    # index results by file_name
    ke_by_fn: dict[str, dict] = {}
    for l in (WORK / "ke_units.jsonl").read_text().splitlines():
        if l.strip():
            u = json.loads(l)
            ke_by_fn[u["file_name"]] = ke_res.get(u["u"], {})
    cf_by_fn: dict[str, dict] = {}
    for l in (WORK / "cf_units.jsonl").read_text().splitlines():
        if l.strip():
            u = json.loads(l)
            cf_by_fn.setdefault(u["file_name"], {})[u["s"]] = cf_res.get(u["u"], {})

    names_col, status_col, error_col, summary_col, dense_col = [], [], [], [], []
    ke_col, cf_col, cfed_col, cfst_col, tr_col, trl_col = [], [], [], [], [], []

    n_cf_ok = n_cf_part = n_cf_fail = 0
    for i, fn in enumerate(img_names):
        m = meta[fn]
        names_col.append(fn)
        status_col.append("ok")
        error_col.append(None)
        summary_col.append(m["summary"])
        dense_col.append(m["dense"])

        if m.get("kind", "cap") == "class" or "key_elements" in m:
            ke_col.append(m["key_elements"])
            cf_col.append(m["cf"])
            cfed_col.append(json.dumps(m["cf_edits"], ensure_ascii=False))
            cfst_col.append(m["cf_status"])
            n_cf_ok += 1
        else:
            ke_col.append(ke_by_fn.get(fn, {}).get("items", []))
            # reassemble cf paragraph: sentence j replaced if edited
            sents = list(m["sentences"])
            seps = m["seps"]
            edits_all: list[dict] = []
            statuses = []
            for j, s in enumerate(m["sentences"]):
                r = cf_by_fn.get(fn, {}).get(j)
                if r is None:
                    continue  # short sentence, left unchanged (generate_cf behavior)
                st = r.get("status", "")
                statuses.append(st)
                if r.get("cf"):
                    sents[j] = r["cf"]
                    edits_all += [dict(e, sentence=j) for e in r.get("edits", [])]
            good = [x for x in statuses if x in ("ok", "fallback_rule")]
            if not statuses:
                cfst = "skipped"
                cf_text = None
            else:
                cfst = "ok" if len(good) == len(statuses) else ("partial" if good else "failed")
                if cfst == "failed":
                    cf_text = None
                else:
                    cf_text = sents[0]
                    for sep, s in zip(seps, sents[1:]):
                        cf_text += sep + s
            if cfst == "ok":
                n_cf_ok += 1
            elif cfst in ("partial", "skipped"):
                n_cf_part += 1
            else:
                n_cf_fail += 1
            cf_col.append(cf_text)
            cfed_col.append(json.dumps(edits_all, ensure_ascii=False) if edits_all else None)
            cfst_col.append(cfst)

        tr_col.append(tr_results[i] if i < len(tr_results) else "")
        trl_col.append(tr_langs.get(fn, ""))

    schema = pa.schema([
        ("file_name", pa.large_string()),
        ("status", pa.large_string()),
        ("error", pa.large_string()),
        ("summary", pa.large_string()),
        ("dense_caption", pa.large_string()),
        ("key_elements", pa.list_(pa.large_string())),
        ("cf_dense_caption", pa.large_string()),
        ("cf_edits", pa.large_string()),
        ("cf_status", pa.large_string()),
        ("translated_col", pa.large_string()),
        ("translated_lang", pa.large_string()),
    ])
    table = pa.table({
        "file_name": names_col, "status": status_col, "error": error_col,
        "summary": summary_col, "dense_caption": dense_col, "key_elements": ke_col,
        "cf_dense_caption": cf_col, "cf_edits": cfed_col, "cf_status": cfst_col,
        "translated_col": tr_col, "translated_lang": trl_col,
    }, schema=schema)
    out_path = OUT_ROOT / f"caption-{SHARD_ID}.parquet"
    pq.write_table(table, out_path, row_group_size=100_000)
    print(f"Wrote {out_path} ({len(names_col):,} rows, {out_path.stat().st_size/1e6:.1f} MB)")
    print(f"cf_status: ok={n_cf_ok:,} partial/skipped={n_cf_part:,} failed={n_cf_fail:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["units", "ke", "cf", "translate", "assemble"])
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--bs", type=int, default=64, help="LLM batch size (lower it if GPUs are shared)")
    args = ap.parse_args()
    if args.phase == "units":
        phase_units()
    elif args.phase in ("ke", "cf"):
        phase_llm(args.phase, args.rank, args.world, batch_size=args.bs)
    elif args.phase == "translate":
        phase_translate()
    elif args.phase == "assemble":
        phase_assemble()
