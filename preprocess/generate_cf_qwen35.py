#!/usr/bin/env python3
"""Hard-negative captions (Qwen3.5-9B) + summary translation (NLLB-200/CT2) — one pass, built-in multi-GPU.

This is generate_cf.py converted to Qwen3.5-9B with the translation step of
translate-caption.py folded in, and with built-in multi-GPU parallelism.
ONE command, no manual `for i in 0 1 2` GPU loop: the parent process splits the
pending parquet files across the GPUs you give it (balanced by row count),
spawns one worker process per GPU, streams each worker's log with a [gpuN]
prefix, and reports per-GPU success when all workers finish. Each parquet file
is owned by exactly one worker and written atomically, so there is NO merge
step and every file is independently resumable (per-file progress JSONL).

Usage:
    # 3 GPUs in parallel (recommended for the full run):
    python3 /home/susanket/esri-vlm/preprocess/generate_cf_qwen35.py --input_dir /data/susanket/vlm/datav2/ --gpus 0,1,2,3
    # one GPU (default: first visible GPU / 0):
    python3 generate_cf_qwen35.py --input_dir /data/captions
    # preview edits on the first pending file, write nothing:
    python3 generate_cf_qwen35.py --input_dir /data/captions --dry_run 20
    # hard negatives only (skip translation):
    python3 generate_cf_qwen35.py --input_dir /data/captions --gpus 0,1,2 --no_translate
    # write copies instead of editing in place:
    python3 generate_cf_qwen35.py --input_dir /data/captions --output_dir /data/captions_cf

Per-file pipeline (CF first, then translation, on the same output file):
  1. CF: every eligible sentence (>= --min_words) of `dense_caption` gets one
     fact-flipping edit. ONE request per caption (all sentences in a single
     prompt, prefix-cached few-shot, ~95 output tokens/caption) - this is ~3x
     faster per caption than one request per sentence on vLLM (measured). The
     LLM returns tiny {"find", "replace"} spans; the script applies them
     programmatically, validates (exact substring of the right sentence, no
     synonyms/plural-only swaps, no added sentences, article repair) and
     retries only the failed sentences hotter.
  2. Translate: `summary` is translated with NLLB-200-600M (CTranslate2,
     greedy) into a random target language per row -> `translated_col`,
     `translated_lang` (same behaviour as translate-caption.py; default
     --trans_frac 0.2, i.e. only 20% of rows, null otherwise).
  Output columns: cf_dense_caption, cf_edits, cf_status, translated_col,
  translated_lang. Files already having both cf_dense_caption and
  translated_col are skipped (re-running resumes; --overwrite redoes).

Qwen3.5-9B specifics (bench-verified):
  * thinking mode OFF: enable_thinking=False is passed as a DIRECT kwarg to
    apply_chat_template (the chat_template_kwargs form is ignored by
    transformers 5.x). Without it the model reasons away its token budget
    and emits no JSON.
  * hybrid Mamba/attention model: max_num_seqs must stay within the available
    Mamba state blocks. The 256 default is safe; if you lower --gpu_mem_util a
    lot and see "max_num_seqs ... exceeds available Mamba cache blocks", lower
    --max_num_seqs (e.g. 128/64) rather than raising memory.
  * shared GPUs: gpu_mem_util is auto-lowered to fit the free memory of the
    target GPU (nvidia-smi check at startup), so this also works next to
    other processes (LM Studio etc.).

Troubleshooting (other machines, engine startup):
  "Could not find nvcc ... cuda_home='/usr/local/cuda' doesn't exist"
  or "ld: cannot find -lcuda": a newer vLLM uses FlashInfer's sampler, which
  JIT-compiles a CUDA kernel on first use. Simplest fix:
      export VLLM_USE_FLASHINFER_SAMPLING=0
  or provide the toolkit (export CUDA_HOME=<dir with bin/nvcc>, or
  conda install -c nvidia cuda-toolkit).

Install:
    pip install vllm pyarrow polars numpy ctranslate2 transformers sentencepiece tqdm

One-time NLLB setup (skip if /data/susanket/nllb600m-ct2 already exists):
    ct2-transformers-converter --model facebook/nllb-200-distilled-600M \
        --output_dir /data/susanket/nllb600m-ct2 --quantization float16 --force
"""
from __future__ import annotations

import os

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("HF_HOME", "/data/susanket/hf_cache")

import argparse
import difflib
import json
import logging
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import zlib
from collections import deque
from pathlib import Path
from typing import Any, Optional

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("cf35")

# ----------------------------------------------------------------------------- constants
PH = "@@USER@@"
_SENT_SPLIT = re.compile(r"((?<=[.!?])\s+)")
TYPE_WEIGHTS = {"color": 3.0, "count": 2.0, "direction": 2.0, "material": 1.5, "shape": 1.0,
                "object": 2.0, "presence": 1.5, "state": 1.0, "relation": 1.0}

SYSTEM = """You create HARD NEGATIVES for aerial / satellite image captions (contrastive training of vision-language models).
Given a numbered list of SENTENCES from one caption (each tagged with an EDIT TYPE), flip exactly one concrete, visually checkable fact per sentence so each sentence becomes WRONG for the image, while staying fluent and almost identical to the original.

Reply with ONLY a one-line JSON array with exactly as many objects as SENTENCES, in the same order: [{"find": "...", "replace": "..."}, {"find": "...", "replace": "..."}]
- Object i: "find" must be copied EXACTLY from SENTENCE i (same case/punctuation), 1-8 words; "replace" is what to put instead. Keep the sentence grammatical: include articles, plurals and verb agreement inside find/replace (e.g. "a red roof" -> "an orange roof").
- The EDIT TYPE tag tells which kind of fact to flip in that sentence. If the sentence has no such fact, use the closest other type; every sentence contains something that can be flipped.
  color (red->blue), count (two->five), direction (north->south, left->right, upper->lower), material (brick->wooden, asphalt->gravel),
  shape (rectangular->circular), object (swap for a different object of the same kind that cannot be both: pool->pond, truck->bus, tennis court->basketball court),
  presence (remove/deny an item: "a white building" -> "no building"), state (parked->moving, full->empty, open->closed), relation (adjacent to->far from, inside->outside).
- NEVER use synonyms or broader/narrower words (red->maroon, house->building, car->vehicle, gray->grey are all INVALID). No plural-only changes.
- Do not add sentences, hedging or commentary. Do not touch anything else in the sentence."""

SHOTS = [
    (
        [("color", "Several blue shipping containers are stacked near the eastern fence of an industrial yard."),
         ("count", "Two white cars are parked in a gray driveway beside the house."),
         ("direction", "Wooden docks extend into calm green water from the western shoreline.")],
        '[{"find": "blue shipping containers", "replace": "red shipping containers"}, '
        '{"find": "Two white cars", "replace": "Five white cars"}, '
        '{"find": "from the western shoreline", "replace": "from the eastern shoreline"}]'),
    (
        [("material", "A residential complex with brick buildings surrounds a courtyard."),
         ("state", "The parking lot is full of vehicles."),
         ("presence", "A baseball field has a tan infield, with a white building behind the left field fence.")],
        '[{"find": "brick buildings", "replace": "wooden buildings"}, '
        '{"find": "full of vehicles", "replace": "empty of vehicles"}, '
        '{"find": "with a white building behind the left field fence", "replace": "with no building behind the left field fence"}]'),
]


def user_msg(items: list[tuple[str, str]]) -> str:
    """items = [(edit_type, sentence), ...] for one caption."""
    lines = [f"{i} [{typ}]: {s.replace(PH, '')}" for i, (typ, s) in enumerate(items, 1)]
    return "SENTENCES:\n" + "\n".join(lines)

# NLLB-200 (FLORES-200) target languages for the translation step
LANGUAGES = {
    "French": "fra_Latn",
    "Portuguese": "por_Latn",
    "German": "deu_Latn",
    "Spanish": "spa_Latn",
    "Hindi": "hin_Deva",
    "Simplified Chinese": "zho_Hans",
    "Traditional Chinese": "zho_Hant",
    "Cantonese": "yue_Hant",
}


# ----------------------------------------------------------------------------- edit logic
_WORD = re.compile(r"[a-z0-9']+")
_A_EXC = ("uni", "use", "usu", "uti", "eur", "one", "once", "ubiq", "ura")
_AN_EXC = ("hour", "honest", "heir", "honor", "honour")


def article_for(w: str) -> str:
    w = w.lower()
    if w.startswith(_A_EXC):
        return "a"
    if w.startswith(_AN_EXC):
        return "an"
    return "an" if w[:1] in "aeiou" else "a"


def norm(s: str) -> str:
    return " ".join(_WORD.findall(s.lower().replace("grey", "gray")))


def parse_edits_array(raw: str) -> list[list[tuple[str, str]]]:
    """Parse the reply into a per-sentence list of (find, replace) edit lists.
    Accepts the expected form [{...}, {...}, ...] (one edit object per
    sentence, in order) and the nested form [[{...}], [{...}, {...}], ...]."""
    raw = raw.strip()
    m = re.search(r"\[.*\]", raw, re.S) or re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("no_json")
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        raise ValueError("bad_json")
    if isinstance(arr, dict):
        arr = [arr]
    if not isinstance(arr, list) or not arr:
        raise ValueError("bad_schema")
    if all(isinstance(x, dict) for x in arr):      # flat: one edit object per sentence
        arr = [[x] for x in arr]
    out = []
    for grp in arr:
        if isinstance(grp, dict):
            grp = [grp]
        if not isinstance(grp, list):
            raise ValueError("bad_schema")
        edits = []
        for e in grp:
            if not isinstance(e, dict) or "find" not in e or "replace" not in e:
                raise ValueError("bad_schema")
            edits.append((str(e["find"]).strip(), str(e["replace"]).strip()))
        out.append(edits)
    return out


def locate(text: str, find: str) -> Optional[tuple[int, int]]:
    i = text.find(find)
    if i >= 0:
        return i, i + len(find)
    m = re.search(re.escape(find), text, re.I)
    return (m.start(), m.end()) if m else None


def trivial(find: str, rep: str) -> bool:
    """True if the change is a synonym / spelling / plural-only swap."""
    a, b = find.lower().split(), rep.lower().split()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "replace" and i2 - i1 == 1 and j2 - j1 == 1:
            x = re.sub(r"[^a-z0-9]", "", a[i1]).replace("grey", "gray")
            y = re.sub(r"[^a-z0-9]", "", b[j1]).replace("grey", "gray")
            if x == y or x.rstrip("s") == y.rstrip("s"):
                return True
            # inflection of the same stem (red/reddish, large/larger) - NOT east/west, grass/glass, house/pond
            short, long_ = sorted((x, y), key=len)
            if len(short) >= 3 and long_.startswith(short) and len(long_) - len(short) <= 4:
                return True
    return False


def apply_spans(text: str, spans: list[tuple[int, int, str]]) -> str:
    res, pos = "", 0
    for s, e, r in sorted(spans):
        res += text[pos:s]
        m = re.match(r"(a|an)\s+([A-Za-z]+)", r, re.I)       # repair article inside replacement
        if m:
            r = r[:m.start(1)] + (article_for(m.group(2)) if m.group(1).islower() else article_for(m.group(2)).capitalize()) + r[m.end(1):]
        else:
            pm = re.search(r"\b(a|an)(\s+)$", res, re.I)      # repair article just before replacement
            w = re.match(r"[A-Za-z]+", r)
            if pm and w:
                want = article_for(w.group(0))
                if pm.group(1).lower() != want:
                    res = res[:pm.start(1)] + (want.capitalize() if pm.group(1)[0].isupper() else want) + pm.group(2)
        res += r
        pos = e
    return res + text[pos:]


def build_cf(caption: str, edits: list[tuple[str, str]], k: int) -> tuple[Optional[str], str]:
    if not 1 <= len(edits) <= k:
        return None, "n_edits"
    spans = []
    for f, r in edits:
        if not f or not r:
            return None, "empty"
        if len(f.split()) > 10 or len(r.split()) > 14:
            return None, "too_long"
        loc = locate(caption, f)
        if loc is None:
            return None, "not_found"
        if norm(f) == norm(r) or trivial(f, r):
            return None, "trivial"
        if len(re.findall(r"[.!?]", r)) > len(re.findall(r"[.!?]", f)):
            return None, "added_sentence"
        spans.append((loc[0], loc[1], r))
    spans.sort()
    if any(spans[i][1] > spans[i + 1][0] for i in range(len(spans) - 1)):
        return None, "overlap"
    cf = apply_spans(caption, spans)
    if cf == caption or norm(cf) == norm(caption):
        return None, "unchanged"
    return cf, ""


def fit_gpu_mem_util(requested: float) -> float:
    """Auto-lower gpu_mem_util when other processes occupy the target GPU.

    On shared machines (LM Studio servers, other training jobs) less memory
    is free than on a fresh GPU, and vLLM hard-fails at startup when
    gpu_mem_util x total > free. Check with nvidia-smi and fit.
    """
    import subprocess as _sp
    try:
        cudas = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        idxs = None
        if cudas.strip():
            idxs = [int(x) for x in cudas.split(",") if x.strip()]
        out = _sp.check_output(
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
            log.info("GPU has only %.1f GiB free (other processes hold %.1f GiB); "
                     "lowering gpu_mem_util %.2f -> %.2f",
                     free_gib, used / 1024.0, requested, fitted)
            return fitted
    except Exception as e:  # noqa: BLE001
        log.warning("GPU free-memory pre-check failed (%s); using requested gpu_mem_util", e)
    return requested


# ----------------------------------------------------------------------------- engine wrapper
class CFEditor:
    def __init__(self, llm: Any = None, tokenizer: Any = None, model: str = "Qwen/Qwen3.5-9B",
                 types: Optional[dict] = None, temperature: float = 0.5, retries: int = 2,
                 seed: int = 0, fallback: bool = False, quantization: Optional[str] = None,
                 max_model_len: int = 4096, max_num_seqs: int = 256, max_num_batched_tokens: int = 32768,
                 gpu_mem_util: float = 0.90):
        if llm is None:
            from vllm import LLM
            kw = dict(model=model, dtype="bfloat16", max_model_len=max_model_len,
                      gpu_memory_utilization=fit_gpu_mem_util(gpu_mem_util),
                      max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens,
                      enable_prefix_caching=True, trust_remote_code=True, seed=seed)
            if quantization:
                kw["quantization"] = quantization
            llm = LLM(**kw)
        self.llm, self.tok = llm, tokenizer or llm.get_tokenizer()
        try:
            from vllm import SamplingParams as SP
        except ImportError:  # mock-friendly
            class SP:  # type: ignore
                def __init__(self, **kw):
                    self.__dict__.update(kw)
        self.SP = SP
        self.types, self.temperature, self.retries, self.seed = types or TYPE_WEIGHTS, temperature, retries, seed
        self.rule = None
        if fallback:
            try:
                sys.path.insert(0, str(Path(__file__).parent))
                from negative_captions import NegativeCaptionGenerator  # type: ignore
                self.rule = NegativeCaptionGenerator(seed=seed)
            except Exception as e:  # noqa: BLE001
                log.warning("rule-based fallback unavailable: %s", e)
        self._build_prefix()

    def _build_prefix(self):
        msgs = [{"role": "system", "content": SYSTEM}]
        for items, ans in SHOTS:
            msgs += [{"role": "user", "content": user_msg(items)}, {"role": "assistant", "content": ans}]
        msgs.append({"role": "user", "content": PH})
        try:
            # enable_thinking=False is MANDATORY for Qwen3.5 and must be a direct
            # kwarg (transformers 5.x ignores chat_template_kwargs for this);
            # without it the model thinks instead of answering JSON.
            t = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            t = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pre, self.post = t.split(PH)
        self.prefix_ids = self.tok(pre, add_special_tokens=False)["input_ids"]   # tokenized once

    def _type(self, uid: int) -> str:
        r = random.Random(self.seed * 1_000_003 + uid)
        return r.choices(list(self.types), list(self.types.values()))[0]

    def _prompt(self, sents: list[tuple[str, str]]) -> dict:
        ids = self.tok(user_msg(sents) + self.post, add_special_tokens=False)["input_ids"]
        return {"prompt_token_ids": self.prefix_ids + ids}

    def edit(self, items: list[list[tuple[str, str]]]) -> list[list[dict]]:
        """items[i] = [(edit_type, sentence), ...] for caption i (one unit per CAPTION).

        Returns, per caption, one result dict per sentence:
            {"cf": str|None, "edits": [{"find","replace"}], "type": str, "status": str}

        One vLLM request per caption (all sentences in one prompt); failures are
        retried hotter, re-submitting ONLY the failed sentences.
        """
        n = len(items)
        out: list[Optional[list[Optional[dict]]]] = [None] * n
        why: list[list[str]] = [[""] * len(items[i]) for i in range(n)]
        pending = [(i, j) for i in range(n) for j in range(len(items[i]))]
        for attempt, temp in enumerate([self.temperature, 0.85, 1.0, 1.0][: self.retries + 1]):
            if not pending:
                break
            by_cap: dict[int, list[int]] = {}
            for i, j in pending:
                by_cap.setdefault(i, []).append(j)
            prompts, caps = [], []
            for i, js in by_cap.items():
                sents = []
                for j in js:
                    s = items[i][j][1].replace(PH, "")
                    if attempt:   # tell the model what went wrong (few prompts -> cheap to re-tokenize)
                        s += f"  NOTE: previous answer was invalid ({why[i][j]}). Copy FIND exactly from the sentence."
                    sents.append((items[i][j][0], s))
                prompts.append(self._prompt(sents))
                caps.append(i)
            sp = self.SP(temperature=temp, top_p=0.9 if temp > 0 else 1.0,
                         max_tokens=100 * max(len(v) for v in by_cap.values()) + 50)
            outs = self.llm.generate(prompts, sp, use_tqdm=False)
            for i, o in zip(caps, outs):
                try:
                    per_sent = parse_edits_array(o.outputs[0].text)
                except ValueError as e:
                    for j in by_cap[i]:
                        why[i][j] = str(e)
                    continue
                for pos, j in enumerate(by_cap[i]):
                    edits = per_sent[pos] if pos < len(per_sent) and per_sent[pos] else []
                    cf, reason = build_cf(items[i][j][1], edits, 1) if edits else (None, "no_edit")
                    if cf is not None:
                        if out[i] is None:
                            out[i] = [None] * len(items[i])
                        out[i][j] = {"cf": cf, "edits": [{"find": f, "replace": r} for f, r in edits],
                                    "type": items[i][j][0], "status": "ok"}
                    else:
                        why[i][j] = reason
            pending = [(i, j) for i, j in pending if not (out[i] is not None and out[i][j] is not None)]

        res: list[list[dict]] = []
        for i in range(n):
            cap_res = []
            for j in range(len(items[i])):
                r = out[i][j] if (out[i] is not None and out[i][j] is not None) else None
                if r is not None:
                    cap_res.append(r)
                    continue
                if self.rule is not None:
                    rr = self.rule.generate(items[i][j][1], mut_count=1, num_sentences=1)
                    if rr["n_mutations"]:
                        cap_res.append({"cf": rr["negative"], "edits": [], "type": "rule", "status": "fallback_rule"})
                        continue
                cap_res.append({"cf": None, "edits": [], "type": items[i][j][0], "status": "failed:" + why[i][j]})
            res.append(cap_res)
        return res


# ----------------------------------------------------------------------------- translator (NLLB/CT2)
class CT2Translator:
    def __init__(self, model_dir: str, tok_name: str, device: str, compute_type: str,
                 max_batch_tokens: int, max_len: int):
        import ctranslate2
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(tok_name, src_lang="eng_Latn", use_fast=True)
        self.tr = ctranslate2.Translator(model_dir, device=device, compute_type=compute_type,
                                         inter_threads=1, intra_threads=os.cpu_count() // 2 or 1)
        self.max_batch_tokens, self.max_len = max_batch_tokens, max_len

    def __call__(self, texts: list[str], tgt_codes: list[str]) -> list[str]:
        # fast (rust, batched) tokenisation -> token strings for CT2
        ids = self.tok(texts, truncation=True, max_length=self.max_len)["input_ids"]
        src = [self.tok.convert_ids_to_tokens(i) for i in ids]
        out = self.tr.translate_batch(
            src,
            target_prefix=[[c] for c in tgt_codes],   # per-row target language
            beam_size=1,                              # greedy: fastest
            max_batch_size=self.max_batch_tokens,
            batch_type="tokens",                      # CT2 length-sorts internally
            max_decoding_length=self.max_len,
            repetition_penalty=1.1,                   # greedy NLLB can loop on long inputs
            return_scores=False,
        )
        hyp_ids = [self.tok.convert_tokens_to_ids(r.hypotheses[0][1:]) for r in out]  # drop lang tag
        return self.tok.batch_decode(hyp_ids, skip_special_tokens=True)


# ----------------------------------------------------------------------------- per-file pipeline
def process_cf(src: Path, dst: Path, ed: CFEditor, a) -> None:
    """Hard-negative step: add cf_dense_caption (+cf_edits/cf_status) to dst."""
    table = pq.read_table(src)
    for c in (a.out_col, "cf_edits", "cf_status"):
        if c in table.column_names:
            table = table.drop_columns([c])
    caps = table.column(a.in_col).to_pylist()
    n = len(caps)
    salt = zlib.crc32(src.stem.encode())              # per-file salt for the edit-type draw

    # one unit per eligible ROW (deterministic order -> resumable); each unit
    # carries its eligible sentences with an assigned edit type
    rows = [i for i in range(n) if isinstance(caps[i], str) and caps[i].strip()]
    if a.dry_run:
        rows = rows[: a.dry_run]
    layout: dict[int, tuple[list[str], list[str], list[tuple[int, str, str]]]] = {}
    units: list[list[tuple[str, str]]] = []
    row2unit: dict[int, int] = {}
    for i in rows:
        parts = _SENT_SPLIT.split(caps[i])
        sents, seps = parts[0::2], parts[1::2]
        items = []
        for j, st in enumerate(sents):
            if len(st.split()) >= a.min_words:
                items.append((j, ed._type(salt + i * 100 + j), st))
        if items:
            layout[i] = (sents, seps, items)
            row2unit[i] = len(units)
            units.append([(typ, st) for _, typ, st in items])

    dst.parent.mkdir(parents=True, exist_ok=True)   # --output_dir may not exist yet
    progress = dst.with_name(dst.name + ".cf_progress.jsonl")
    done: dict[int, dict] = {}
    if progress.exists() and not a.dry_run:
        for line in progress.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "sents" not in r:
                    done = {}
                    progress.unlink(missing_ok=True)
                    log.warning("%s: progress file is from an older version; redoing this file", src.name)
                    break
                done[r["u"]] = r
        else:
            log.info("%s: resuming, %d/%d rows already done", src.name, len(done), len(units))

    todo = [u for u in range(len(units)) if u not in done]
    pbar = tqdm(total=len(units), initial=len(done), desc=src.name)
    pf = None if a.dry_run else open(progress, "a")
    for s0 in range(0, len(todo), a.chunk_size):
        ids = todo[s0:s0 + a.chunk_size]
        rs = ed.edit([units[u] for u in ids])
        for u, sents_res in zip(ids, rs):
            rec = {"u": u, "sents": sents_res}
            done[u] = rec
            if pf:
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if pf:
            pf.flush()
        pbar.update(len(ids))
    pbar.close()
    if pf:
        pf.close()

    # reassemble paragraphs: every eligible sentence replaced by its edited version
    cf: list[Optional[str]] = [None] * n
    edits_col: list[Optional[str]] = [None] * n
    status: list[str] = ["skipped"] * n
    n_sent = n_ok = 0
    for i, (sents, seps, items) in layout.items():
        u = row2unit[i]
        if u not in done:
            continue
        sents_res = done[u]["sents"]
        out_s, all_edits, stats = list(sents), [], []
        for pos, (j, typ, st0) in enumerate(items):
            sr = sents_res[pos]
            stats.append(sr["status"])
            if sr["cf"]:
                out_s[j] = sr["cf"]
                all_edits += [dict(e, sentence=j) for e in sr["edits"]]
        good = [x for x in stats if x in ("ok", "fallback_rule")]
        n_sent += len(stats)
        n_ok += len(good)
        st = "ok" if len(good) == len(stats) else ("partial" if good else "failed:" + stats[0].split(":")[-1])
        if a.require_all and st != "ok":
            text = None
        else:
            text = out_s[0]
            for sep, sent in zip(seps, out_s[1:]):
                text += sep + sent
        cf[i] = None if st.startswith("failed") else text      # nothing edited -> no negative
        edits_col[i], status[i] = json.dumps(all_edits, ensure_ascii=False), st
        if a.dry_run:
            print(f"\n[{st}] ORIG: {caps[i]}\n      CF  : {cf[i]}")
            for pos, (j, typ, st0) in enumerate(items):
                sr = sents_res[pos]
                print(f"      s{j} {sr['type']:<9} {sr['status']:<14} {sr['edits']}")
    if a.dry_run:
        log.info("%s: dry run, %d/%d sentences edited", src.name, n_ok, n_sent)
        return
    log.info("%s: %d/%d sentences edited successfully (%.1f%%)", src.name, n_ok, n_sent, 100 * n_ok / max(1, n_sent))

    table = table.append_column(a.out_col, pa.array(cf, pa.string()))
    if not a.no_extra:
        table = table.append_column("cf_edits", pa.array(edits_col, pa.string()))
        table = table.append_column("cf_status", pa.array(status, pa.string()))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("." + dst.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, dst)                      # atomic
    if progress.exists():
        progress.unlink()
    log.info("%s -> %s | %d rows (cf)", src.name, dst, n)


def process_translate(file: Path, a, tr: CT2Translator) -> None:
    """Translate step: add translated_col/translated_lang to `file` (in place)."""
    import numpy as np
    import polars as pl

    schema = pl.read_parquet_schema(file)             # footer only, no data read
    if a.trans_col not in schema:
        log.warning("%s: no '%s' column; skipping translation", file.name, a.trans_col)
        return
    if "translated_col" in schema and not a.overwrite:
        log.info("%s: already translated; skipping", file.name)
        return

    df = pl.read_parquet(file)                        # fully in memory -> safe to replace the file
    texts = df[a.trans_col].to_list()
    valid = np.array([isinstance(t, str) and t.strip() != "" for t in texts], dtype=bool)
    cand = np.flatnonzero(valid)
    rng = np.random.default_rng(a.seed * 100003 + zlib.crc32(file.stem.encode()))
    n_sel = int(round(len(df) * a.trans_frac))
    sel = np.sort(rng.choice(cand, size=min(n_sel, len(cand)), replace=False)) if len(cand) else cand

    names = list(LANGUAGES)
    lang_names = [names[i] for i in rng.integers(0, len(names), size=len(sel))]
    codes = [LANGUAGES[n] for n in lang_names]

    translated = tr([texts[i] for i in sel], codes) if len(sel) else []
    assert len(translated) == len(sel), f"translator returned {len(translated)} for {len(sel)} inputs"

    res = [None] * len(df)
    lng = [None] * len(df)
    for i, t, nm in zip(sel, translated, lang_names):
        res[i], lng[i] = t, nm

    out = df.drop([c for c in ("translated_col", "translated_lang") if c in df.columns]).with_columns(
        pl.Series("translated_col", res, dtype=pl.Utf8),
        pl.Series("translated_lang", lng, dtype=pl.Utf8),
    )

    # write -> verify -> atomic swap onto the target path
    tmp = file.with_name(file.name + ".tmp")          # never matches the caption-*.parquet glob
    out.write_parquet(tmp)
    chk = pl.read_parquet_schema(tmp)
    n_back = pl.scan_parquet(tmp).select(pl.len()).collect().item()
    if n_back != len(df) or any(c not in chk for c in (*df.columns, "translated_col", "translated_lang")):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"verification failed for {file.name}; original left untouched")
    os.replace(tmp, file)
    log.info("%s | %d rows (translated %d rows)", file.name, len(df), len(sel))


# ----------------------------------------------------------------------------- orchestration
def parse_types(s: Optional[str]) -> dict:
    if not s:
        return dict(TYPE_WEIGHTS)
    bad = [t for t in s.split(",") if t not in TYPE_WEIGHTS]
    if bad:
        raise SystemExit(f"unknown types {bad}; choose from {list(TYPE_WEIGHTS)}")
    return {t: TYPE_WEIGHTS[t] for t in s.split(",")}


def parse_gpus(s: str) -> list[int]:
    out = [int(x) for x in str(s).split(",") if x.strip()]
    if not out:
        raise SystemExit("--gpus needs at least one GPU index, e.g. --gpus 0,1,2")
    if len(set(out)) != len(out):
        raise SystemExit("duplicate GPU indices in --gpus")
    return out


def resolve_gpus(a) -> list[int]:
    if a.gpus:
        return parse_gpus(a.gpus)
    env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if env.strip() and env.split(",")[0].strip().isdigit():
        return [int(env.split(",")[0].strip())]
    return [0]


def file_schema_names(path: Path) -> list[str]:
    try:
        return pq.ParquetFile(path).schema_arrow.names
    except Exception:  # noqa: BLE001
        return []


def file_rows(path: Path) -> int:
    try:
        return pq.ParquetFile(path).metadata.num_rows
    except Exception:  # noqa: BLE001
        return 0


def discover(a) -> list[tuple[Path, Path, bool, bool]]:
    """Return (src, dst, need_cf, need_tr) for every file with pending work."""
    root = Path(a.input_dir)
    out_root = Path(a.output_dir).resolve() if a.output_dir else None
    files = []
    for p in sorted(root.glob("**/" + a.pattern)):
        if p.name.startswith("."):
            continue
        if out_root is not None:
            try:
                p.resolve().relative_to(out_root)   # an OUTPUT file, never an input
                continue
            except ValueError:
                pass
        files.append(p)
    pending: list[tuple[Path, Path, bool, bool]] = []
    for p in files:
        dst = (Path(a.output_dir) / p.relative_to(root)) if a.output_dir else p
        src_names = file_schema_names(p)
        dst_names = file_schema_names(dst) if dst.exists() else []
        need_cf = (a.in_col in src_names) and (a.overwrite or a.out_col not in dst_names)
        if a.in_col not in src_names:
            log.warning("%s has no '%s' column", p.name, a.in_col)
        translatable = (a.trans_col in src_names) or (a.trans_col in dst_names)
        need_tr = (not a.no_translate) and translatable and (a.overwrite or "translated_col" not in dst_names)
        if need_cf or need_tr:
            pending.append((p, dst, need_cf, need_tr))
        else:
            log.info("Skipping finished file: %s", dst.name)
    return pending


def balance(pending, n: int) -> list[list]:
    """Greatest-processed-time-first bin packing, weighted by row count
    (CF work ~8x translation work per row)."""
    groups: list[list] = [[] for _ in range(n)]
    loads = [0.0] * n
    items = sorted(pending, key=lambda it: -(file_rows(it[0]) * (8 if it[2] else 1)))
    for it in items:
        i = min(range(n), key=lambda j: loads[j])
        groups[i].append(it)
        loads[i] += file_rows(it[0]) * (8 if it[2] else 1)
    return groups


def _pump(gpu: int, proc: subprocess.Popen, tail: deque, lock: threading.Lock) -> None:
    for raw in iter(proc.stdout.readline, b""):
        line = raw.decode(errors="replace").rstrip("\n")
        if line:
            tail.append(line)
            with lock:
                print(f"[gpu{gpu}] {line}", flush=True)


def spawn_workers(a, gpus: list[int], pending) -> int:
    """Launch one worker per GPU, stream their logs, wait, report."""
    groups = balance(pending, len(gpus))
    tmpd = Path(tempfile.mkdtemp(prefix="cfq35_"))
    lock = threading.Lock()
    procs: list[tuple[int, subprocess.Popen, deque]] = []
    for g, grp in zip(gpus, groups):
        if not grp:
            log.info("gpu %d: no files assigned, idle", g)
            continue
        man = tmpd / f"shard-gpu{g}.json"
        man.write_text(json.dumps({"files": [[str(s), str(d)] for s, d, _, _ in grp]}))
        log.info("gpu %d: %d file(s): %s", g, len(grp), ", ".join(d.name for _, d, _, _ in grp))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:],
               "--worker", "--manifest", str(man), "--gpu", str(g)]
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        tail = deque(maxlen=60)
        procs.append((g, p, tail))
        threading.Thread(target=_pump, args=(g, p, tail, lock), daemon=True).start()

    rc = {g: p.wait() for g, p, _ in procs}
    for g, c in sorted(rc.items()):
        log.info("gpu %d: %s (exit %d)", g, "FAILED" if c else "OK", c)
    failed = [g for g, c in rc.items() if c != 0]
    for g, _, tail in procs:
        if g in failed:
            log.error("---- last lines from gpu %d worker ----", g)
            for line in tail:
                print(line)
    if failed:
        log.error("worker manifests kept in %s", tmpd)
        return 1
    shutil.rmtree(tmpd, ignore_errors=True)
    log.info("all %d worker(s) finished OK (%d file(s))", len(rc), len(pending))
    return 0


def make_editor(a) -> CFEditor:
    return CFEditor(model=a.model_name, types=parse_types(a.types),
                    temperature=a.temperature, retries=a.retries, seed=a.seed,
                    fallback=a.fallback, quantization=a.quantization,
                    max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
                    gpu_mem_util=a.gpu_mem_util)


def process_one(src: Path, dst: Path, a, holders: dict) -> None:
    """CF (if needed) then translation (if needed) for one file. Resumable.
    Models are created lazily in `holders` (only the engines actually needed)."""
    src_names = file_schema_names(src)
    dst_names = file_schema_names(dst) if dst.exists() else []
    need_cf = (a.in_col in src_names) and (a.overwrite or a.out_col not in dst_names)
    translatable = (a.trans_col in src_names) or (a.trans_col in dst_names)
    need_tr = (not a.no_translate) and translatable and (a.overwrite or "translated_col" not in dst_names)
    if not dst.exists() and not need_cf:
        if need_tr:
            log.warning("%s: no CF possible and output file missing; skipping translation", dst.name)
        return
    if need_cf:
        if "ed" not in holders:
            holders["ed"] = make_editor(a)
        process_cf(src, dst, holders["ed"], a)
        dst_names = file_schema_names(dst) if dst.exists() else []
    if need_tr and not a.dry_run:
        if "tr" not in holders:
            holders["tr"] = CT2Translator(a.nllb_dir, a.nllb_tok, a.trans_device,
                                          a.trans_compute_type, a.max_batch_tokens, a.max_len)
        process_translate(dst, a, holders["tr"])
    elif not need_cf and not need_tr:
        log.info("%s: nothing to do", dst.name)


def run_inline(a, pending) -> None:
    """Single-GPU path (also used for --dry_run): run in this process."""
    gpus = resolve_gpus(a)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
    log.info("processing %d file(s) in-process on gpu %d", len(pending), gpus[0])
    holders: dict = {}
    for src, dst, _, _ in pending:
        process_one(src, dst, a, holders)


def run_worker(a) -> None:
    """Worker path: process exactly the files listed in the manifest."""
    man = json.loads(Path(a.manifest).read_text())
    items = [(Path(s), Path(d)) for s, d in man["files"]]
    log.info("worker on gpu %s: %d file(s)", a.gpu, len(items))
    holders: dict = {}
    for src, dst in items:
        process_one(src, dst, a, holders)
    log.info("worker on gpu %s: all done", a.gpu)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Qwen3.5-9B hard-negative captions + NLLB summary translation, built-in multi-GPU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # work selection
    ap.add_argument("--input_dir", required=True, help="Directory with caption-XX.parquet files.")
    ap.add_argument("--output_dir", default=None, help="Write copies here instead of rewriting files in place.")
    ap.add_argument("--pattern", default="caption*.parquet")
    ap.add_argument("--gpus", default=None,
                    help="Comma-separated GPU indices; one worker per GPU (e.g. 0,1,2). "
                         "Default: first visible GPU (or 0).")
    # CF (Qwen3.5-9B)
    ap.add_argument("--in_col", default="dense_caption")
    ap.add_argument("--out_col", default="cf_dense_caption")
    ap.add_argument("--model_name", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--quantization", default=None, help="e.g. fp8 (faster on H100)")
    ap.add_argument("--min_words", type=int, default=4, help="Sentences shorter than this are left unchanged.")
    ap.add_argument("--require_all", action="store_true", help="Set cf_dense_caption to null unless EVERY sentence was edited.")
    ap.add_argument("--types", default=None, help=f"Comma list from {list(TYPE_WEIGHTS)} (default: weighted mix).")
    ap.add_argument("--chunk_size", type=int, default=2048, help="Sentences per vLLM batch.")
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--fallback", action="store_true", help="Use negative_captions.py rule-based generator if LLM fails.")
    ap.add_argument("--max_num_seqs", type=int, default=256,
                    help="Qwen3.5 is Mamba-hybrid: keep within available Mamba blocks.")
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_mem_util", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_extra", action="store_true", help="Only add the cf_dense_caption column.")
    ap.add_argument("--overwrite", action="store_true", help="Redo files that already have the columns.")
    ap.add_argument("--dry_run", type=int, default=0, help="Show N paragraphs from the first pending file; write nothing.")
    # translation (NLLB-200 / CTranslate2)
    ap.add_argument("--no_translate", action="store_true", help="Skip the summary-translation step.")
    ap.add_argument("--trans_col", default="summary", help="Column to translate.")
    ap.add_argument("--trans_frac", type=float, default=0.2, help="Fraction of rows to translate (per file).")
    ap.add_argument("--nllb_dir", default="/data/susanket/nllb600m-ct2", help="CTranslate2-converted NLLB dir")
    ap.add_argument("--nllb_tok", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--trans_device", default="cuda")
    ap.add_argument("--trans_compute_type", default="int8_float16", help="float16 for slightly better quality")
    ap.add_argument("--max_batch_tokens", type=int, default=16384)
    ap.add_argument("--max_len", type=int, default=256)
    # internal (parent<->worker plumbing, not for humans)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--manifest", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--gpu", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.worker:
        if not a.manifest:
            raise SystemExit("--worker requires --manifest (internal mode)")
        run_worker(a)
        return

    pending = discover(a)
    if not pending:
        log.info("Nothing to do.")
        return
    log.info("%d file(s) to process", len(pending))
    if a.dry_run:
        pending = pending[:1]

    if len(resolve_gpus(a)) == 1 or a.dry_run:
        run_inline(a, pending)
    else:
        sys.exit(spawn_workers(a, resolve_gpus(a), pending))


if __name__ == "__main__":
    main()
