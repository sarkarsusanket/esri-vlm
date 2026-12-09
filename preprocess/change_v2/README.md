# Change-Detection Dataset v2

High-quality multi-temporal satellite **change** dataset built from the `datav2` Wayback
tile corpus. Fixes the three problems of the old RSRCC-derived set (duplicate captions,
low SNR, unreliable location) by grounding every caption in the actual before/after pixels
with a vision-language model.

## Final dataset

- **828,186 rows** — train **664,158** / val **82,014** / test **82,014**
  (6.6× the old 126k RSRCC set, and **100% unique captions**).
- Built from **all 1,540,317 multi-temporal locations** in the corpus (the full pool —
  every `(zoom,x,y)` tile with ≥2 cloud/entropy-filtered years). The pool is now exhausted;
  this is the maximum-volume set this corpus can produce.
- 84.1% of candidate pairs passed the 4B structural-change gate → 1,296,066 captioned →
  exact + MinHash-LSH near-dedupe → **880,679** unique → diversity cap (4000 /
  type×coarse-location×region) → **828,186**.
- 29 geographic regions; 8 change types; 3 directions (added/converted/removed).

### Type / direction distribution (final)
| type | rows | | direction | rows |
|---|---|---|---|---|
| building | 231,698 (28%) | | added | 430,886 (52%) |
| vegetation | 223,551 (27%) | | converted | 223,607 (27%) |
| field | 144,378 (17%) | | removed | 161,710 (20%) |
| road | 140,030 (17%) | | changed (neutral) | 11,983 (1.4%) |
| water | 59,091 (7%) | | | |
| parking | 24,133 (3%) | | | |
| other / mining | 5,305 (0.6%) | | | |

## Why v2 exists

Old set (RSRCC captions):
- Captions were generated **text-only** from VQA records — images were never used → location
  claims were unreliable (only ~30% plausibly matched the pixels).
- Heavy duplicate/near-duplicate captions.
- Low SNR: many "changed" pairs with no visible structural change.

v2 design:
1. **Pair** — same `(zoom, x, y)` tile (same geographic area), min→max **available** year
   (only years whose tile survived the cloud/entropy filter; the corpus stores 6.0M of the
   11M requested tiles). 4–12 year spans. 1.54M multi-temporal locations (the full pool).
2. **Filter** — Qwen3.5-4B (vLLM) looks at the before|after pair and answers
   `CHANGED/NOCHANGE` + closed-set type + location. Strict gate: only structural/permanent
   change (building, road, water body, deforestation, land-use, infrastructure);
   seasonal vegetation, snow, lighting, clouds → NOCHANGE. 84.1% of pairs pass.
3. **Caption** — Qwen3.5-9B writes 1–3 factual sentences: WHAT changed, WHERE in the image,
   DIRECTION (added/removed/replaced). Grounded in the pixels.
4. **Quality + de-dupe** — objective pixel-difference floor (drop imperceptible "changes"),
   exact dedupe, MinHash-LSH near dedupe (trigram Jaccard ≥ 0.5), diversity cap per
   (type, coarse-location, region), stratified train/val/test split.
5. **Clean labels** — `type` + `direction` + `location` are all **derived from the reliable
   9B caption** (verb-first direction parser; first-mentioned location), not from the noisy
   4B label. The raw 4B label is kept only as `ctype_4b` metadata.

## Pipeline (all under `preprocess/change_v2/`)

| stage | script | what | output |
|---|---|---|---|
| 0 | `00_pairs.py` | available-tile set + candidate pairs (one per location, largest span); `--id_offset` + `--exclude_file` for multi-wave | `candidate_pairs.jsonl`, `available_tiles.txt` |
| 1 | `01_extract_tiles.py` | pull before/after tiles from the 115 GB corpus (resumable, selective byte read, raw-JPEG save) | `images/{pair_id}_{before,after}.png` |
| 3 | `03_detect_change.py` | 4B change gate (vLLM, resumable, `--shard/--nshards`) | `detected.jsonl` |
| 4 | `04_caption.py` | 9B change caption (vLLM, resumable, `--shard/--nshards`) | `captioned.jsonl` |
| 5 | `05_finalize.py` | filter + dedupe + clean labels + diversity + split | `final/{train,val,test}.jsonl`, `final/stats.json` |
| merge | `merge.py` | consolidate per-shard JSONL (dedupe by pair_id) after each VLM stage | canonical JSONL |
| QA | `qa_check.py` | AUC of the gate, dup rates, type/direction/location dist, montage | `qa_montage.png` |
| viz | `make_final_montage.py` | diverse before|after + caption montage for review | `viz/v2_final_samples.png` |

Output root: `/data/susanket/vlm/data-change-v2/`

## Row schema (final JSONL)

```json
{"id": "p0603515",
 "before": "/…/images/p0603515_before.png", "after": "/…/images/p0603515_after.png",
 "caption": "A large rectangular field in the upper-right area has been replaced with a lighter-colored, possibly plowed or fallow field. …",
 "type": "field", "direction": "converted", "ctype_4b": "deforestation",
 "location": "upper-right area", "coarse": "top-right",
 "before_year": 2014, "after_year": 2018, "lat": 51.75, "lon": 7.48,
 "pixdiff": 59.06, "region_id": "eu_ruhr_urban", "region": "urban_industrial:Ruhr metropolitan area, Germany"}
```

- `type` + `direction` + `location`/`coarse` are derived from the **reliable 9B caption**.
- `ctype_4b` is the raw (noisier) 4B label, kept only as a weak-prior metadata field.
- `pixdiff` = mean |before−after| over a 64×64 grayscale downscale (objective change magnitude).

## Throughput (3× H100, GPUs 1–3; GPU 0 reserved for LM Studio)

- 4B gate: ~123 pairs/s/GPU. 9B caption: ~53 pairs/s/GPU (~158/s total, 3-way sharded).
- Extraction: ~4 min per 1.4M tiles (single pass, selective parquet byte reads, raw-JPEG save).
- Stage 5 (880k rows): ~25 min (fast numpy-vectorized MinHash-LSH near-dedupe).
- Multi-wave: unique `pair_id`s via `--id_offset`; wave 1 = p0000000–p000799999,
  wave 2 = p000800000–p001540316 (the pool is exhausted after these two waves).

## Notes / gotchas

- vLLM V1 spawns a child process that re-executes the module → **all LLM code must live under
  `if __name__ == "__main__"`** (stage scripts do; a top-level `LLM(...)` crashes engine init).
- Qwen3.5 is a thinking model → always pass `enable_thinking=False` to `apply_chat_template`,
  otherwise reasoning eats the token budget.
- GPU 0 is reserved (LM Studio); the pipeline shards across GPUs 1–3 (`CUDA_VISIBLE_DEVICES`).
- `available_tiles.txt` is cached; re-running stage 0 is cheap.
- Stages 1/3/4 are resumable + shard-aware; after each VLM stage run `python merge.py <name> <nshards>`.
- Stage 5 is idempotent. Diversity cap is the volume lever (`--bucket_cap`); near-dedupe
  guarantees caption diversity, so the cap only balances (type, location, region) buckets.

## Quality evidence (full set)

- 4B gate AUC vs objective pixel-diff: **0.71** (changed median diff 32.5 vs nochange 22.8).
- **100%** of final captions are unique (exact); near-dup (Jaccard ≥ 0.5) removed by LSH.
- **99.3%** of captions contain the change-type keyword; **98.0%** mention a location.
- `location`/`coarse` are consistent with the caption (derived from it), fixing the old
  set's unreliable-location problem.
- pixdiff p50 = 32.5, p90 = 54.0 — genuine structural change, not noise.
- Visual spot-check: `viz/v2_final_samples.png` (24 diverse before|after + caption cells,
  all label-accurate) and `viz/v2_change_samples.png`, `viz/v2_nochange_rejections.png`.
