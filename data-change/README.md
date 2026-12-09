# data-change — RSRCC VQA → factual captions

Adapted [google/RSRCC](https://huggingface.co/datasets/google/RSRCC) (Remote Sensing
Regional Change Comprehension, Google Research, arXiv:2604.20623) into
single-fact captions: each VQA record is converted into a short caption whose
every sentence is a fact taken **only** from the question+answer. Images are
**not** ingested by the captioning model — the VQA is the sole source of truth.

Example:

    Q: In the western section of the neighborhood, has a tree been planted at the
       front corner of a residential lot near the curved street?   A: Yes
    -> a new tree is planted at the front corner of a residential lot near the
       curved street in the western section

## Layout

```
/home/susanket/esri-vlm/data-change/          <- this folder (scripts)
  build_vqa.py      metadata.csv -> flat structured VQA jsonl (parser for all format quirks)
  pick_sample.py    stratified N-sample selection (needs images on disk)
  caption_vqa.py    VQA -> caption via local qwen3.5 (LM Studio), resumable
  make_viz.py       one PNG per sample: before/after + VQA + caption
  README.md

/data/susanket/vlm/data-change/               <- data
  raw/                        HF snapshot (train|val|test: images/<bucket>/*_before.png, *_after.png, metadata.csv)
  vqa_{train,val,test}.jsonl  parsed VQA records (one line/row)
  captions/captions_{split}.jsonl
  captions/captions_test_sample20.jsonl       <- current dry-run (20 stratified test rows)

/home/susanket/esri-vlm/viz/data-change/      <- assessment PNGs (test_*.png)
```

## VQA record format

```json
{"id": "test-000000", "split": "test",
 "before": "/data/susanket/vlm/data-change/raw/test/images/000/<uuid>_before.png",
 "after":  "/data/susanket/vlm/data-change/raw/test/images/000/<uuid>_after.png",
 "question": "...",
 "options": {"A": "...", "B": "..."} | null,
 "answer_raw": "Yes" | "A",
 "answer_type": "yesno" | "mc",
 "answer_resolved": "yes" | "no" | "<text of the correct option>",
 "text": "<original raw text field>"}
```

Captioned records add `"caption"` and `"model"`.

## Pipeline

```bash
# 0. download (once, resumable)
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='google/RSRCC', repo_type='dataset', local_dir='/data/susanket/vlm/data-change/raw')"

# 1. parse (handles all observed format quirks: literal \n, **Answer: A**, **A) text**, zero-width spaces)
python build_vqa.py --splits train val test

# 2. dry run: 20 stratified samples + assessment PNGs
python pick_sample.py --split test --n 20
python caption_vqa.py --split test --input /data/susanket/vlm/data-change/vqa_test_sample20.jsonl --out /data/susanket/vlm/data-change/captions/captions_test_sample20.jsonl
python make_viz.py --input /data/susanket/vlm/data-change/captions/captions_test_sample20.jsonl

# 3. full run (after approval), resumable, appends, logs failures to *.failed.jsonl
python caption_vqa.py --split train --workers 8
python caption_vqa.py --split val   --workers 8
python caption_vqa.py --split test  --workers 8
```

## Notes

- The VQA→caption conversion is a simple text transform; model size barely matters
  (see A/B below). The VLM image-captioning path (`caption_vlm.py`) is kept only
  for reference/experiments.
- The model is a *thinking* model and reasoning can't be disabled through LM
  Studio; on vLLM it can be switched off via `chat_template_kwargs:
  {"enable_thinking": false}` (env `VQA_NO_THINK=1`), which is ~50x faster and
  produces identical-quality captions for this task.

## A/B test (200 stratified test-split samples, 2026-12-07)

Judged by Qwen3.5-27B (`judge_faithfulness.py`): a caption is unfaithful if it
states any fact not contained in the question + correct answer.

| model | serving | faithful | throughput | ETA full 126k |
|---|---|---|---|---|
| Qwen3.5-27B Q4_K_M | LM Studio :1234 (thinking on) | 200/200 | ~0.3–0.8 rec/s | ~2–5.6 days |
| Qwen3.5-9B BF16 | vLLM :8081 GPU1 (thinking off) | 200/200* | ~47 rec/s | **~45 min** |
| Qwen3.5-4B BF16 | vLLM :8082 GPU2 (thinking off) | 200/200 | ~51 rec/s | **~40 min** |

\* one judge flag was a false positive (caption repeated the question's own
"newly planted" wording) — verified manually.

Serving (already set up):

```bash
# 9B (recommended)
CUDA_VISIBLE_DEVICES=1 vllm serve /data/susanket/models/qwen35/Qwen3.5-9B --port 8081 --max-model-len 16384
# 4B
CUDA_VISIBLE_DEVICES=2 vllm serve /data/susanket/models/qwen35/Qwen3.5-4B --port 8082 --max-model-len 16384
```

Full run with the 9B:

```bash
VQA_API="http://localhost:8081/v1/chat/completions" \
VQA_MODEL="/data/susanket/models/qwen35/Qwen3.5-9B" \
VQA_NO_THINK=1 python caption_vqa.py --split train --workers 16
# same for val / test
```

Judge any caption file against its VQA:

```bash
python judge_faithfulness.py --vqa vqa_<split>.jsonl --caps captions_<x>.jsonl --out judge/<x>.jsonl
```

## Spatio-temporal change encoder (trains on this dataset, 2026-12-07)

Builds a **change** model on top of the frozen 6M DINOv2 + Qwen3-Embedding CLIP
checkpoint (`/home/susanket/esri-vlm/esri-vlm/6M-model-sam+osm/checkpoints/epoch=101-step=179622.ckpt`).
Everything from that checkpoint (DINOv2, the trained 2-layer transformer image head,
the Qwen text head, the SigLIP scale/bias) stays **frozen**; the only new trainable
part is a lightweight spatio-temporal encoder:

- Each frame (before / after) goes through the *same frozen* ViT (DINOv2 vit-s14)
  independently, giving `[CLS + 256 patches]` per frame at 224 px.
- A **4-layer transformer with 3D rotary embeddings** over `(t, h, w)` attends jointly to
  *all* patches of *all* frames, so any location in one frame can interact with any
  location in the other. A learnable query token pools the result into one 256-d pair
  embedding — a fraction of the cost of full space-time attention through the network.
- The pair embedding is trained with **one global SigLIP** contrastive loss against the
  caption (its frozen Qwen EOS projection). No other objectives.

```
before/after png -> DINOv2 (frozen) -> 2-layer head (frozen) -> SpatioTemporalEncoder (NEW, trainable)
                                                          -> pair emb (256-d) --SigLIP--> caption emb (256-d, frozen)
```

New code (in `src/` + `preprocess/`):

```
src/change_model.py        RoPE3D, SpatioTemporalBlock/Encoder, ChangeCLIP wrapper
src/data_change.py         ChangePairDataset (mmap'd .npy) + ChangeDataModule
src/main_change.py         LightningModule (SigLIP + full-set retrieval recall) + CLI
preprocess/precompute_change.py   frozen-tower feature extraction (multi-GPU, crash-safe)
```

### Steps (all reproducible)

```bash
# 1) precompute the frozen features (DINOv2 [CLS+patches] @224 + Qwen EOS) -> /data/susanket/vlm/data-change/emb/
python preprocess/precompute_change.py --data /data/susanket/vlm/data-change \
    --splits train val test --gpus 1,2,3

# 2) train the spatio-temporal encoder (GPU 0 is kept for LM Studio)
cd src
CUDA_VISIBLE_DEVICES=1,2,3 python main_change.py \
    --init_ckpt /home/susanket/esri-vlm/esri-vlm/6M-model-sam+osm/checkpoints/epoch=101-step=179622.ckpt \
    --emb_dir /data/susanket/vlm/data-change/emb \
    --out_dir /home/susanket/esri-vlm/esri-vlm/change-st \
    --max_epochs 60 --batch_size 512
```

Outputs: `esri-vlm/change-st/checkpoints/` (best by `val_loss`), `metrics.csv`, and a
full-test-set retrieval report (image→caption / caption→image recall@1/5/10/50 over the
*entire* held-out split, not just in-batch). The spatio-temporal encoder is ~3.2M params;
the frozen base is ~1.9M.

### First run results (60 epochs, batch 512/GPU, lr 3e-4, 2026-12-07)

Best checkpoint (by `val_loss`): `change-st/checkpoints/epoch=6-step=392.ckpt`.

Full-test-set retrieval (n = 21,999 pairs; random baseline in brackets):

| direction | @1        | @5        | @10       | @50       |
|-----------|-----------|-----------|-----------|-----------|
| image→caption | 0.20% [0.005%] | 0.82% [0.023%] | 1.58% [0.045%] | 5.82% [0.23%] |
| caption→image | 0.16% | 0.81% | 1.51% | 5.69% |

~25–40× random. Full-set val recall is flat across epochs 5–9 (i2t@1 0.15–0.23%),
val and test agree. In-batch val recall@1 reached ~4.6% (20× random within a 512-batch),
so the encoder learns real signal but absolute full-set retrieval is limited.

Diagnostics:
- **Overfitting after ~epoch 6**: train loss 7.49 → 3.78 while val loss 6.26 → 7.09.
- **Not a caption-duplication ceiling**: unique captions are 96–98% per split (perfect-model
  recall@1 ceiling ≈ 0.96–0.98); the gap is real separability, not duplicates.
- **No-change group is degenerate**: ~1.5% of pairs are "no change" with near-identical
  captions and near-identical images → recall@1 ≈ 0 for that group (expected; they are
  indistinguishable to any model).
- **Bottleneck is the frozen text space**: the captions are short and heavily overlapping
  ("a tree was planted at the front corner" vs "a new building was constructed at the
  northeast corner"), and the frozen Qwen EOS projection (1024→256) does not separate
  them strongly; a 3.2M-param encoder trained for 60 epochs cannot move pair embeddings
  far enough in that fixed space.
