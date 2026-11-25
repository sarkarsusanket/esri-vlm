# Modality Gap in CLIP-style Models — Experiment Suite

Investigates how the modality gap between image and text embeddings manifests geometrically,
how it emerges during contrastive training, whether removing it helps or hurts downstream
performance, whether it concentrates along a single direction, and whether semantic categories
are affected differently.

## Model & data (shared across all experiments)

| item | value |
|---|---|
| pretrained checkpoint | `/data/susanket/vlm/checkpoints/256dim_3454epoch_15mil.ckpt` |
| architecture | frozen DINOv2-vits14 (384-d CLS) + frozen Qwen3-Embedding-0.6B (1024-d last-EOS), 256-d shared space |
| projection heads | residual-MLP: Linear → LayerNorm → GELU → Dropout(0) → Linear (1 layer, 8 heads, ff 1024) |
| scoring head | SigLIP-style `exp(logit_scale)·⟨img,txt⟩ + logit_bias`, learned: logit_scale=4.081 (×59.2), logit_bias=−35.77 |
| image features | DINOv2-vits14 CLS (384-d), `Resize(224,BICUBIC)+CenterCrop(224)+ImageNet norm` |
| text features | Qwen3-Embedding-0.6B last-EOS hidden state (1024-d), context 256, left padding |
| backbone features | cached in `/data/susanket/vlm/sft_feat` (production precompute cache, float16); heads applied in float32 |
| data | `/data/susanket/vlm/sft/block_07.parquet` — 1,000,000 remote-sensing image-caption pairs |
| splits (all disjoint) | A = 10k (fit E3 transforms, seed 0) · B = 10k (primary eval, seed 0) · C = 4k (E2 eval, seed 0) · D = 500k (E2 training, seed 300) |
| benchmarks | WHU-RS19 (1005 imgs / 19 classes), RSICB128 (36708 imgs / 45 classes), `/data/susanket/vlm/eval/image-class` |
| seeds | 0 (primary, bootstrap, E2 init), 300 (E2 data pool order); 10 random directions (seeds 0–9) in E3 |

## Layout

```
modality-gap/
├── plan.md, README.md, findings.md        # plan, this file, consolidated findings
└── mgap/
    ├── common.py            # shared constants, checkpoint heads, caches, metrics, plotting
    ├── train_run.py         # DDP head training worker (fixed-τ InfoNCE or learnable SigLIP)
    ├── experiment_01.py     # E1: characterizing the gap (geometry)
    ├── experiment_02.py     # E2: launches 7 training runs (torchrun, 4 GPUs) + evaluates all checkpoints
    ├── experiment_03.py     # E3: interventions (centering / gap-dir / random-dir ×10 + bootstrap)
    ├── experiment_04.py     # E4: directionality (one direction vs many, dot-product decomposition)
    └── experiment_05.py     # E5: semantic categories
```

## Reproducing

```bash
cd modality-gap
python mgap/experiment_01.py        # E1 (needs cached embeddings; ~2 min)
python mgap/experiment_02.py        # E2: 7 training runs on 4 GPUs + evaluation of 56 checkpoints
python mgap/experiment_03.py        # E3 (transformed embeddings + bootstrap)
python mgap/experiment_04.py        # E4
python mgap/experiment_05.py        # E5
```

All scripts are idempotent: any cached artifact (embeddings, benchmark features, checkpoints,
per-checkpoint evals) is reused, so partial re-runs are cheap.

## Where outputs live

Heavy artifacts are kept off `/home` under `/data/susanket/vlm/mod-gap/`:
- `checkpoints/` — E2 training checkpoints (7 runs × 8 progress points)
- `results/common/` — shared caches (A/B/C embeddings, subsets, benchmark features)
- `results/experiment_0X/` — per-experiment CSVs, PNG plots, `report.md`, `run_info.json`

The consolidated write-up with all findings and figure references is `findings.md` (this directory).
