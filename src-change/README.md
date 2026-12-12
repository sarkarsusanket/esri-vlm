# src-change — stage-2 spatio-temporal change-CLIP

Trains a spatio-temporal encoder on top of the **frozen stage-1 esri-vlm checkpoint**
(`model-ckpt/omya10lg/checkpoints/last.ckpt`), on the change-detection data
`/data/common/ssarkar/change-detect-captions/data-change-v2`.

## Architecture

```
before.png / after.png
    |  DINOv2 ViT-L/14 (frozen; precomputed [CLS + 256 patches] tokens, 1024-dim)
    v
per-frame tokens (1 + 256) x 1024
    |  stage-1 image head (frozen): in-proj 1024 -> 512 + 2-layer transformer
    v
per-frame tokens in the shared 512-d space
    |  SpatioTemporalEncoder (trainable): 4-layer transformer with 3D rotary
    |  embeddings over (t, h, w); every patch of every frame attends jointly to
    |  every other; a learnable query token pools the pair
    v
pair embedding (512-d)
    ^
    |  one global in-batch SigLIP loss (stage-1 SigLIP scale/bias, frozen)
    v
caption embedding (512-d; Qwen EOS state through the frozen stage-1 text head)
```

Recipe (default, `freeze_base: true`): the 2-layer image transformer, the Qwen text
MLP, both in-projections and the SigLIP scale/bias all stay **frozen**; only the
SpatioTemporalEncoder (12.6M params) trains. `freeze_base: false` instead also
unfreezes the base heads (continues pretraining the VLM on the change data).

## Files

| file                     | purpose                                                              |
|--------------------------|----------------------------------------------------------------------|
| `model.py`               | RoPE3D + SpatioTemporalEncoder + `ChangeCLIP` (wraps the stage-1 CLIP from `src/model.py`) |
| `data.py`                | datamodule for data-change-v2 (ViT-L shards + caption EOS states)    |
| `precompute_dino_l.py`   | one-time DINOv2-ViT-L/14 feature precompute for before/after tiles   |
| `main.py`                | Lightning training loop (SigLIP loss, MRL option, wandb, checkpoints)|
| `config.yaml`            | defaults for the run                                                 |

## Data layout (data-change-v2)

* `captions/captions_{train,val,test}.jsonl` — 664,158 / 82,014 / 82,014 pairs,
  row ``i`` = pair ``i``.
* `images/<id>_{before,after}.png` — 256x256 tiles (paths inside the jsonl point at
  the old machine; the code uses `<data_dir>/images/<id>_{before,after}.png`).
* `emb/{split}_caption.npy` — (N, 1024) fp16 Qwen EOS states, row-aligned with the
  jsonl (verified).
* `image-l/` — **this repo's output**: DINOv2-ViT-L/14 tokens
  `{split}_{before|after}/shard_XXXX.npy` (rows, 257, 1024) fp16 + `meta.json`,
  row-aligned with the jsonl. Same feature recipe as the stage-1 `image-l/` store
  (224x224 bilinear, ImageNet norm, `x_norm_clstoken | x_norm_patchtokens`).

## Run

```bash
cd /home/ssarkar/esri-vlm/src-change

# 1) one-time: precompute ViT-L features (done 2026-12-11; resumable, skips done shards)
python precompute_dino_l.py \
    --data_dir /data/common/ssarkar/change-detect-captions/data-change-v2 \
    --out_dir  /data/common/ssarkar/change-detect-captions/data-change-v2/image-l \
    --gpus 2,4

# 2) train (GPUs 2 and 4 only; DDP, bf16-mixed)
CUDA_VISIBLE_DEVICES=2,4 python main.py --config config.yaml

# resume an interrupted run (weights + optimizer + scheduler + epoch/step)
#   -> set `ckpt_path:` in config.yaml to the run's last.ckpt
```

### Robust launcher (recommended)

`run.sh` wraps the training loop so a crash loses at most one epoch of progress:

```bash
nohup bash run.sh > launcher.log 2>&1 &
```

* always resumes from the **newest epoch checkpoint** (any W&B run dir), so restarts
  continue where the run left off (`--ckpt_path` is passed automatically);
* auto-restarts up to 8 times on a non-zero exit with growing backoff;
* sets `PYTHONFAULTHANDLER=1` (segfaults print a traceback to `train-run.log`) and
  `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` (NCCL faults raise instead of hanging).

W&B continuity across restarts: `wandb_id: tea1krgh` in `config.yaml` re-attaches the
run (Lightning's WandbLogger resumes it), so the dashboard and the `eval/` notebooks
keep reading the same run id. Set `wandb_id: null` to start a fresh run instead.

Checkpoints: `esri-vlm-change/<run-id>/checkpoints/{epXX-stepXXXXXX.ckpt, last.ckpt}`.
W&B: project `esri-vlm-change`, run `change-st-<timestamp>` (rank 0 only).

## Notes / gotchas (this machine)

* Python 3.14 here defaults multiprocessing to **forkserver**: `main.py` must be run
  as a script (`python main.py`, or `python -c "import main; main.cli_main(...)"`),
  never via a heredoc/stdin script — forkserver workers re-import the main module,
  which must be a real file with the `if __name__ == "__main__"` guard.
* The parent must not fork torch-holding processes after creating torch's thread pool
  (deadlock); `precompute_dino_l.py` therefore uses `spawn` for its GPU workers.
* `main.py` puts this directory **before** `src/` on `sys.path`, so `model`/`data`
  resolve to this package while `loss` (and the base `CLIP`, loaded by file path)
  come from `src/`.
* The frozen stage-1 transformer has internal dropout (0.1): `ChangeCLIP.train()`
  forces the base into `eval()` so dropout stays off during training.
