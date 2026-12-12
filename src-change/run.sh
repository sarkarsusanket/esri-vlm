#!/usr/bin/env bash
# Robust stage-2 launcher (GPUs 2 and 4 only).
#
# * Resumes from the newest epoch checkpoint in the W&B run dir (falls back to
#   last.ckpt), so a crash loses at most one epoch of training.
# * Auto-restarts up to MAX_RESTARTS times if the process dies non-zero.
# * PYTHONFAULTHANDLER=1 -> a C-level segfault prints a Python traceback to the log.
# * TORCH_NCCL_ASYNC_ERROR_HANDLING=1 -> NCCL faults raise instead of hanging.
set -u
cd "$(dirname "$0")"

MAX_RESTARTS=8
attempt=0

latest_ckpt() {
    # newest checkpoint (any W&B run dir) by mtime; epoch ckpts preferred over last.ckpt
    local c
    c=$(ls -1t esri-vlm-change/*/checkpoints/epoch=*-step=*.ckpt 2>/dev/null | head -1)
    [ -n "$c" ] && { echo "$c"; return; }
    ls -1t esri-vlm-change/*/checkpoints/last.ckpt 2>/dev/null | head -1
}

while [ "$attempt" -lt "$MAX_RESTARTS" ]; do
    CKPT=$(latest_ckpt)
    if [ -n "$CKPT" ]; then
        ARGS=(--config config.yaml --ckpt_path "$CKPT")
        echo "[launcher $(date -Is)] attempt $attempt: resuming from $CKPT"
    else
        ARGS=(--config config.yaml)
        echo "[launcher $(date -Is)] attempt $attempt: fresh start (no checkpoint found)"
    fi
    CUDA_VISIBLE_DEVICES=2,4 \
    PYTHONFAULTHANDLER=1 \
    TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    python main.py "${ARGS[@]}" >> train-run.log 2>&1
    rc=$?
    echo "[launcher $(date -Is)] training exited rc=$rc"
    [ "$rc" -eq 0 ] && break
    attempt=$((attempt + 1))
    sleep $((10 * attempt))     # growing backoff: 20s, 30s, 40s, ...
done
echo "[launcher $(date -Is)] launcher done"
