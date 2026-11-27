#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="/data/susanket/vlm/datav2/"
NUM_SHARDS=4

for i in 0,1,2,3; do
  CUDA_VISIBLE_DEVICES=$i python3 /home/susanket/esri-vlm/preprocess/generate_caption_qwen35_9b.py \
      --input_dir "$INPUT_DIR" \
      --num_shards "$NUM_SHARDS" \
      --shard "$i" > "shard_${i}.log" 2>&1 &
done

wait
echo "All shards completed."
