#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="/path/to/parquets"
NUM_SHARDS=4

for i in $(seq 0 $((NUM_SHARDS - 1))); do
  CUDA_VISIBLE_DEVICES=$i python3 preprocess/generate_caption_qwen3vl8b.py \
      --input_dir "$INPUT_DIR" \
      --num_shards "$NUM_SHARDS" \
      --shard "$i" > "shard_${i}.log" 2>&1 &
done

wait
echo "All shards completed."
EOF

chmod +x run_captions.sh
tmux new -s captions
./run_captions.sh