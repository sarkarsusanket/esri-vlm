#!/bin/bash
# Orchestrate the rest of the v2 pipeline (wave 2 finish + combine + final finalize).
# Runs unattended; each step is logged to $L.
set -o pipefail
D=/home/susanket/esri-vlm/preprocess/change_v2
O=/data/susanket/vlm/data-change-v2
L=$O/logs
mkdir -p "$L"
LOG=$L/orch_wave2.log
exec > >(tee -a "$LOG") 2>&1
echo "=== orch start $(date) ==="
cd "$D"

# 1) wait for wave 2 detection shards to finish
echo "[1] waiting for detection shards..."
while ps aux | grep -E "03_detect" | grep -v grep > /dev/null; do sleep 20; done
echo "[1] detection done $(date)"

# 2) merge detection
python merge.py detected 3 || { echo "FAIL merge detected"; exit 1; }

# 3) caption 3 shards on GPUs 1/2/3
echo "[3] launching caption shards $(date)"
for g in 1 2 3; do
  s=$((g-1))
  ( cd "$D" && CUDA_VISIBLE_DEVICES=$g python 04_caption.py --shard $s --nshards 3 ) > $L/caption_w2_s$s.log 2>&1 &
done
while ps aux | grep -E "04_caption" | grep -v grep > /dev/null; do sleep 20; done
echo "[3] caption done $(date)"

# 4) merge captions
python merge.py captioned 3 || { echo "FAIL merge captioned"; exit 1; }

# 5) archive wave 2 + save group ids
cd "$O"
cp -n detected.jsonl detected.wave2.jsonl
cp -n captioned.jsonl captioned.wave2.jsonl
cp -n candidate_pairs.jsonl candidate_pairs.wave2.jsonl
python -c "
import json
gids=set()
for l in open('candidate_pairs.jsonl'):
    gids.add(json.loads(l)['group_id'])
open('wave2_group_ids.txt','w').write('\n'.join(gids))
print('wave2 group_ids:', len(gids))
"

# 6) combine waves
echo "[6] combining waves $(date)"
cat candidate_pairs.wave1.jsonl candidate_pairs.wave2.jsonl > candidate_pairs.jsonl
cat detected.wave1.jsonl detected.wave2.jsonl > detected.jsonl
cat captioned.wave1.jsonl captioned.wave2.jsonl > captioned.jsonl
wc -l candidate_pairs.jsonl detected.jsonl captioned.jsonl

# 7) final finalize (diversity cap=1000, no global cap)
echo "[7] finalize combined $(date)"
cd "$D"
python 05_finalize.py --bucket_cap 1000 --global_cap 0 > $L/finalize_combined.log 2>&1 \
  || { echo "FAIL finalize"; tail -20 $L/finalize_combined.log; exit 1; }

# 8) montage + QA
python make_final_montage.py || echo "WARN montage failed"
python qa_check.py > $L/qa_combined.log 2>&1 || echo "WARN qa failed"

echo "=== orch done $(date) ==="
grep -E "final_rows|train:|val:|test:" $L/finalize_combined.log | tail -5
