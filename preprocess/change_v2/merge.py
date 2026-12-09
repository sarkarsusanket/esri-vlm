"""Merge per-shard JSONL files into the canonical file (deduped by pair_id).
Usage: python merge.py detected 3   # merge 3 shards of detected.jsonl
       python merge.py captioned 3
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT
import shardutil


def main():
    name = sys.argv[1]          # "detected" or "captioned"
    nshards = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    canon = OUT / f"{name}.jsonl"
    n = shardutil.merge(canon, nshards)
    print(f"merged {name}: {n:,} rows -> {canon}")


if __name__ == "__main__":
    main()
