"""Stage 1: extract before/after tiles (PNG) for the candidate pairs from the corpus.

Streams the image-*.parquet (file_name, image_bytes), and for every file_name we need,
decodes + saves to IMG/{pair_id}_before.png / _after.png. Resumable (skips pairs that
already have both PNGs). Reports pairs whose tiles are missing from the corpus.

Output: OUT/extract_status.jsonl  {pair_id, ok, missing:[...]}
"""
import argparse, io, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
from common import CORPUS, OUT, IMG
from PIL import Image
import pyarrow.parquet as pq

def main(n_files=7, workers=24, shard=0, nshards=1):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import shardutil
    pairs = [json.loads(l) for l in open(OUT / "candidate_pairs.jsonl")]
    pairs = shardutil.shard_slice(pairs, shard, nshards)
    print(f"stage1 [shard {shard}/{nshards}]: {len(pairs):,} candidate pairs", flush=True)

    # resumable: which pairs already complete?
    def complete(pid):
        return (IMG / f"{pid}_before.png").exists() and (IMG / f"{pid}_after.png").exists()
    todo_pairs = [c for c in pairs if not complete(c["pair_id"])]
    print(f"pairs to extract: {len(todo_pairs):,} (skipped {len(pairs)-len(todo_pairs):,} already done)", flush=True)

    if todo_pairs:
        # map file_name -> list of (pair_id, which)  [only for pairs still to do]
        need = {}
        for c in todo_pairs:
            need.setdefault(c["before_file"], []).append((c["pair_id"], "before"))
            need.setdefault(c["after_file"], []).append((c["pair_id"], "after"))
        print(f"unique tiles needed: {len(need):,}", flush=True)

        found_count = 0
        todo_names = set(need.keys())
        files = sorted(CORPUS.glob("image-0*.parquet"))
        with ThreadPoolExecutor(workers) as pool:
            for pf_path in files:
                pf = pq.ParquetFile(str(pf_path))
                for rb in pf.iter_batches(batch_size=200000, columns=["file_name", "image_bytes"]):
                    names = rb.column("file_name").to_pylist()   # small (strings only)
                    bytes_col = rb.column("image_bytes")          # lazy; read selectively
                    jobs = []
                    for i, n in enumerate(names):
                        if n in todo_names:
                            todo_names.discard(n)
                            jobs.append((n, bytes_col[i].as_py()))  # read ONLY this tile's bytes
                    if jobs:
                        def save(nb, need=need):
                            n, b = nb
                            for pid, which in need[n]:
                                outp = IMG / f"{pid}_{which}.png"
                                if outp.exists():
                                    continue
                                try:
                                    outp.write_bytes(b)   # raw JPEG bytes; PIL reads by content
                                except Exception:
                                    pass
                        list(pool.map(save, jobs))
                        found_count += len(jobs)
                        if (found_count // 20000) % 5 == 0 and found_count % 20000 < len(jobs):
                            print(f"  ...{found_count:,}/{len(need):,} tiles", flush=True)
                    if not todo_names:
                        break
                if not todo_names:
                    break
        print(f"found {found_count:,}/{len(need):,} needed tiles", flush=True)
    else:
        print("nothing to extract (all pairs complete)", flush=True)

    # status (per-shard file to avoid write contention)
    missing_pairs = []
    statusp = OUT / ("extract_status.jsonl" if nshards == 1 else f"extract_status.s{shard}.jsonl")
    with open(statusp, "w") as fh:
        for c in pairs:
            ok = complete(c["pair_id"])
            missing = []
            if not (IMG / f"{c['pair_id']}_before.png").exists(): missing.append(c["before_file"])
            if not (IMG / f"{c['pair_id']}_after.png").exists(): missing.append(c["after_file"])
            fh.write(json.dumps({"pair_id": c["pair_id"], "ok": ok, "missing": missing}) + "\n")
            if not ok:
                missing_pairs.append(c["pair_id"])
    print(f"stage1 [shard {shard}/{nshards}] complete pairs: {len(pairs)-len(missing_pairs):,}  missing: {len(missing_pairs):,}", flush=True)

if __name__ == "__main__":
    import argparse
    sys.path.insert(0, str(Path(__file__).parent))
    import shardutil
    ap = argparse.ArgumentParser()
    shardutil.add_shard_args(ap)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    main(workers=a.workers, shard=a.shard, nshards=a.nshards)
