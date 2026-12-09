"""Sharding helpers for multi-GPU data-parallel runs of the VLM stages.

Each stage processes `todo[shard::nshards]` and appends to a per-shard JSONL file.
After all shards finish, merge() consolidates the shard files into the canonical
JSONL (deduped by pair_id). Resumable: a shard skips ids already in its own file
or the canonical file.
"""
import json
from pathlib import Path


def shard_slice(todo, shard, nshards):
    if nshards <= 1:
        return todo
    return todo[shard::nshards]


def shard_path(canonical: Path, shard: int) -> Path:
    return canonical.parent / (canonical.stem + f".s{shard}" + canonical.suffix)


def load_done(canonical: Path, shard: int, key="pair_id"):
    """Set of ids already completed (canonical file + this shard's file)."""
    done = set()
    for p in [canonical, shard_path(canonical, shard)]:
        if p.exists():
            with open(p) as fh:
                for l in fh:
                    try:
                        done.add(json.loads(l)[key])
                    except Exception:
                        pass
    return done


def merge(canonical: Path, nshards: int, key="pair_id"):
    """Merge canonical + all shard files into canonical, deduped by key (first wins)."""
    seen = set()
    rows = []
    order = [canonical] + [shard_path(canonical, s) for s in range(nshards)]
    for p in order:
        if not p.exists():
            continue
        with open(p) as fh:
            for l in fh:
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                if r[key] in seen:
                    continue
                seen.add(r[key])
                rows.append(r)
    with open(canonical, "w") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    # remove shard files so a later single-process run doesn't double-count
    for s in range(nshards):
        sp = shard_path(canonical, s)
        if sp.exists():
            sp.unlink()
    return len(rows)


def add_shard_args(ap, default_shard=0, default_nshards=1):
    ap.add_argument("--shard", type=int, default=default_shard)
    ap.add_argument("--nshards", type=int, default=default_nshards)
