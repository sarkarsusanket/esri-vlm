"""Benchmark one full training step (common_step + backward) of the LAION CLIP backend.

Measures peak GPU memory + step time for a few batch sizes, with the model config from
config-laion.yaml. Run: python tests/bench_step.py [batch_size]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

os.environ.setdefault("HF_HOME", "/data/susanket/hf_cache")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))

B = int(sys.argv[1]) if len(sys.argv) > 1 else 32
CKPT = os.environ.get("BENCH_CKPT", "1") == "1"  # gradient checkpointing on/off

import yaml  # noqa: E402
from data import ClipCollator  # noqa: E402
from main import CLIPLightningModule  # noqa: E402
from model import OpenClipTokenizer  # noqa: E402

cfg = yaml.safe_load(open(SRC / "config-laion.yaml"))
model_kw = {**cfg["model"], "gradient_checkpointing": CKPT}
m = CLIPLightningModule(**model_kw)
m.cuda().train()
torch.cuda.synchronize()

tok = OpenClipTokenizer.from_pretrained(cfg["model"]["laion_clip_name"])
coll = ClipCollator(tok, context_length=77, grid=14)

def fake_sample(i: int) -> dict:
    dense = [f"the image shows object {i} part {j} in the scene" for j in range(5)]
    n_reg = 2 if i % 2 == 0 else 0
    return {
        "image": torch.randn(3, 224, 224),
        "summary": f"an aerial view of scene {i} with buildings and roads",
        "dense": dense,
        "dense_text": " ".join(dense),
        "hard_negs": [f"the image shows object {i} part {j} but inverted" for j in range(2)],
        "keywords": [f"kw{i}a", f"kw{i}b"],
        "region_kws": [f"road", f"shrubs"][:n_reg],
        "region_cov": (np.random.rand(n_reg, 14, 14) > 0.5).astype(np.float32) if n_reg
                      else np.zeros((0, 14, 14), np.float32),
        "translated": f"eine zusammenfassung von szene {i}" if i % 3 == 0 else "",
        "cf_text": f"ein gegenbeispiel absatz {i} mit negationen",
    }

samples = [fake_sample(i) for i in range(B)]
batch = coll(samples)
batch = {k: (v.cuda() if torch.is_tensor(v) else
             {kk: vv.cuda() for kk, vv in v.items()}) for k, v in batch.items()}

opt = torch.optim.AdamW(m.parameters(), lr=1e-5)

# warmup (cudnn autotune + allocator pools)
for _ in range(3):
    opt.zero_grad()
    total, _ = m.common_step(batch, 0)
    total.backward()
    opt.step()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
m.zero_grad()

t0 = time.perf_counter()
total, losses = m.common_step(batch, 0)
total.backward()
opt.step()
torch.cuda.synchronize()
dt = time.perf_counter() - t0

peak = torch.cuda.max_memory_allocated() / 2**30
reserved = torch.cuda.max_memory_reserved() / 2**30
n_txt = sum(int(batch[k]["input_ids"].shape[0]) for k in batch if k.endswith("_tokens"))
print(f"batch={B} checkpointing={CKPT} | loss={float(total):.3f}")
print(f"  step time (fwd+bwd+adam): {dt*1000:.0f} ms   ({B/dt:.1f} img/s on this GPU)")
print(f"  peak allocated: {peak:.1f} GB   reserved: {reserved:.1f} GB")
print(f"  text sequences in batch: {n_txt}")
