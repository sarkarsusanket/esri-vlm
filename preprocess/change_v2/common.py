"""Shared constants + helpers for the change-v2 pipeline."""
from pathlib import Path

CORPUS = Path("/data/susanket/vlm/datav2")
OUT = Path("/data/susanket/vlm/data-change-v2")
IMG = OUT / "images"
CAPT = OUT / "captions"
FINAL = OUT / "final"
LOGS = OUT / "logs"

M4B = "/data/susanket/models/qwen35/Qwen3.5-4B"
M9B = "/data/susanket/models/qwen35/Qwen3.5-9B"

for d in (IMG, CAPT, FINAL, LOGS):
    d.mkdir(parents=True, exist_ok=True)
