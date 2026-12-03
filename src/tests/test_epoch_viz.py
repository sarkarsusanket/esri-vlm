"""Standalone test of src/epoch_viz.py: sample pick, heatmap render, limited benchmark.

Run: CUDA_VISIBLE_DEVICES=1 python src/tests/test_epoch_viz.py [limit]
"""
import os
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
os.environ.setdefault("HF_HOME", "/data/susanket/hf_cache")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import yaml  # noqa: E402
import torch  # noqa: E402

from main import CLIPLightningModule  # noqa: E402
from data import CLIPDataModule  # noqa: E402
from epoch_viz import pick_viz_samples, render_heatmaps, run_epoch_eval  # noqa: E402

# arg: an int N (per-dataset limit), or "full" (default) for the complete benchmarks
LIMIT = None if (len(sys.argv) < 2 or sys.argv[1] == "full") else int(sys.argv[1])
OUT_ROOT = Path(os.environ.get("EPOCH_VIZ_OUT", "/tmp/opencode/epoch_viz_test"))
CKPT = Path("/home/susanket/esri-vlm/esri-vlm/sd463mcv/checkpoints/epoch=0-step=8673.ckpt")

cfg = yaml.safe_load(open(SRC / "config-laion.yaml"))

# ---------------------------------------------------------------- datamodule + samples
dm = CLIPDataModule(
    image_backend="laion", laion_clip_name=cfg["model"]["laion_clip_name"],
    image_resolution=224, patch_size=16, context_length=77,
    precomputed_image=False, precomputed_text=False,
    use_masks=True, use_dense=True, use_translated=True, use_keywords=True, use_hard_negatives=True,
    **{k: v for k, v in cfg["data"].items() if k not in ("num_workers", "batch_size")},
    num_workers=0, batch_size=16)
dm.setup("fit")
samples = pick_viz_samples(dm, n=10, seed=0, max_keywords=8)
print("sample files:", [s["file_name"] for s in samples])
print("sample kws  :", [s["keywords"] for s in samples][:3], "...")

# ---------------------------------------------------------------- model: untouched weights
m = CLIPLightningModule(**cfg["model"])
m.cuda()
device = m.device
grid = m.model.patch_grid
print("grid:", grid, "| patch tokens:", grid * grid)

t0 = time.perf_counter()
out0 = OUT_ROOT / "epoch=0"
render_heatmaps(m.model, m.tokenizer, samples, out0, device=device, grid=grid)
print(f"heatmaps(untouched): {time.perf_counter() - t0:.1f}s -> {out0}")

# limited benchmark
t0 = time.perf_counter()
run_epoch_eval(m, out0 / "eval.html", eval_batch_size=64, limit=LIMIT)
dt_lim = time.perf_counter() - t0
print(f"eval(limit={LIMIT}): {dt_lim:.1f}s")
if LIMIT is not None:
    per_ds = 7 + 3  # 7 class + 3 caption datasets
    est_full = dt_lim / (LIMIT * per_ds) * (64922 + 17764)  # rough full-size extrapolation
    print(f"rough full-eval estimate: {est_full / 60:.0f} min")

# ---------------------------------------------------------------- model: sd463mcv checkpoint
if CKPT.is_file():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"])
    t0 = time.perf_counter()
    out1 = OUT_ROOT / "epoch=1"
    render_heatmaps(m.model, m.tokenizer, samples, out1, device=device, grid=grid)
    print(f"heatmaps(sd463mcv): {time.perf_counter() - t0:.1f}s -> {out1}")
    run_epoch_eval(m, out1 / "eval.html", eval_batch_size=64, limit=LIMIT)
    print("eval(sd463mcv, limit) done")
print("ALL OK")
