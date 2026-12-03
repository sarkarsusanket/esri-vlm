"""Per-epoch visualisation + benchmark evaluation callback (rank 0 only).

After every training epoch -- and once at fit start with the untouched weights -- it
writes into the run folder next to the checkpoints:

    <run>/epoch_viz/
        samples.json                 the N sample images (file names + keywords), fixed for the run
        epoch=<k>/
            heatmaps.html            one row per sample image: the original, then one
                                     patch-level heatmap per caption keyword
            img*.png                 the rendered cells
            eval.html                the eval/eval.py benchmark report for these weights

``epoch=0`` is the "weights as-is" state (zero training epochs done); ``epoch=1`` is the
state after the first epoch, and so on.

How the heatmaps are computed
-----------------------------
For each sample image the vision tower is run once; every patch token (CLS excluded) is
projected into the joint embedding space (exactly what the region loss trains against).
For each caption keyword the text tower encodes the bare keyword; the per-patch
similarity to that keyword is laid out on the patch grid, min-max normalised, mapped
through a magma colormap and blended over the original image. Because the same N images
and the same keywords are used every epoch, the heatmaps are directly comparable over
time.

The benchmark pass reuses ``eval/eval.py`` (image-class + image-caption suites, MRL
breakdown). The image normalisation is chosen to match the backend
(CLIP stats for the laion backend, ImageNet otherwise).
"""
from __future__ import annotations

import html as _html
import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from lightning.pytorch import Callback
from lightning.pytorch.callbacks import ModelCheckpoint

from shards import MEAN, STD

try:  # matplotlib >= 3.5
    from matplotlib import colormaps as _cmaps

    def _cmap(name: str = "magma"):
        return _cmaps[name]
except ImportError:  # pragma: no cover - very old matplotlib
    from matplotlib import cm as _cmaps

    def _cmap(name: str = "magma"):
        return _cmaps.get_cmap(name)


def slugify(kw: str, maxlen: int = 24) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(kw).lower()).strip("_")
    return s[:maxlen] or "kw"


# --------------------------------------------------------------------------- sampling
def pick_viz_samples(datamodule, n: int = 10, seed: int = 0, max_keywords: int = 8) -> List[Dict]:
    """Pick ``n`` fixed samples (validation split, deterministic transform) for heatmaps.

    Returns dicts with ``file_name``, ``keywords``, ``img`` (3,H,W normalised tensor,
    as the dataloader serves it) and ``img_u8`` (H,W,3 uint8 for display). The pick is
    seeded, so a resumed run reproduces the same images.
    """
    ds = getattr(datamodule, "val_dataset", None)
    if ds is None:
        ds = datamodule.train_dataset
    builder = ds.builder                      # AerialClipDataset -> SampleBuilder
    cfg, index = builder.cfg, builder.index
    mean = np.asarray(cfg.img_mean, np.float32) if cfg.img_mean is not None else MEAN
    std = np.asarray(cfg.img_std, np.float32) if cfg.img_std is not None else STD
    rng = np.random.default_rng(seed)
    idx = sorted(int(i) for i in rng.choice(len(ds), size=min(n, len(ds)), replace=False))

    samples = []
    for i in idx:
        s = ds[i]
        if "image" not in s:
            raise ValueError("this datamodule serves precomputed image embeddings, not pixels; "
                             "keyword heatmaps need a live-pixel backend (precomputed_image=false)")
        rec = index.records[int(ds.indices[i])]
        img = torch.from_numpy(np.ascontiguousarray(s["image"], dtype=np.float32))  # (3,H,W)
        kws = [k for k in (s.get("keywords") or []) if str(k).strip()][:max_keywords]
        std3 = std.reshape(3, 1, 1)
        mean3 = mean.reshape(3, 1, 1)
        img_u8 = (np.clip(img.numpy() * std3 + mean3, 0, 1) * 255.0).astype(np.uint8)
        samples.append({
            "file_name": rec.file_name,
            "summary": rec.summary,
            "keywords": kws,
            "img": img,
            "img_u8": np.ascontiguousarray(img_u8.transpose(1, 2, 0)),
        })
    return samples


# --------------------------------------------------------------------------- heatmaps
def _heat_cell(patches: torch.Tensor, keyword: str, model, tokenizer, grid: int, device) -> Optional[Dict]:
    """Patch-level similarity grid of one keyword against the image's patch tokens."""
    # both backends accept a bare input-ids tensor (LaionCLIP unwraps dicts, the DINOv2
    # TextTransformer wants a tensor) -- pass the ids directly
    ids = tokenizer([keyword], return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        t = F.normalize(model.encode_text(ids), dim=-1)           # (1, D)
        sim = (patches[0] @ t[0])                                  # (P,)
    sim = sim.cpu().numpy().astype(np.float32).reshape(grid, grid)
    lo, hi = float(sim.min()), float(sim.max())
    heat = (sim - lo) / max(hi - lo, 1e-8)
    return {"keyword": keyword, "sim": sim, "heat": heat, "min": lo, "max": hi}


def render_heatmaps(model, tokenizer, samples: List[Dict], out_dir: Path,
                    device, grid: int = 14, blend: float = 0.55) -> Path:
    """Render original + per-keyword heatmap cells for the samples; writes heatmaps.html."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmap = _cmap("magma")
    H = samples[0]["img"].shape[-1] if samples else 224
    rows = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for n, s in enumerate(samples):
                img = s["img"].unsqueeze(0).to(device)
                _, patches = model.encode_image(img, return_patches=True)   # (1, P, D)
                P = patches.shape[1]
                g = int(round(P ** 0.5))
                if g * g != P:  # unexpected token count: fall back to the expected grid
                    g = grid
                patches = F.normalize(patches, dim=-1)
                Image.fromarray(s["img_u8"]).save(out_dir / f"img{n:02d}.png")
                cells = [f'<div class="cell"><img src="img{n:02d}.png">'
                         f'<div class="cap">original</div></div>']
                for kw in s["keywords"]:
                    r = _heat_cell(patches, kw, model, tokenizer, g, device)
                    if r is None:
                        continue
                    heat_img = np.asarray(cmap(r["heat"])[:, :, :3], dtype=np.float32) * 255.0
                    heat_img = np.asarray(
                        Image.fromarray(heat_img.astype(np.uint8)).resize((H, H), Image.Resampling.BICUBIC),
                        dtype=np.float32)
                    overlay = np.clip((1 - blend) * s["img_u8"] + blend * heat_img, 0, 255).astype(np.uint8)
                    fname = f"img{n:02d}__{slugify(kw)}.png"
                    Image.fromarray(overlay).save(out_dir / fname)
                    cells.append(f'<div class="cell"><img src="{fname}">'
                                 f'<div class="cap">{_html.escape(kw)}'
                                 f'<span class="sim">max&nbsp;{r["max"]:.2f} / '
                                 f'min&nbsp;{r["min"]:.2f}</span></div></div>')
                rows.append(
                    f'<div class="sample"><div class="slabel">{n + 1}. '
                    f'{_html.escape(s["file_name"])}'
                    f'{" &mdash; " + _html.escape(s["summary"][:160]) if s["summary"] else ""}</div>'
                    f'<div class="cells">{"".join(cells)}</div></div>')
    finally:
        if was_training:
            model.train()

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Keyword heatmaps</title>
<style>
  body {{ font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; background: #0f1115; color: #e5e7eb; margin: 24px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .meta {{ color: #9ca3af; font-size: 13px; margin-bottom: 20px; }}
  .sample {{ margin-bottom: 26px; }}
  .slabel {{ font-size: 13px; color: #d1d5db; margin-bottom: 6px; word-break: break-all; }}
  .cells {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .cell {{ display: flex; flex-direction: column; align-items: center; gap: 4px; }}
  .cell img {{ border: 1px solid #374151; border-radius: 6px; display: block; }}
  .cap {{ font-size: 12px; color: #9ca3af; max-width: 130px; text-align: center; }}
  .sim {{ color: #6b7280; display: block; font-size: 11px; }}
</style></head>
<body>
<h1>Keyword heatmaps &mdash; patch-level similarity to each caption keyword</h1>
<div class="meta">Grid {grid}&times;{grid} patch tokens projected into the joint space; colour = similarity
to the keyword (magma, min-max normalised per keyword). Same {len(samples)} images every epoch.</div>
{"".join(rows)}
</body></html>"""
    html_path = out_dir / "heatmaps.html"
    html_path.write_text(doc, encoding="utf-8")
    return html_path


# --------------------------------------------------------------------------- benchmark
def _load_eval_module():
    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("vlm_eval", repo / "eval" / "eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_epoch_eval(pl_module, out_html: Path, mrl_dims=None, eval_batch_size: int = 64,
                   limit: Optional[int] = None) -> None:
    """Run the eval/eval.py benchmark suite on the live module and write ``out_html``."""
    ev = _load_eval_module()
    hp = dict(pl_module.hparams)
    laion = hp.get("image_backend") == "laion"
    mean, std = (ev.CLIP_MEAN, ev.CLIP_STD) if laion else (ev.IMAGENET_MEAN, ev.IMAGENET_STD)
    mrl_dims = list(hp.get("mrl_dims") or [64, 128, 256])
    device = pl_module.device
    model, tokenizer = pl_module.model, pl_module.tokenizer
    was_training = model.training
    model.eval()
    try:
        ev.run_eval(model, tokenizer, device, str(out_html),
                    batch_size=eval_batch_size, mrl_dims=mrl_dims,
                    mean=mean, std=std, limit=limit, ckpt_label=out_html.parent.name)
    finally:
        if was_training:
            model.train()


# --------------------------------------------------------------------------- callback
class EpochVizCallback(Callback):
    """After each epoch (and once at fit start on the untouched weights): keyword heatmaps
    + the full benchmark HTML, into ``<run>/epoch_viz/epoch=<k>/`` next to the checkpoints."""

    def __init__(self, n_images: int = 10, seed: int = 0, max_keywords: int = 8,
                 eval_batch_size: int = 64, eval_limit: Optional[int] = None,
                 enabled: bool = True):
        self.n_images, self.seed = int(n_images), int(seed)
        self.max_keywords, self.eval_batch_size = int(max_keywords), int(eval_batch_size)
        self.eval_limit = eval_limit
        self.enabled = enabled
        self.root: Optional[Path] = None
        self.samples: List[Dict] = []
        self.grid = 14

    def setup(self, trainer, pl_module, stage: str) -> None:
        if not self.enabled or stage != "fit" or not trainer.is_global_zero:
            return
        ckpt_dir = next((Path(cb.dirpath) for cb in trainer.callbacks
                         if isinstance(cb, ModelCheckpoint)), None)
        base = ckpt_dir.parent if ckpt_dir is not None else Path(trainer.log_dir or ".")
        self.root = base / "epoch_viz"
        self.root.mkdir(parents=True, exist_ok=True)
        self.grid = int(getattr(pl_module.model, "patch_grid", 14))
        self.samples = pick_viz_samples(trainer.datamodule, self.n_images, self.seed, self.max_keywords)
        manifest = [{k: v for k, v in s.items() if k not in ("img", "img_u8")} for s in self.samples]
        (self.root / "samples.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
        print(f"[epoch_viz] {len(self.samples)} sample images fixed for this run -> {self.root}")

    def _run(self, trainer, pl_module, k: int) -> None:
        out = self.root / f"epoch={k}"
        t0 = time.perf_counter()
        device = pl_module.device
        print(f"[epoch_viz] epoch={k}: rendering heatmaps ...")
        render_heatmaps(pl_module.model, pl_module.tokenizer, self.samples, out,
                        device=device, grid=self.grid)
        print(f"[epoch_viz] epoch={k}: running benchmark eval ...")
        run_epoch_eval(pl_module, out / "eval.html", eval_batch_size=self.eval_batch_size,
                       limit=self.eval_limit)
        print(f"[epoch_viz] epoch={k} done in {time.perf_counter() - t0:.0f}s -> {out}")

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        # "epoch=0" = the untouched weights, before any training step
        if self.enabled and trainer.is_global_zero and trainer.current_epoch == 0:
            self._run(trainer, pl_module, 0)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if self.enabled and trainer.is_global_zero:
            self._run(trainer, pl_module, trainer.current_epoch + 1)
