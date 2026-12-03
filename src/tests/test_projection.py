"""Projection-head tests. Run: python tests/test_projection.py"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from model import (DINOv2ImageTower, PROJECTION_TYPES, build_projection)  # noqa: E402


def _build_kwargs(projection_type: str):
    return dict(
        projection_type=projection_type,
        dropout=0.0,
        num_layers=2,
        num_heads=4,
        ff_dim=32,
    )


def _tower_kwargs(projection_type: str):
    return dict(
        projection_type=projection_type,
        projection_dropout=0.0,
        projection_num_layers=2,
        projection_num_heads=4,
        projection_ff_dim=32,
    )


def test_projection_heads_preserve_shape_and_gradients():
    x = torch.randn(2, 3, 32, requires_grad=True)
    for projection_type in PROJECTION_TYPES:
        proj = build_projection(32, 16, **_build_kwargs(projection_type))
        y = proj(x)
        assert y.shape == (2, 3, 16), (projection_type, y.shape)
        assert torch.isfinite(y).all()
        loss = y.sum()
        loss.backward(retain_graph=True)
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_image_tower_accepts_every_projection_type():
    features = torch.randn(2, 5, 384)  # DINOv2 ViT-S/14 CLS + 4 patches
    for projection_type in PROJECTION_TYPES:
        tower = DINOv2ImageTower(
            model_name="dinov2_vits14",
            embed_dim=16,
            freeze=True,
            precomputed=True,
            **_tower_kwargs(projection_type),
        )
        cls = tower(features)
        cls2, patches = tower(features, return_patches=True)
        assert cls.shape == (2, 16), (projection_type, cls.shape)
        assert torch.equal(cls, cls2)
        assert patches.shape == (2, 4, 16), (projection_type, patches.shape)


def test_linear_probe_keeps_checkpoint_key_layout():
    proj = build_projection(32, 16, projection_type="linear_probe")
    assert isinstance(proj, nn.Linear)
    assert set(proj.state_dict()) == {"weight"}


def test_unknown_projection_type_is_rejected():
    try:
        build_projection(32, 16, projection_type="nope")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown projection_type")


def test_transformer_heads_must_divide_embed_dim():
    try:
        build_projection(32, 16, projection_type="transformer", num_heads=5)
    except ValueError:
        return
    raise AssertionError("expected ValueError for invalid num_heads")


def test_resolve_projection_type_maps_asymmetric_and_passes_through():
    from model import resolve_projection_type

    # asymmetric type pins its own layer count regardless of the caller's num_layers
    assert resolve_projection_type("transformer_image", 1) == ("transformer", "linear_probe", 2)
    assert resolve_projection_type("transformer_image", 4) == ("transformer", "linear_probe", 2)
    # symmetric types build the same head on both towers and keep the caller's num_layers
    assert resolve_projection_type("mlp", 3) == ("mlp", "mlp", 3)
    assert resolve_projection_type("transformer", 5) == ("transformer", "transformer", 5)
    try:
        resolve_projection_type("nope")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown projection_type")


def test_clip_transformer_image_is_asymmetric():
    import json
    import tempfile
    from model import CLIP, TransformerProjection

    with tempfile.TemporaryDirectory() as tmp:
        cfg_dir = Path(tmp) / "cfg"
        cfg_dir.mkdir()
        (cfg_dir / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 32}))

        clip = CLIP(
            embed_dim=16,
            text_model_name=str(cfg_dir),
            image_model_name="dinov2_vits14",
            precomputed_image=True,
            precomputed_text=True,
            load_text_backbone=False,
            freeze_text_tower=True,
            projection_type="transformer_image",
            projection_num_heads=4,
        )

    # image: 2-layer transformer head; text: plain linear probe (frozen-simple)
    assert isinstance(clip.visual.proj, TransformerProjection)
    assert len(clip.visual.proj.encoder.layers) == 2
    assert isinstance(clip.transformer.proj, nn.Linear)
    assert set(clip.transformer.proj.state_dict()) == {"weight"}

    # forward both ways
    img = torch.randn(2, 5, 384)  # [CLS + 4 patches], DINOv2 ViT-S/14 width
    assert clip.encode_image(img).shape == (2, 16)
    assert clip.encode_text_emb(torch.randn(2, 32)).shape == (2, 16)


def test_transformer_projection_chunking_is_exact():
    from model import TransformerProjection

    x = torch.randn(101, 32)
    with torch.no_grad():
        torch.manual_seed(0)
        full = TransformerProjection(32, 16, num_layers=2, num_heads=4, ff_dim=32)(x)
        torch.manual_seed(0)  # identical weights, small max_attn_batch forces the chunked path
        chunked = TransformerProjection(32, 16, num_layers=2, num_heads=4, ff_dim=32,
                                        max_attn_batch=7)(x)
    assert torch.equal(chunked, full)


def test_transformer_projection_handles_patch_scale_batch():
    """1024 images x 256 patches through the head: previously crashed with
    'CUDA error: invalid argument' (SDPA gridDim.y/z cap of 65535) in one call."""
    if not torch.cuda.is_available():
        print("SKIP test_transformer_projection_handles_patch_scale_batch (no CUDA)")
        return
    from model import TransformerProjection

    torch.manual_seed(0)
    proj = TransformerProjection(384, 256, num_layers=2, num_heads=8, ff_dim=1024).cuda().eval()
    x = torch.randn(1024 * 256, 384, device="cuda")
    with torch.no_grad():
        y = proj(x)
    assert y.shape == (1024 * 256, 256)
    assert torch.isfinite(y).all()


def run_all():
    for fn in (test_projection_heads_preserve_shape_and_gradients,
               test_image_tower_accepts_every_projection_type,
               test_linear_probe_keeps_checkpoint_key_layout,
               test_unknown_projection_type_is_rejected,
               test_transformer_heads_must_divide_embed_dim,
               test_resolve_projection_type_maps_asymmetric_and_passes_through,
               test_clip_transformer_image_is_asymmetric,
               test_transformer_projection_chunking_is_exact,
               test_transformer_projection_handles_patch_scale_batch):
        fn()
        print("PASS", fn.__name__)


if __name__ == "__main__":
    run_all()
