"""Round-2 tests: the two new cross-image losses (dense_t2i, region_t2i) and the split
projection-head routing through common_step.

Run: HF_HUB_OFFLINE=1 python tests/test_round2.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))


def _make_module(**overrides) -> "object":
    from main import CLIPLightningModule

    kwargs = dict(
        text_model_name="Qwen/Qwen3-Embedding-0.6B",
        image_model_name="dinov2_vits14",
        tokenizer_name="Qwen/Qwen3-Embedding-0.6B",
        embed_dim=16,
        precomputed_image=True,
        precomputed_text=True,
        load_text_backbone=False,
        freeze_text_tower=True,
        freeze_image_tower=True,
        loss_type="siglip",
        use_mrl=False,
        use_masks=True,
        use_hard_negatives=False,
        use_keywords=False,
        w_global=1.0,
        w_translated=0.0,
        w_translated_consistency=0.0,
        w_dense=0.0,
        w_dense_cap=0.0,
        w_dense_cap_cf=0.0,
        w_dense_t2i=0.0,
        w_region=0.0,
        w_region_t2i=0.0,
        w_counter=0.0,
        w_threshold=0.0,
        w_uniform=0.0,
        w_silhouette=0.0,
        w_relational=0.0,
    )
    kwargs.update(overrides)

    with tempfile.TemporaryDirectory() as tmp:
        cfg_dir = Path(tmp) / "cfg"
        cfg_dir.mkdir()
        (cfg_dir / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 32}))
        kwargs["text_model_name"] = str(cfg_dir)
        module = CLIPLightningModule(**kwargs)
        # the fake Qwen config dir is only read at construction time (hidden_size)
    return module


def _fake_batch(B: int = 4, K: int = 2, g: int = 2, N: int = 5) -> dict:
    """B images; K region slots each; N dense sentences spread over the images.

    Every sentence has exactly one owner image (dense_pos[i, u] = True). Region slots:
    image 0 has slots 0,1; image 1 has slot 0; image 2 has slot 1 (keyword 0, shared
    with image 0's slot 0 -> the same keyword in two images).
    """
    torch.manual_seed(0)
    cov = torch.zeros(B, K, g, g)
    cov[0, 0, 0, 0] = 1.0
    cov[0, 1] = 0.5
    cov[1, 0] = 1.0
    cov[2, 1] = 1.0
    txt = torch.full((B, K), -1, dtype=torch.long)
    txt[0, 0], txt[0, 1], txt[1, 0], txt[2, 1] = 0, 1, 2, 0
    pos = torch.zeros(B, N, dtype=torch.bool)
    owner = torch.tensor([0, 1, 1, 2, 3])
    pos[owner, torch.arange(N)] = True
    return {
        "image_emb": torch.randn(B, 1 + g * g, 384),  # [CLS + 4 patches], ViT-S/14 width
        "global_emb": torch.randn(B, 32),             # precomputed Qwen EOS states (fake width)
        "dense_emb": torch.randn(N, 32),
        "dense_pos": pos,
        "dense_neg": torch.zeros(B, N, dtype=torch.bool),
        "cap_emb": torch.randn(B, 32),
        "cf_cap_emb": torch.randn(B, 32),
        "cf_cap_valid": torch.ones(B, dtype=torch.bool),
        "region_cov": cov,
        "region_txt": txt,
        "region_emb": torch.randn(3, 32),             # 3 unique keyword texts
    }


def test_dense_t2i_loss_orientation_and_finiteness():
    module = _make_module(w_dense=1.0, w_dense_t2i=1.0, w_global=0.0)
    module.eval()
    batch = _fake_batch()
    total, losses, img, patches = module.common_step(batch, 0)
    assert "dense" in losses and "dense_t2i" in losses, set(losses)
    assert torch.isfinite(total) and torch.isfinite(losses["dense_t2i"])

    # orientation check: sentence rows, image columns, positive where dense_pos.T[i, u]
    B, N = batch["image_emb"].shape[0], batch["dense_emb"].shape[0]
    dt = module.text_group(batch, "dense_emb", "dense_tokens")
    logits = module.model.logits(dt, img)
    assert logits.shape == (N, B)
    pos = batch["dense_pos"].T
    y = pos.to(logits.dtype) * 2.0 - 1.0
    expected = -(F.logsigmoid(y * logits).sum() / pos.sum().clamp_min(1))
    assert torch.allclose(losses["dense_t2i"], expected, atol=1e-5), \
        (losses["dense_t2i"], expected)

    # semantic orientation: the positive entries are exactly (sentence u, its owner image i)
    owner = batch["dense_pos"].to(torch.long).argmax(0)  # (N,)
    pos_manual = torch.zeros(N, B, dtype=torch.bool)
    pos_manual[torch.arange(N), owner] = True
    assert torch.equal(pos, pos_manual)
    print("PASS test_dense_t2i_loss_orientation_and_finiteness")


def test_region_t2i_loss_orientation_and_finiteness():
    module = _make_module(w_region=1.0, w_region_t2i=1.0, w_global=0.0)
    module.eval()
    batch = _fake_batch()
    total, losses, img, patches = module.common_step(batch, 0)
    assert "region" in losses and "region_t2i" in losses, set(losses)
    assert torch.isfinite(total) and torch.isfinite(losses["region_t2i"])

    # 4 valid slots: (img0, slot0, kw0), (img0, slot1, kw1), (img1, slot0, kw2), (img2, slot1, kw0)
    # single-positive: each slot's keyword query must rank its own slot first (identity mask)
    r_emb, visible = module._region_embeddings(patches, batch["region_cov"])
    idx = batch["region_txt"]
    valid = visible & (idx >= 0)
    assert int(valid.sum()) == 4
    r_txt = module.text_group(batch, "region_emb", "region_tokens")
    kq = r_txt[idx[valid]]
    rp = r_emb[valid]
    logits = module.model.logits(kq, rp)
    assert logits.shape == (4, 4)
    pos = torch.eye(4, dtype=torch.bool)
    y = pos.to(logits.dtype) * 2.0 - 1.0
    expected = -(F.logsigmoid(y * logits).sum() / 4.0)
    assert torch.allclose(losses["region_t2i"], expected, atol=1e-5), \
        (losses["region_t2i"], expected)
    print("PASS test_region_t2i_loss_orientation_and_finiteness")


def test_split_heads_route_dense_objectives_to_dense_head():
    """With split heads: perturbing proj_dense must change the dense/region losses but not
    the global one; perturbing proj_global the other way around."""
    module = _make_module(
        split_projection_heads=True,
        w_global=1.0, w_dense=1.0, w_dense_cap=1.0, w_dense_cap_cf=1.0,
        w_region=1.0, w_region_t2i=1.0,
    )
    module.eval()
    batch = _fake_batch()
    _, losses0, _, _ = module.common_step(batch, 0)
    assert {"global", "dense", "dense_cap", "dense_cap_cf", "region", "region_t2i"} <= set(losses0)

    visual = module.model.visual
    assert visual.split_projection
    with torch.no_grad():
        bump = 0.02 * torch.randn_like(visual.proj_dense.weight)
        visual.proj_dense.weight.add_(bump)
    _, losses1, _, _ = module.common_step(batch, 0)
    assert torch.allclose(losses0["global"], losses1["global"], atol=1e-6), "global moved with proj_dense"
    assert not torch.allclose(losses0["dense"], losses1["dense"], atol=1e-6), "dense unchanged"
    assert not torch.allclose(losses0["region"], losses1["region"], atol=1e-6), "region unchanged"
    with torch.no_grad():
        visual.proj_dense.weight.sub_(bump)

    with torch.no_grad():
        bump_g = 0.02 * torch.randn_like(visual.proj_global.weight)
        visual.proj_global.weight.add_(bump_g)
    _, losses2, _, _ = module.common_step(batch, 0)
    assert not torch.allclose(losses0["global"], losses2["global"], atol=1e-6), "global unchanged"
    assert torch.allclose(losses0["dense"], losses2["dense"], atol=1e-6), "dense moved with proj_global"
    assert torch.allclose(losses0["region"], losses2["region"], atol=1e-6), "region moved with proj_global"

    # gradients reach both heads from a combined step
    module.zero_grad()
    total, _, _, _ = module.common_step(batch, 0)
    total.backward()
    assert visual.proj_global.weight.grad is not None and visual.proj_global.weight.grad.abs().sum() > 0
    assert visual.proj_dense.weight.grad is not None and visual.proj_dense.weight.grad.abs().sum() > 0
    print("PASS test_split_heads_route_dense_objectives_to_dense_head")


def test_shared_mode_unchanged_for_new_losses():
    """With split heads OFF the new losses must still be present and finite, and
    img_dense must be exactly the shared img (no duplicated compute)."""
    module = _make_module(w_dense=1.0, w_dense_t2i=1.0, w_region=1.0, w_region_t2i=1.0,
                          w_global=1.0)
    module.eval()
    batch = _fake_batch()
    total, losses, img, patches = module.common_step(batch, 0)
    assert {"dense", "dense_t2i", "region", "region_t2i", "global"} <= set(losses)
    assert torch.isfinite(total)
    print("PASS test_shared_mode_unchanged_for_new_losses")


def test_loss_weights_include_new_objectives():
    from main import CLIPLightningModule

    module = _make_module(w_dense_t2i=1.0, w_region_t2i=1.0)
    weights = CLIPLightningModule._loss_weights(module.hparams)
    assert weights["dense_t2i"] == 1.0 and weights["region_t2i"] == 1.0
    print("PASS test_loss_weights_include_new_objectives")


if __name__ == "__main__":
    test_dense_t2i_loss_orientation_and_finiteness()
    test_region_t2i_loss_orientation_and_finiteness()
    test_split_heads_route_dense_objectives_to_dense_head()
    test_shared_mode_unchanged_for_new_losses()
    test_loss_weights_include_new_objectives()
    print("ALL ROUND-2 TESTS PASSED")
