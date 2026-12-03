"""Monitoring-step smoke test (rank-0 diagnostics: losses, per-objective grads, recall, mIoU).

Run: HF_HUB_OFFLINE=1 python tests/test_monitoring.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))


def _make_module(embed_dim: int = 16):
    from main import CLIPLightningModule

    with tempfile.TemporaryDirectory() as tmp:
        cfg_dir = Path(tmp) / "cfg"
        cfg_dir.mkdir()
        (cfg_dir / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 32}))
        module = CLIPLightningModule(
            text_model_name=str(cfg_dir),
            image_model_name="dinov2_vits14",
            tokenizer_name="Qwen/Qwen3-Embedding-0.6B",
            embed_dim=embed_dim,
            precomputed_image=True,
            precomputed_text=True,
            load_text_backbone=False,
            freeze_text_tower=True,
            freeze_image_tower=True,
            loss_type="clip",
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
            w_region=1.0,
            w_counter=0.0,
            w_threshold=0.0,
            w_uniform=0.2,
            w_silhouette=0.1,
            w_relational=0.1,
            monitor_every_n_steps=1,
            monitor_recall_ks=[1, 10, 50],
        )
        # the fake Qwen config dir is only read at construction time (hidden_size); the temp dir
        # can be removed once the module exists
    return module


def _fake_batch(B: int = 4, K: int = 2, g: int = 2) -> dict:
    torch.manual_seed(0)
    cov = torch.zeros(B, K, g, g)
    cov[0, 0, 0, 0] = 1.0          # image 0, region 0: one patch covered
    cov[0, 1] = 0.5                # image 0, region 1: fully covered
    cov[1, 0] = 1.0                # image 1, region 0: fully covered
    txt = torch.full((B, K), -1, dtype=torch.long)
    txt[0, 0], txt[0, 1], txt[1, 0] = 0, 1, 2
    return {
        "image_emb": torch.randn(B, 1 + g * g, 384),   # [CLS + 4 patches], ViT-S/14 width
        "global_emb": torch.randn(B, 32),              # precomputed Qwen EOS states (fake width)
        "region_cov": cov,
        "region_txt": txt,
        "region_emb": torch.randn(3, 32),              # 3 unique keyword texts
    }


def test_monitoring_step_and_graph_integrity():
    module = _make_module()
    module.eval()
    batch = _fake_batch()

    total, losses, img, patches = module.common_step(batch, 0)
    assert set(losses) == {"global", "region", "uniform", "silhouette", "relational"}, set(losses)
    assert img.shape == (4, 16) and patches.shape == (4, 4, 16)

    captured: dict = {}
    class _FakeTrainer:
        is_global_zero = True
        logger = None
    module.trainer = _FakeTrainer()
    module.log_dict = lambda d, **kw: captured.update(d)

    module._log_monitoring(batch, total, losses, img, patches)

    expected = [
        # unweighted / weighted / share
        "loss/global", "loss_w/global", "loss_frac/global",
        "loss/region", "loss_w/region",
        # per-objective gradient norms + total
        "grad_norm/global", "grad_norm/region", "grad_norm/uniform",
        "grad_norm/silhouette", "grad_norm/relational", "grad_norm/total",
        # pairwise gradient cosines (5 objectives -> 10 pairs)
        "grad_cos/global__region", "grad_cos/uniform__silhouette",
        # concentration
        "dist/img_pairwise_cos_mean", "dist/img_pairwise_cos_std", "dist/img_pairwise_cos_max",
        "dist/txt_pairwise_cos_mean", "dist/txt_pairwise_cos_max",
        # patch collapse
        "spatial/patch_variance_mean", "spatial/patch_variance_max",
        "spatial/patch_pairwise_cos_mean", "spatial/patch_pairwise_cos_max",
        # global retrieval
        "recall/global_i2t@1", "recall/global_t2i@10", "recall/global_i2t_rank_mean",
        # dense (patch) retrieval + localization
        "recall/dense_t2i@1", "recall/dense_i2t@50", "localization/n_regions",
        "localization/miou",
    ]
    missing = [k for k in expected if k not in captured]
    assert not missing, f"missing monitoring keys: {missing}"
    for k, v in captured.items():
        assert torch.isfinite(torch.tensor(v)), (k, v)
    assert 0.0 <= captured["localization/miou"] <= 1.0
    assert captured["localization/n_regions"] == 3.0

    # the training graph must survive the monitoring step: Lightning's backward still works
    total.backward()
    for pname in ("visual.proj.weight", "transformer.proj.weight", "logit_scale"):
        p = dict(module.model.named_parameters())[pname]
        assert p.grad is not None and torch.isfinite(p.grad).all(), pname
    print("PASS test_monitoring_step_and_graph_integrity")
    print(f"  {len(captured)} monitoring keys logged; miou={captured['localization/miou']:.3f}, "
          f"global_i2t@1={captured['recall/global_i2t@1']:.2f}, "
          f"grad_norm/total={captured['grad_norm/total']:.3f}")


if __name__ == "__main__":
    test_monitoring_step_and_graph_integrity()
