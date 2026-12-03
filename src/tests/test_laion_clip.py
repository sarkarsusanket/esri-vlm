"""LAION CLIP backend tests: open_clip parity, tokenizer, full/peft unfreeze, e2e step.

Run: python tests/test_laion_clip.py
Needs open_clip; the LAION checkpoints are pulled from the HF cache on first use.
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

# use the shared HF cache when present (the checkpoints are cached there on this machine)
if "HF_HOME" not in os.environ and Path("/data/susanket/hf_cache").is_dir():
    os.environ["HF_HOME"] = "/data/susanket/hf_cache"

import open_clip  # noqa: E402

from model import LaionCLIP, OpenClipTokenizer, build_model, load_laion_clip  # noqa: E402

B16 = "laion/CLIP-ViT-B-16-laion2B-s34B-b88K"
B32 = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
TEXTS = ["a photo of a house with a red roof", "blue surface",
         "a car parked on the road", "green field and trees"]


def _hf(name: str) -> str:
    return name if name.startswith("hf-hub:") else "hf-hub:" + name


def test_build_model_parity():
    """The repo OpenAICLIP must match open_clip's own LAION model to fp32 precision."""
    name = _hf(B16)
    oc, _, _ = open_clip.create_model_and_transforms(name, device="cpu")
    clip = build_model(dict(oc.state_dict()), gelu="standard")
    assert next(clip.parameters()).dtype == torch.float32
    assert clip.visual.proj.shape == (768, 512)          # joint space
    assert clip.visual.positional_embedding.shape[0] == 197  # 14x14 + CLS

    x = torch.randn(2, 3, 224, 224)
    tids = open_clip.get_tokenizer(name)(TEXTS[:2], context_length=77)
    hook = {}
    oc.visual.transformer.resblocks[-1].register_forward_hook(lambda m, i, o: hook.update(o=o))
    with torch.no_grad():
        cls = clip.visual(x)
        _, patches = clip.visual(x, return_patches=True)
        txt = clip.transformer(tids)
        oc_cls = oc.encode_image(x)
        oc_txt = oc.encode_text(tids)
        oc_patch = oc.visual.ln_post(hook["o"][:, 1:]) @ oc.visual.proj

    assert cls.shape == (2, 512) and txt.shape == (2, 512) and patches.shape == (2, 196, 512)
    assert (cls - oc_cls).abs().max().item() < 1e-4, "CLS parity"
    assert (txt - oc_txt).abs().max().item() < 1e-4, "text parity"
    assert (patches - oc_patch).abs().max().item() < 1e-4, "patch parity"
    li, lt = clip(x, tids)
    assert li.shape == (2, 2) and torch.isfinite(li).all()
    print("PASS test_build_model_parity")


def test_b32_shapes():
    clip = load_laion_clip(B32)
    assert clip.visual.positional_embedding.shape[0] == 50  # 7x7 + CLS
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        c, p = clip.visual(x, return_patches=True)
    assert c.shape == (1, 512) and p.shape == (1, 49, 512)
    print("PASS test_b32_shapes")


def test_openclip_tokenizer():
    tok = OpenClipTokenizer.from_pretrained(B16)
    assert tok.context_length == 77 and tok.eos_token_id == 49407 and tok.pad_token_id == 0
    out = tok(["a cat", "a " * 300], padding=True, truncation=True,
              max_length=77, return_tensors="pt")
    ids, mask = out["input_ids"], out["attention_mask"]
    assert ids.dtype == torch.long and ids.shape[0] == 2 and ids.shape[1] == 77
    assert ids[0, 0].item() == 49406                       # SOT
    last = (ids[0] != 0).nonzero().flatten().max().item()  # EOT = last non-zero
    assert ids[0, last].item() == 49407 and mask[0, last + 1:].sum().item() == 0
    assert mask[1].sum().item() >= 1                        # long text truncated but non-empty
    assert ids[1, 0].item() == 49406
    print("PASS test_openclip_tokenizer")


def test_laion_clip_full_and_peft():
    img = torch.randn(4, 3, 224, 224)
    tok = OpenClipTokenizer.from_pretrained(B16)
    enc = tok(TEXTS, padding=True, truncation=True, max_length=77, return_tensors="pt")

    for mode in ("full", "peft"):
        m = LaionCLIP(unfreeze=mode).train()
        total = sum(p.numel() for p in m.parameters())
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert trainable <= total
        if mode == "full":
            assert trainable == total, "full mode must train every parameter"
        else:
            assert trainable < total * 0.1, "peft mode must train a small fraction"
            assert not m.visual.conv1.weight.requires_grad
            assert not m.visual.proj.requires_grad
            assert any("lora_B" in n for n, _ in m.named_parameters())
        assert m.logit_scale.requires_grad, "logit_scale stays trainable in both modes"
        assert m.logit_scale.item() > 4.0, "the checkpoint's learned scale is kept"

        cls = m.encode_image(img)
        cls2, patches = m.encode_image(img, return_patches=True)
        txt = m.encode_text(enc)
        assert cls.shape == (4, 512) and cls2.shape == (4, 512)
        assert patches.shape == (4, 196, 512) and txt.shape == (4, 512)

        i = cls / cls.norm(dim=-1, keepdim=True)
        t = txt / txt.norm(dim=-1, keepdim=True)
        loss = m.logits(i, t).sum()
        assert torch.isfinite(loss)
        loss.backward()
        bad = [n for n, p in m.named_parameters()
               if p.requires_grad and n.endswith("lora_B.default.weight")
               and (p.grad is None or not p.grad.abs().any())]
        assert not bad, f"lora_B without grad: {bad[:5]}"

        pre_img = m.encode_image_pre()          # cached, (B, 768)
        pre_txt = m.encode_text_pre(enc)        # (B, 512) text width
        assert pre_img.shape == (4, 768) and pre_txt.shape == (4, 512)
        assert not pre_img.requires_grad and not pre_txt.requires_grad
    print("PASS test_laion_clip_full_and_peft")


def _png(w: int, h: int) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (w, h), (120, 60, 30)).save(b, format="PNG")
    return b.getvalue()


def test_trainer_step_e2e():
    """Full wiring on CPU: fake repo -> ShardIndex -> SampleBuilder -> collator ->
    CLIPLightningModule(common_step + backward), with the live laion groups
    (translated / cf paragraph / relational)."""
    from data import ClipCollator
    from main import CLIPLightningModule
    from shards import (CLIP_MEAN, CLIP_STD, SampleBuilder, SampleConfig, ShardIndex)

    DENSE = ("A red roof house has a swimming pool to the north. "
             "Several cars are parked along the road. The field is green.")
    CF = ("A green roof house lacks a swimming pool to the north. "
          "No cars are parked along the road. The field is brown.")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pd.DataFrame({"image_bytes": [_png(300, 200), _png(280, 220)],
                      "file_name": ["a.jpg", "b.jpg"]
                      }).to_parquet(root / "image-00.parquet", row_group_size=4)
        pd.DataFrame({
            "file_name": ["b.jpg", "a.jpg"],
            "summary": ["a blue surface", "a red roof house with a pool"],
            "dense_caption": [DENSE, DENSE],
            "key_elements": ["['road']", "['road']"],
            "cf_dense_caption": [CF, CF],
            "translated_col": ["eine blaue fla", "ein haus mit einem roten dach"],
        }).to_parquet(root / "caption-00.parquet")

        index = ShardIndex(str(root), precomputed=False, precomputed_text=False, verbose=False)
        assert len(index) == 2
        assert all(r.cf_dense_caption and r.translated for r in index.records)

        cfg = SampleConfig(image_resolution=224, patch_size=32, train=False,
                           img_mean=CLIP_MEAN, img_std=CLIP_STD,
                           use_dense=True, use_translated=True,
                           use_hard_negatives=False, use_keywords=False, use_masks=False)
        builder = SampleBuilder(index, cfg)
        s0, s1 = builder.build(0), builder.build(1)
        assert s0["translated"] and s0["cf_text"]
        # CLIP normalisation (not ImageNet): the solid fake image must map to
        # (pixel/255 - CLIP_MEAN) / CLIP_STD in every channel
        arr = (np.asarray(Image.new("RGB", (300, 200), (120, 60, 30)).resize((224, 224)), np.float32)
               / 255.0 - CLIP_MEAN) / CLIP_STD
        got = s0["image"][:, 0, 0]                       # (3,) CHW
        want = arr[0, 0, :]                               # solid colour, any pixel
        assert np.allclose(got, want, atol=1e-5), (got, want)

        tok = OpenClipTokenizer.from_pretrained(B16)
        coll = ClipCollator(tok, context_length=77, grid=7)
        for s in (s0, s1):  # AerialClipDataset.__getitem__ does this conversion
            s["image"] = torch.from_numpy(s["image"])
        batch = coll([s0, s1])
        for key in ("images", "global_tokens", "dense_tokens", "translated_tokens",
                    "translated_img", "cf_cap_tokens", "cf_cap_valid"):
            assert key in batch, f"missing {key}"
        assert batch["cf_cap_valid"].tolist() == [True, True]
        assert batch["translated_img"].tolist() == [0, 1]

        m = CLIPLightningModule(
            image_backend="laion", laion_clip_name=B16, laion_unfreeze="peft",
            embed_dim=512, context_length=77, loss_type="clip",
            use_mrl=False, mrl_dims=[64, 128],
            w_global=1.0, w_translated=1.0, w_translated_consistency=0.5,
            w_dense=1.0, w_dense_cap=1.0, w_dense_cap_cf=1.0,
            w_counter=1.0, w_threshold=1.0,
            w_uniform=0.0, w_silhouette=0.0, w_relational=1.0,
            use_masks=False, use_keywords=False, use_hard_negatives=False,
        )
        m.eval()
        total, losses = m.common_step(batch, 0)
        assert torch.isfinite(total), f"total loss not finite: {total}"
        for name in ("global", "translated", "translated_consistency", "dense_cap",
                     "dense_cap_cf", "dense", "dense_counter", "dense_threshold",
                     "relational"):
            assert name in losses, f"missing loss {name}; got {sorted(losses)}"
        assert torch.isfinite(sum(v for v in losses.values()))
        total.backward()
        n_grad = sum(1 for p in m.parameters() if p.requires_grad and p.grad is not None
                     and p.grad.abs().any())
        assert n_grad > 0
        print("PASS test_trainer_step_e2e  (losses:",
              ", ".join(f"{k}={v.item():.3f}" for k, v in sorted(losses.items())), ")")


def run_all():
    for fn in (test_build_model_parity, test_b32_shapes, test_openclip_tokenizer,
               test_laion_clip_full_and_peft, test_trainer_step_e2e):
        fn()
    print("ALL LAION TESTS PASSED")


if __name__ == "__main__":
    run_all()
