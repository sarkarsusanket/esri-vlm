"""SFT stage 1 — training on the caption-14 dataset.

A self-contained entry point that reuses the ``src/`` CLIP machinery (model, losses,
datamodule) and adds one knob: ``data.sample_fraction``, which randomly samples that
fraction of the train split (fixed per run) and trains on it. See ``config.yaml``.

    cd /home/ssarkar/esri-vlm
    python sft-s1/train.py --data.sample_fraction=0.1
"""
