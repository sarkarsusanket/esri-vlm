"""SFT stage 1 — train on caption-14, with a knob for the training-sample fraction.

    cd /home/ssarkar/esri-vlm
    python sft-s1/train.py                                # train on 100% of caption-14
    python sft-s1/train.py --data.sample_fraction=0.1     # train on 10% (random subset)
    python sft-s1/train.py --data.sample_fraction=0.5 --data.sample_seed=7

Thin wrapper over ``src/main.py``: it points the LightningCLI at ``sft-s1/config.yaml``
(which sets ``data.sample_fraction``) and reuses the exact same ``CLIPLightningModule`` +
``CLIPDataModule``. Every loss, callback and W&B hook is identical to the main training run;
the only new behaviour is the sampling knob in the datamodule.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import main as clip_main  # noqa: E402,F401  (its top-level imports run once; the __main__ block does not)


def _main() -> None:
    if torch.cuda.is_available() and torch.cuda.get_device_name(device=0) == "NVIDIA A100 80GB PCIe":
        torch.set_float32_matmul_precision("highest")
    else:
        torch.set_float32_matmul_precision("high")
    clip_main.cli_main(str(Path(__file__).resolve().parent / "config.yaml"))


if __name__ == "__main__":
    _main()
