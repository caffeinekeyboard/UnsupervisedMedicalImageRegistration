"""Model factory mapping config.model.variant to one of the three GumNet variants.

Both `model.variant` (which feature extractor) and `model.alignment` (which
spatial-alignment head) are forwarded into the chosen GumNet constructor.
"""
from __future__ import annotations

import torch.nn as nn

from training.config import Config


def build_model(cfg: Config) -> nn.Module:
    variant = cfg.model.variant
    if variant == "gumnet":
        from model.gumnet import GumNet
    elif variant == "gumnet_mp":
        from model.alternate.gumnet_mp import GumNet
    elif variant == "gumnet_ap":
        from model.alternate.gumnet_ap import GumNet
    else:
        raise ValueError(f"unknown model variant: {variant}")
    return GumNet(
        in_channels=cfg.model.in_channels,
        grid_size=cfg.model.grid_size,
        alignment=cfg.model.alignment,
    )
