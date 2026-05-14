"""Unified loss interface.

All wrappers expose `forward(warped, target, control_points) -> dict[str, Tensor]` so the
training loop is agnostic to which underlying loss is selected. The dict always contains
a `'total'` key (the scalar to call `.backward()` on) plus detached components for logging.

Per-channel weights from `cfg.loss.channel_weights` are applied here (outside the
underlying loss objects) by computing each pixelwise loss term per channel and taking a
weight-normalized sum.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model.losses.pearson_correlation_loss import PearsonCorrelationLoss
from model.losses.soft_dice_loss import SoftDiceLoss
from training.config import Config


def _smoothness(control_points: torch.Tensor) -> torch.Tensor:
    # Mirrors NonLinearAlignmentLoss.compute_grid_smoothness so we don't introduce a
    # cross-dependency between loss types — both compute the squared first difference
    # of the control point grid along x and y.
    dx = control_points[:, :, :, 1:] - control_points[:, :, :, :-1]
    dy = control_points[:, :, 1:, :] - control_points[:, :, :-1, :]
    return torch.mean(dx ** 2) + torch.mean(dy ** 2)


class UnifiedLoss(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.loss_type = cfg.loss.type
        self.lambda_reg = cfg.loss.lambda_reg
        self.composite = cfg.loss.composite

        weights = torch.tensor(cfg.loss.channel_weights, dtype=torch.float32)
        weights = weights / weights.sum().clamp(min=1e-12)
        self.register_buffer("channel_weights", weights)

        self._dice = SoftDiceLoss()
        self._pearson = PearsonCorrelationLoss()

    def _per_channel(self, fn, warped: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = warped.new_zeros(())
        for c in range(warped.shape[1]):
            total = total + self.channel_weights[c] * fn(
                warped[:, c : c + 1], target[:, c : c + 1]
            )
        return total

    def forward(
        self,
        warped: torch.Tensor,
        target: torch.Tensor,
        control_points: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        t = self.loss_type
        if t == "soft_dice":
            d = self._per_channel(self._dice, warped, target)
            return {"total": d, "dice": d.detach()}

        if t == "pearson":
            p = self._per_channel(self._pearson, warped, target)
            return {"total": p, "pearson": p.detach()}

        if t == "non_linear_alignment":
            d = self._per_channel(self._dice, warped, target)
            r = _smoothness(control_points)
            total = d + self.lambda_reg * r
            return {"total": total, "dice": d.detach(), "reg": r.detach()}

        if t == "composite":
            d = self._per_channel(self._dice, warped, target)
            p = self._per_channel(self._pearson, warped, target)
            r = _smoothness(control_points)
            total = (
                self.composite.dice_weight * d
                + self.composite.pearson_weight * p
                + self.composite.smoothness_weight * r
            )
            return {
                "total": total,
                "dice": d.detach(),
                "pearson": p.detach(),
                "reg": r.detach(),
            }

        raise ValueError(f"unknown loss type: {t}")


def build_loss(cfg: Config) -> UnifiedLoss:
    return UnifiedLoss(cfg)
