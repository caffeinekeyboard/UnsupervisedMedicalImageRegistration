"""Unified loss interface.

All wrappers expose `forward(warped, target, transform_params) -> dict[str, Tensor]`
so the training loop is agnostic to which underlying loss is selected. The dict always
contains a `'total'` key (the scalar to call `.backward()` on) plus detached components
for logging.

Per-channel weights from `cfg.loss.channel_weights` are applied here (outside the
underlying loss objects) by computing each pixelwise loss term per channel and taking
a weight-normalized sum.

`transform_params` is whichever tensor the chosen alignment head returns:
    - non_linear -> control-point grid, shape (B, 2, grid_size, grid_size)
    - rigid/affine -> 2x3 matrix, shape (B, 2, 3)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model.losses.pearson_correlation_loss import PearsonCorrelationLoss
from model.losses.soft_dice_loss import SoftDiceLoss
from training.config import Config


def _grid_smoothness(control_points: torch.Tensor) -> torch.Tensor:
    # Mirrors NonLinearAlignmentLoss.compute_grid_smoothness — squared first
    # difference of the control-point grid along x and y.
    dx = control_points[:, :, :, 1:] - control_points[:, :, :, :-1]
    dy = control_points[:, :, 1:, :] - control_points[:, :, :-1, :]
    return torch.mean(dx ** 2) + torch.mean(dy ** 2)


def _rigid_regularization(rigid_matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # rigid_matrix: (B, 2, 3) — [:, 0, 0] = cos(theta), [:, 0, 2] = tx, [:, 1, 2] = ty.
    cos_t = rigid_matrix[:, 0, 0]
    tx = rigid_matrix[:, 0, 2]
    ty = rigid_matrix[:, 1, 2]
    rot = torch.mean(1.0 - cos_t)
    trans = torch.mean(tx ** 2 + ty ** 2)
    return rot, trans


class UnifiedLoss(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.loss_type = cfg.loss.type
        self.lambda_reg = cfg.loss.lambda_reg
        # Rigid-specific knobs fall back to lambda_reg when not set explicitly.
        self.lambda_rot = (
            cfg.loss.lambda_rot if cfg.loss.lambda_rot is not None else cfg.loss.lambda_reg
        )
        self.lambda_trans = (
            cfg.loss.lambda_trans if cfg.loss.lambda_trans is not None else cfg.loss.lambda_reg
        )
        self.composite = cfg.loss.composite

        weights = torch.tensor(cfg.loss.channel_weights, dtype=torch.float32)
        weights = weights / weights.sum().clamp(min=1e-12)
        self.register_buffer("channel_weights", weights)

        # Identity matrix used for affine deviation regularization.
        identity = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.register_buffer("identity_matrix", identity)

        self._dice = SoftDiceLoss()
        self._pearson = PearsonCorrelationLoss()

    def _per_channel(self, fn, warped: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = warped.new_zeros(())
        for c in range(warped.shape[1]):
            total = total + self.channel_weights[c] * fn(
                warped[:, c : c + 1], target[:, c : c + 1]
            )
        return total

    def _affine_regularization(self, affine_matrix: torch.Tensor) -> torch.Tensor:
        deviation = affine_matrix - self.identity_matrix.unsqueeze(0)
        return torch.mean(deviation ** 2)

    def forward(
        self,
        warped: torch.Tensor,
        target: torch.Tensor,
        transform_params: torch.Tensor,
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
            r = _grid_smoothness(transform_params)
            total = d + self.lambda_reg * r
            return {"total": total, "dice": d.detach(), "reg": r.detach()}

        if t == "rigid_alignment":
            d = self._per_channel(self._dice, warped, target)
            rot, trans = _rigid_regularization(transform_params)
            total = d + self.lambda_rot * rot + self.lambda_trans * trans
            return {
                "total": total,
                "dice": d.detach(),
                "rot": rot.detach(),
                "trans": trans.detach(),
                # `reg` is logged as the sum for CSV-compat with the other heads.
                "reg": (rot + trans).detach(),
            }

        if t == "affine_alignment":
            d = self._per_channel(self._dice, warped, target)
            r = self._affine_regularization(transform_params)
            total = d + self.lambda_reg * r
            return {"total": total, "dice": d.detach(), "reg": r.detach()}

        if t == "composite":
            d = self._per_channel(self._dice, warped, target)
            p = self._per_channel(self._pearson, warped, target)
            r = _grid_smoothness(transform_params)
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
