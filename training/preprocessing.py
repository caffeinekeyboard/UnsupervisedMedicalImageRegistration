"""Tensor-only preprocessing helpers used by training/dataset.py."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def square_pad(t: torch.Tensor, pad_value: float = 0.0) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Centre-pad a 2D tensor to its larger side.

    Args:
        t: (H, W) tensor.
        pad_value: fill value for padding.

    Returns:
        padded tensor of shape (S, S) where S = max(H, W), and the
        (top, bottom, left, right) pad amounts applied.
    """
    if t.ndim != 2:
        raise ValueError(f"square_pad expects a 2D tensor, got {tuple(t.shape)}")
    h, w = t.shape
    s = max(h, w)
    top = (s - h) // 2
    bottom = s - h - top
    left = (s - w) // 2
    right = s - w - left
    padded = F.pad(t.unsqueeze(0).unsqueeze(0), (left, right, top, bottom), value=pad_value)
    return padded[0, 0], (top, bottom, left, right)


def pad_channels_to_common_square(
    channel_tensors: list[torch.Tensor], pad_value: float = 0.0
) -> tuple[torch.Tensor, int]:
    """Pad a list of 2D channel tensors to a common square that fits the largest H and W
    seen across the list.

    Args:
        channel_tensors: list of (H_c, W_c) tensors — one per modality for the same slice.
            Within a slice index the channels may differ by a few pixels (verified on the
            actual data).
        pad_value: fill value.

    Returns:
        stacked tensor (C, S, S) and the chosen S.
    """
    max_h = max(t.shape[0] for t in channel_tensors)
    max_w = max(t.shape[1] for t in channel_tensors)
    s = max(max_h, max_w)
    out = []
    for t in channel_tensors:
        h, w = t.shape
        top = (s - h) // 2
        bottom = s - h - top
        left = (s - w) // 2
        right = s - w - left
        out.append(
            F.pad(t.unsqueeze(0).unsqueeze(0), (left, right, top, bottom), value=pad_value)[0, 0]
        )
    return torch.stack(out, dim=0), s


def normalize_intensity(
    t: torch.Tensor,
    mode: str,
    percentile: float = 99.5,
    num_labels: int | None = None,
) -> torch.Tensor:
    """Normalize a single 2D image to float32 in [0, 1].

    - `percentile`: divide by the per-image percentile and clip to [0, 1]. Robust against
      bright outliers in uint16 stains (max can saturate at 65535 even when the bulk of
      the signal sits much lower).
    - `label`: divide by (num_labels - 1). Treats the integer class map as an ordinal
      coordinate in [0, 1].
    """
    t = t.float()
    if mode == "percentile":
        flat = t.flatten()
        if flat.numel() == 0:
            return t
        # torch.quantile uses [0, 1] for q
        q = torch.quantile(flat, percentile / 100.0)
        if q <= 0:
            q = flat.max().clamp(min=1.0)
        return (t / q).clamp(0.0, 1.0)
    if mode == "label":
        if num_labels is None or num_labels < 2:
            raise ValueError("label normalization requires num_labels >= 2")
        return (t / float(num_labels - 1)).clamp(0.0, 1.0)
    raise ValueError(f"unknown normalize mode: {mode}")


def downsample(t: torch.Tensor, size: int, mode: str = "bilinear") -> torch.Tensor:
    """Resize a (C, H, W) tensor to (C, size, size).

    Uses bilinear by default; pass mode='nearest' for label-like channels that must
    preserve discrete values (though we normalize labels to floats upstream, so bilinear
    is generally fine after normalization).
    """
    if t.ndim != 3:
        raise ValueError(f"downsample expects (C, H, W), got {tuple(t.shape)}")
    align = False if mode in ("bilinear", "bicubic") else None
    kwargs = {"size": (size, size), "mode": mode}
    if align is not None:
        kwargs["align_corners"] = align
    return F.interpolate(t.unsqueeze(0), **kwargs)[0]
