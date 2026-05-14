"""Apply a predicted control-point displacement field at arbitrary output resolution.

Mirrors the warp-application logic embedded in
`model/gumnet_non_linear_alignment.py::GumNetNonLinearAlignment.forward` (lines ~111-135),
but exposes the output size as an explicit argument so the same control points predicted
from a 192x192 input can be applied to a full-resolution (~1500x1500) image.

The control points live in normalized [-1, 1] coordinates relative to a regular grid,
so they are resolution-agnostic — only the bicubic upsample target size changes.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _base_grid(b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype),
        torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack([x, y], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)


def apply_warp_at_resolution(
    control_points: torch.Tensor,
    image: torch.Tensor,
    out_size: tuple[int, int] | None = None,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> torch.Tensor:
    """Warp `image` using `control_points`.

    Args:
        control_points: (B, 2, grid_size, grid_size) — predicted at network scale.
        image:          (B, C, H, W) at the target output resolution.
        out_size:       (H_out, W_out). Defaults to image's H, W.
        mode:           interpolation for `grid_sample`.
        padding_mode:   passed through to `grid_sample`.

    Returns:
        (B, C, H_out, W_out) warped image.
    """
    if image.ndim != 4:
        raise ValueError(f"image must be (B, C, H, W); got {tuple(image.shape)}")
    if control_points.ndim != 4 or control_points.shape[1] != 2:
        raise ValueError(
            f"control_points must be (B, 2, G, G); got {tuple(control_points.shape)}"
        )

    b = image.shape[0]
    h, w = out_size if out_size is not None else (image.shape[2], image.shape[3])
    flow = F.interpolate(control_points, size=(h, w), mode="bicubic", align_corners=True)
    flow = flow.permute(0, 2, 3, 1)
    base = _base_grid(b, h, w, image.device, flow.dtype)
    return F.grid_sample(
        image,
        base + flow,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=True,
    )
