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


def apply_affine_at_resolution(
    affine_matrix: torch.Tensor,
    image: torch.Tensor,
    out_size: tuple[int, int] | None = None,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> torch.Tensor:
    """Apply a 2x3 affine (or rigid) matrix at arbitrary output resolution.

    Mirrors the `F.affine_grid` + `F.grid_sample` chain used inside
    `GumNetRigidAlignment` and `GumNetSpatialAlignment`. Because affine matrices live
    in normalized [-1, 1] coordinates they are resolution-agnostic, so the same matrix
    predicted from the 192x192 input can be applied directly to a full-resolution
    impression — only the target H/W of the sampled grid changes.

    Args:
        affine_matrix: (B, 2, 3) — rigid or affine matrix from the alignment head.
        image:         (B, C, H, W) at the target output resolution.
        out_size:      (H_out, W_out). Defaults to image's H, W.
        mode:          interpolation for `grid_sample`.
        padding_mode:  passed through to `grid_sample`.

    Returns:
        (B, C, H_out, W_out) warped image.
    """
    if image.ndim != 4:
        raise ValueError(f"image must be (B, C, H, W); got {tuple(image.shape)}")
    if affine_matrix.ndim != 3 or affine_matrix.shape[1:] != (2, 3):
        raise ValueError(
            f"affine_matrix must be (B, 2, 3); got {tuple(affine_matrix.shape)}"
        )

    b, c = image.shape[0], image.shape[1]
    h, w = out_size if out_size is not None else (image.shape[2], image.shape[3])
    grid = F.affine_grid(affine_matrix, (b, c, h, w), align_corners=False)
    return F.grid_sample(
        image,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=False,
    )


def apply_transform_at_resolution(
    transform_params: torch.Tensor,
    image: torch.Tensor,
    out_size: tuple[int, int] | None = None,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> torch.Tensor:
    """Dispatcher that picks the right warp function based on tensor shape.

    - (B, 2, G, G) -> `apply_warp_at_resolution`     (non-linear control points)
    - (B, 2, 3)    -> `apply_affine_at_resolution`   (rigid / affine matrix)
    """
    if transform_params.ndim == 4 and transform_params.shape[1] == 2:
        return apply_warp_at_resolution(
            transform_params, image, out_size=out_size, mode=mode, padding_mode=padding_mode
        )
    if transform_params.ndim == 3 and transform_params.shape[1:] == (2, 3):
        return apply_affine_at_resolution(
            transform_params, image, out_size=out_size, mode=mode, padding_mode=padding_mode
        )
    raise ValueError(
        "transform_params must be either (B, 2, G, G) control points or (B, 2, 3) "
        f"affine matrix; got shape {tuple(transform_params.shape)}"
    )
