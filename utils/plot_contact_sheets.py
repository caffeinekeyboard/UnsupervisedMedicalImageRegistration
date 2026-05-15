"""Build four registration-quality contact sheets for a training run.

For the latest warp epoch under <run>/warped/, produces a 4-panel comparison
across all neighbour pairs (S_i -> S_{i+1}):

    1. before_registration.png   - the original impression image, per pair
    2. after_registration.png    - the final warped impression, per pair
    3. overlay_before.png        - template (R) + original impression (G), per pair
    4. overlay_after.png         - template (R) + warped impression  (G), per pair

CLI:
    python utils/plot_contact_sheets.py --run outputs/affine_500
    python utils/plot_contact_sheets.py --run outputs/rigid_500 --channel Calretinin
    python utils/plot_contact_sheets.py --run outputs/non_linear_500 --channel all

Outputs are written to <run>/contact_sheets/<channel>/.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm


def _find_latest_warp_epoch(run_dir: Path, channel: str) -> tuple[int, Path]:
    """Locate the highest-numbered warped/epoch_*/<channel> directory."""
    warped_root = run_dir / "warped"
    if not warped_root.exists():
        raise FileNotFoundError(f"{warped_root} does not exist")
    candidates = []
    for d in warped_root.glob("epoch_*"):
        if (d / channel).exists():
            m = re.match(r"epoch_(\d+)", d.name)
            if m:
                candidates.append((int(m.group(1)), d))
    if not candidates:
        raise FileNotFoundError(
            f"no warped/epoch_*/{channel} found under {run_dir}"
        )
    return max(candidates, key=lambda x: x[0])


def _square_pad(img: np.ndarray, pad_value: float = 0.0) -> np.ndarray:
    """Centre-pad a 2D image to its larger side so it becomes square.

    Mirrors `training.preprocessing.square_pad` — used so the rectangular raw
    TIFFs (templates / impressions) end up in the same square frame as the
    warped outputs that train.py wrote (which were padded square before being
    warped). Without this, resizing a rectangle straight to a square thumbnail
    stretches it non-uniformly and a rigid warp looks like it's adding shear.
    """
    if img.ndim != 2:
        raise ValueError(f"expected 2D image, got shape {img.shape}")
    h, w = img.shape
    s = max(h, w)
    top = (s - h) // 2
    bottom = s - h - top
    left = (s - w) // 2
    right = s - w - left
    return np.pad(
        img,
        ((top, bottom), (left, right)),
        mode="constant",
        constant_values=pad_value,
    )


def _resize_to_thumb(img: np.ndarray, thumb: int) -> np.ndarray:
    """Square-pad first, then bilinear resize to (thumb, thumb).

    The pad keeps the aspect ratio of the original content, so all images on
    the contact sheet share the same square frame and stretching artifacts
    don't masquerade as registration errors.
    """
    img = _square_pad(img, pad_value=0.0)
    t = torch.from_numpy(img.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(thumb, thumb), mode="bilinear", align_corners=False)
    return t.squeeze().numpy()


def _normalize_uint8(img: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    """Robust normalize to [0, 255] uint8 using a percentile clip."""
    flat = img.flatten()
    if flat.size == 0:
        return np.zeros_like(img, dtype=np.uint8)
    q = np.percentile(flat, percentile)
    if q <= 0:
        q = max(float(img.max()), 1.0)
    return np.clip(img / q * 255.0, 0, 255).astype(np.uint8)


def _overlay_rg(red: np.ndarray, green: np.ndarray) -> np.ndarray:
    """Stack two single-channel images into an RGB image (R=red, G=green, B=0)."""
    r = _normalize_uint8(red)
    g = _normalize_uint8(green)
    return np.stack([r, g, np.zeros_like(r)], axis=-1)


def _build_contact_sheet(
    images: list[np.ndarray],
    labels: list[str],
    ncols: int,
    title: str,
    out_path: Path,
    rgb: bool = False,
) -> None:
    n = len(images)
    if n == 0:
        raise ValueError(f"no images to render for {out_path.name}")
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 1.6, nrows * 1.7), squeeze=False
    )
    for i, (img, lbl) in enumerate(zip(images, labels)):
        r, c = divmod(i, ncols)
        ax = axes[r][c]
        if rgb:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(lbl, fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    for i in range(n, nrows * ncols):
        r, c = divmod(i, ncols)
        axes[r][c].set_axis_off()
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _load_pair_set(
    run_dir: Path,
    cfg: dict,
    channel: str,
    thumb: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str], int]:
    """Load templates / impressions / warps for every consecutive pair.

    Returns (templates, impressions, warps, labels, epoch). Each list is
    parallel; entries are (thumb x thumb) float arrays.
    """
    data_root = Path(cfg["data"]["root"])
    channels = cfg["data"]["channels"]
    channel_names = [c["name"] for c in channels]
    if channel not in channel_names:
        raise ValueError(
            f"channel {channel!r} not in run channels {channel_names}"
        )
    channel_cfg = next(c for c in channels if c["name"] == channel)
    pattern = channel_cfg["pattern"]
    channel_dir = data_root / channel_cfg["dir"]

    slice_start = int(cfg["data"]["slice_start"])
    slice_end = int(cfg["data"]["slice_end"])

    epoch, warp_dir = _find_latest_warp_epoch(run_dir, channel)
    warp_channel_dir = warp_dir / channel

    templates, impressions, warps, labels = [], [], [], []
    missing = 0
    pairs = list(range(slice_start, slice_end))   # unidirectional: S_i -> S_{i+1}
    for i in tqdm(pairs, desc=f"loading {channel}", leave=False):
        t_id = i
        i_id = i + 1
        t_path = channel_dir / pattern.format(t_id)
        i_path = channel_dir / pattern.format(i_id)
        w_path = warp_channel_dir / f"S{i_id:02d}_to_S{t_id:02d}.tiff"
        if not (t_path.exists() and i_path.exists() and w_path.exists()):
            missing += 1
            continue
        t_img = np.asarray(tifffile.imread(str(t_path)))
        i_img = np.asarray(tifffile.imread(str(i_path)))
        w_img = np.asarray(tifffile.imread(str(w_path)))
        templates.append(_resize_to_thumb(t_img, thumb))
        impressions.append(_resize_to_thumb(i_img, thumb))
        warps.append(_resize_to_thumb(w_img, thumb))
        labels.append(f"S{i_id:02d}->S{t_id:02d}")

    if missing:
        print(f"[warn] {missing} pair(s) skipped — missing source TIFF(s)")
    return templates, impressions, warps, labels, epoch


def _render_run_channel(
    run_dir: Path,
    cfg: dict,
    channel: str,
    thumb: int,
    ncols: int,
) -> None:
    templates, impressions, warps, labels, epoch = _load_pair_set(
        run_dir, cfg, channel, thumb
    )
    if not templates:
        print(f"[skip] no pairs found for channel={channel}")
        return

    impressions_gray = [_normalize_uint8(x) for x in impressions]
    warps_gray = [_normalize_uint8(x) for x in warps]
    overlays_before = [_overlay_rg(t, i) for t, i in zip(templates, impressions)]
    overlays_after = [_overlay_rg(t, w) for t, w in zip(templates, warps)]

    out_dir = run_dir / "contact_sheets" / channel
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{run_dir.name} | {channel} | epoch {epoch}"
    _build_contact_sheet(
        impressions_gray,
        labels,
        ncols,
        f"{tag} — Before Registration (impression)",
        out_dir / "before_registration.png",
    )
    _build_contact_sheet(
        warps_gray,
        labels,
        ncols,
        f"{tag} — After Registration (warped impression)",
        out_dir / "after_registration.png",
    )
    _build_contact_sheet(
        overlays_before,
        labels,
        ncols,
        f"{tag} — Overlay Before: R=template, G=impression",
        out_dir / "overlay_before.png",
        rgb=True,
    )
    _build_contact_sheet(
        overlays_after,
        labels,
        ncols,
        f"{tag} — Overlay After: R=template, G=warped",
        out_dir / "overlay_after.png",
        rgb=True,
    )
    print(f"[done] {channel}: wrote 4 sheets to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build before/after/overlay contact sheets from a training run."
    )
    parser.add_argument(
        "--run",
        required=True,
        type=Path,
        help="run directory, e.g. outputs/affine_500",
    )
    parser.add_argument(
        "--channel",
        type=str,
        default=None,
        help="channel name (default: first channel in the run config). "
        "Pass 'all' to render every channel.",
    )
    parser.add_argument(
        "--thumb",
        type=int,
        default=256,
        help="thumbnail size per pair in the grid (default 256)",
    )
    parser.add_argument(
        "--ncols",
        type=int,
        default=8,
        help="number of columns in the contact-sheet grid (default 8)",
    )
    args = parser.parse_args()

    cfg_path = args.run / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"{cfg_path} not found — pass a run directory that contains config.yaml"
        )
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    channel_names = [c["name"] for c in cfg["data"]["channels"]]
    if args.channel == "all":
        targets = channel_names
    elif args.channel is None:
        targets = [channel_names[0]]
    else:
        targets = [args.channel]

    for channel in targets:
        _render_run_channel(args.run, cfg, channel, args.thumb, args.ncols)


if __name__ == "__main__":
    main()
