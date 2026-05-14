"""Slice stack loader. Builds a 4-channel tensor for each of the 44 neighbouring slices
and caches the network-resolution (192x192) form to disk for fast subsequent runs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
import torch

from training.config import Config
from training.preprocessing import (
    downsample,
    normalize_intensity,
    pad_channels_to_common_square,
)


class SliceStack:
    """Loads all slices for the configured subject and caches the preprocessed tensors.

    Cache contents:
        - network: (N, C, R, R) float32 in [0, 1]   where N = slice_end - slice_start + 1
        - originals: list of (C, S_i, S_i) tensors  (per-slice variable side length)
        - square_sizes: list of int                 (S_i for each slice)
        - slice_ids: list of int                    (the original S03..S46 indices)
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.slice_ids = list(range(cfg.data.slice_start, cfg.data.slice_end + 1))
        self.num_slices = len(self.slice_ids)
        self.num_channels = len(cfg.data.channels)
        self.R = cfg.preprocessing.network_resolution

        cache_path = Path(cfg.data.cache_path)
        if cache_path.exists():
            blob = torch.load(cache_path, weights_only=False)
            self.network_tensor: torch.Tensor = blob["network"]
            self.originals: list[torch.Tensor] = blob["originals"]
            self.square_sizes: list[int] = blob["square_sizes"]
            self._validate_cache()
        else:
            self._build_cache()
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "network": self.network_tensor,
                    "originals": self.originals,
                    "square_sizes": self.square_sizes,
                    "slice_ids": self.slice_ids,
                },
                cache_path,
            )

    def _validate_cache(self) -> None:
        if self.network_tensor.shape != (
            self.num_slices,
            self.num_channels,
            self.R,
            self.R,
        ):
            raise RuntimeError(
                "cached network tensor shape "
                f"{tuple(self.network_tensor.shape)} disagrees with config "
                f"(N={self.num_slices}, C={self.num_channels}, R={self.R}). "
                "Delete the cache file to rebuild."
            )

    def _read_one(self, channel_idx: int, slice_id: int) -> torch.Tensor:
        ch = self.cfg.data.channels[channel_idx]
        path = Path(self.cfg.data.root) / ch.dir / ch.pattern.format(slice_id)
        if not path.exists():
            raise FileNotFoundError(path)
        arr = tifffile.imread(str(path))
        t = torch.from_numpy(np.asarray(arr))
        if t.ndim != 2:
            raise ValueError(
                f"{path} has shape {tuple(t.shape)}; expected a 2D image"
            )
        return normalize_intensity(
            t,
            mode=ch.normalize,
            percentile=self.cfg.preprocessing.percentile_clip,
            num_labels=ch.num_labels,
        )

    def _build_cache(self) -> None:
        pad_value = self.cfg.preprocessing.pad_value
        network = torch.zeros(self.num_slices, self.num_channels, self.R, self.R, dtype=torch.float32)
        originals: list[torch.Tensor] = []
        square_sizes: list[int] = []
        for i, sid in enumerate(self.slice_ids):
            channel_tensors = [self._read_one(c, sid) for c in range(self.num_channels)]
            padded, s = pad_channels_to_common_square(channel_tensors, pad_value=pad_value)
            originals.append(padded)
            square_sizes.append(s)
            network[i] = downsample(padded, self.R, mode="bilinear")
        self.network_tensor = network
        self.originals = originals
        self.square_sizes = square_sizes

    # --- pair construction ----------------------------------------------------

    def _forward_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        templates = self.network_tensor[:-1]
        impressions = self.network_tensor[1:]
        return templates, impressions

    def _reverse_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        # S46 -> S03: template[i] = network[i+1], impression[i] = network[i]
        templates = self.network_tensor[1:]
        impressions = self.network_tensor[:-1]
        return templates, impressions

    def build_pair_batches(
        self, direction: str
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
        """Build (templates, impressions, pair_meta) tensors for one full epoch.

        pair_meta is a list of (template_slice_id, impression_slice_id) tuples in the
        same order as the batch dimension — used at save time to name TIFFs.

        Shape:
            unidirectional -> (43, C, R, R), (43, C, R, R)
            bidirectional  -> (86, C, R, R), (86, C, R, R)
                (first 43 are forward S_i -> S_{i+1}, next 43 are reverse S_{i+1} -> S_i)
        """
        if direction == "unidirectional":
            t, i = self._forward_pairs()
            meta = [
                (self.slice_ids[k], self.slice_ids[k + 1])
                for k in range(self.num_slices - 1)
            ]
            return t, i, meta
        if direction == "bidirectional":
            t_fwd, i_fwd = self._forward_pairs()
            t_rev, i_rev = self._reverse_pairs()
            t = torch.cat([t_fwd, t_rev], dim=0)
            i = torch.cat([i_fwd, i_rev], dim=0)
            meta_fwd = [
                (self.slice_ids[k], self.slice_ids[k + 1])
                for k in range(self.num_slices - 1)
            ]
            meta_rev = [
                (self.slice_ids[k + 1], self.slice_ids[k])
                for k in range(self.num_slices - 1)
            ]
            return t, i, meta_fwd + meta_rev
        raise ValueError(f"unknown pair_direction: {direction}")
