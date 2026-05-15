from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class ChannelCfg:
    name: str
    dir: str
    pattern: str
    normalize: str
    num_labels: Optional[int] = None


@dataclass
class ModelCfg:
    variant: str = "gumnet"
    in_channels: int = 4
    grid_size: int = 4
    alignment: str = "non_linear"   # non_linear | rigid | affine


@dataclass
class DataCfg:
    root: str
    channels: list[ChannelCfg]
    slice_start: int = 3
    slice_end: int = 46
    cache_path: str = "data/.cache/sub_I45_brocas_192.pt"


@dataclass
class PreprocessingCfg:
    network_resolution: int = 192
    pad_value: float = 0.0
    percentile_clip: float = 99.5


@dataclass
class CompositeWeightsCfg:
    dice_weight: float = 1.0
    pearson_weight: float = 0.5
    smoothness_weight: float = 0.1


@dataclass
class LossCfg:
    type: str = "non_linear_alignment"
    lambda_reg: float = 0.1
    # Rigid-specific knobs (used only when loss.type == 'rigid_alignment'). They default
    # to lambda_reg if left at None so single-knob tuning keeps working.
    lambda_rot: Optional[float] = None
    lambda_trans: Optional[float] = None
    channel_weights: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    composite: CompositeWeightsCfg = field(default_factory=CompositeWeightsCfg)


@dataclass
class TrainingCfg:
    epochs: int = 200
    optimizer: str = "adam"
    learning_rate: float = 1.0e-4
    weight_decay: float = 0.0
    pair_direction: str = "unidirectional"
    pair_batch_size: Optional[int] = None
    device: str = "cuda"
    seed: int = 42


@dataclass
class SchedulerCfg:
    type: str = "plateau"        # plateau | none
    factor: float = 0.5          # multiply LR by this when triggered
    patience: int = 20           # epochs of no improvement before reducing
    min_lr: float = 1.0e-7       # floor; scheduler won't go below this
    threshold: float = 1.0e-4    # relative improvement threshold ("rel" mode)
    cooldown: int = 0            # epochs to wait after a reduction before resuming tracking


@dataclass
class LoggingCfg:
    output_dir: str = "outputs/run_001"
    log_every: int = 1
    checkpoint_every: int = 25
    save_warped_full_res_every: int = 50


@dataclass
class Config:
    model: ModelCfg
    data: DataCfg
    preprocessing: PreprocessingCfg
    loss: LossCfg
    training: TrainingCfg
    scheduler: SchedulerCfg
    logging: LoggingCfg


_VALID_VARIANTS = {"gumnet", "gumnet_mp", "gumnet_ap"}
_VALID_ALIGNMENTS = {"non_linear", "rigid", "affine"}
_VALID_LOSSES = {
    "non_linear_alignment",
    "rigid_alignment",
    "affine_alignment",
    "soft_dice",
    "pearson",
    "composite",
}
# Which alignment heads each loss is meaningful for. Soft-dice and pearson are
# transform-agnostic (they only inspect warped vs target) so they work with any head.
# Alignment-specific losses must be paired with their matching head.
_LOSS_TO_ALIGNMENTS: dict[str, set[str]] = {
    "non_linear_alignment": {"non_linear"},
    "rigid_alignment": {"rigid"},
    "affine_alignment": {"affine"},
    "composite": {"non_linear"},   # composite uses grid-smoothness — non-linear only
    "soft_dice": {"non_linear", "rigid", "affine"},
    "pearson": {"non_linear", "rigid", "affine"},
}
_VALID_DIRECTIONS = {"unidirectional", "bidirectional"}
_VALID_OPTIMIZERS = {"adam", "sgd"}
_VALID_NORMALIZE = {"percentile", "label"}
_VALID_SCHEDULERS = {"plateau", "none"}


def _coerce(value: str):
    low = value.lower()
    if low in {"null", "none", "~"}:
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _set_nested(obj: dict, dotted_key: str, value):
    parts = dotted_key.split(".")
    cur = obj
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def apply_overrides(raw: dict, overrides: list[str]) -> dict:
    """Apply `key.path=value` strings to a nested dict in place. Returns the dict."""
    for entry in overrides:
        if "=" not in entry:
            raise ValueError(f"override '{entry}' must be in 'dotted.key=value' form")
        key, value = entry.split("=", 1)
        _set_nested(raw, key.strip(), _coerce(value.strip()))
    return raw


def _build_config(raw: dict) -> Config:
    model = ModelCfg(**raw.get("model", {}))
    data_raw = dict(raw.get("data", {}))
    channels_raw = data_raw.pop("channels", [])
    channels = [ChannelCfg(**c) for c in channels_raw]
    data = DataCfg(channels=channels, **data_raw)
    preprocessing = PreprocessingCfg(**raw.get("preprocessing", {}))

    loss_raw = dict(raw.get("loss", {}))
    composite_raw = loss_raw.pop("composite", {})
    composite = CompositeWeightsCfg(**composite_raw)
    loss = LossCfg(composite=composite, **loss_raw)

    training = TrainingCfg(**raw.get("training", {}))
    scheduler = SchedulerCfg(**raw.get("scheduler", {}))
    logging = LoggingCfg(**raw.get("logging", {}))

    cfg = Config(
        model=model,
        data=data,
        preprocessing=preprocessing,
        loss=loss,
        training=training,
        scheduler=scheduler,
        logging=logging,
    )
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    if cfg.model.variant not in _VALID_VARIANTS:
        raise ValueError(f"model.variant must be one of {sorted(_VALID_VARIANTS)}")
    if cfg.model.alignment not in _VALID_ALIGNMENTS:
        raise ValueError(
            f"model.alignment must be one of {sorted(_VALID_ALIGNMENTS)}"
        )
    if cfg.loss.type not in _VALID_LOSSES:
        raise ValueError(f"loss.type must be one of {sorted(_VALID_LOSSES)}")
    allowed_alignments = _LOSS_TO_ALIGNMENTS[cfg.loss.type]
    if cfg.model.alignment not in allowed_alignments:
        raise ValueError(
            f"loss.type={cfg.loss.type!r} is only compatible with alignment(s) "
            f"{sorted(allowed_alignments)}, but model.alignment={cfg.model.alignment!r}"
        )
    if cfg.training.pair_direction not in _VALID_DIRECTIONS:
        raise ValueError(
            f"training.pair_direction must be one of {sorted(_VALID_DIRECTIONS)}"
        )
    if cfg.training.optimizer not in _VALID_OPTIMIZERS:
        raise ValueError(
            f"training.optimizer must be one of {sorted(_VALID_OPTIMIZERS)}"
        )
    if cfg.scheduler.type not in _VALID_SCHEDULERS:
        raise ValueError(
            f"scheduler.type must be one of {sorted(_VALID_SCHEDULERS)}"
        )

    expected_channels = cfg.model.in_channels
    if len(cfg.data.channels) != expected_channels:
        raise ValueError(
            f"model.in_channels={expected_channels} but data.channels has "
            f"{len(cfg.data.channels)} entries — they must agree"
        )
    if len(cfg.loss.channel_weights) != expected_channels:
        raise ValueError(
            f"loss.channel_weights must have {expected_channels} entries "
            f"(got {len(cfg.loss.channel_weights)})"
        )

    for ch in cfg.data.channels:
        if ch.normalize not in _VALID_NORMALIZE:
            raise ValueError(
                f"channel {ch.name}: normalize must be one of {sorted(_VALID_NORMALIZE)}"
            )
        if ch.normalize == "label" and ch.num_labels is None:
            raise ValueError(
                f"channel {ch.name}: num_labels is required when normalize='label'"
            )

    if cfg.data.slice_end < cfg.data.slice_start:
        raise ValueError("data.slice_end must be >= data.slice_start")


def load_config(yaml_path: str | Path, overrides: Optional[list[str]] = None) -> Config:
    with open(yaml_path) as f:
        raw = yaml.safe_load(f)
    if overrides:
        apply_overrides(raw, overrides)
    return _build_config(raw)
