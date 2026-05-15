"""Training entry point.

CLI:
    python -m training.train --config configs/default.yaml
    python -m training.train --config configs/default.yaml --override training.epochs=10

Run from the repo root so absolute imports (`model.…`, `training.…`) resolve.
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

import numpy as np
import tifffile
import torch
import yaml
from tqdm import tqdm

from training.config import Config, load_config
from training.dataset import SliceStack
from training.loss_factory import build_loss
from training.model_factory import build_model
from training.warp import apply_transform_at_resolution


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_optimizer(model: torch.nn.Module, cfg: Config) -> torch.optim.Optimizer:
    if cfg.training.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
    if cfg.training.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.training.learning_rate,
            momentum=0.9,
            weight_decay=cfg.training.weight_decay,
        )
    raise ValueError(cfg.training.optimizer)


def _build_scheduler(optimizer: torch.optim.Optimizer, cfg: Config):
    """Build the LR scheduler. Returns None when scheduler.type == 'none'."""
    sched_cfg = cfg.scheduler
    if sched_cfg.type == "none":
        return None
    if sched_cfg.type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=sched_cfg.factor,
            patience=sched_cfg.patience,
            threshold=sched_cfg.threshold,
            threshold_mode="rel",
            cooldown=sched_cfg.cooldown,
            min_lr=sched_cfg.min_lr,
        )
    raise ValueError(f"unknown scheduler type: {sched_cfg.type}")


def _current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def _write_config_snapshot(cfg_path: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg_path, dst)


def _open_csv_logger(path: Path, fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    f = open(path, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if new:
        writer.writeheader()
    return f, writer


def _forward_and_loss(
    model, loss_fn, templates_chunk, impressions_chunk
) -> tuple[torch.Tensor, dict, torch.Tensor]:
    warped, transform_params = model(templates_chunk, impressions_chunk)
    out = loss_fn(warped, templates_chunk, transform_params)
    return out["total"], out, transform_params


def _epoch_step(
    model,
    loss_fn,
    optimizer,
    templates: torch.Tensor,
    impressions: torch.Tensor,
    pair_batch_size: int | None,
) -> dict[str, float]:
    """One optimizer.step() — accumulates gradients across chunks if needed.

    Returns a dict of average-over-pairs loss components for logging.
    """
    n = templates.shape[0]
    optimizer.zero_grad()

    if pair_batch_size is None or pair_batch_size >= n:
        total, out, _ = _forward_and_loss(model, loss_fn, templates, impressions)
        total.backward()
        optimizer.step()
        return {k: float(v.item()) for k, v in out.items()}

    # Gradient accumulation: scale per-chunk loss by (chunk_size / n) so the summed
    # gradient matches the full-batch case. Logged scalars are weighted averages over
    # the same fraction so they match too.
    accum: dict[str, float] = {}
    for start in range(0, n, pair_batch_size):
        end = min(start + pair_batch_size, n)
        chunk_t = templates[start:end]
        chunk_i = impressions[start:end]
        total, out, _ = _forward_and_loss(model, loss_fn, chunk_t, chunk_i)
        scale = (end - start) / n
        (total * scale).backward()
        for k, v in out.items():
            accum[k] = accum.get(k, 0.0) + float(v.item()) * scale
    optimizer.step()
    return accum


@torch.no_grad()
def _save_full_resolution_warps(
    model,
    dataset: SliceStack,
    cfg: Config,
    epoch: int,
    out_root: Path,
) -> None:
    """Predict the warp at network scale, then apply it to the original-resolution
    impression for each pair in unidirectional order, and save per-channel TIFFs.

    Dispatches between control-point and affine warps automatically based on the
    shape of the alignment head's output.
    """
    model.eval()
    device = next(model.parameters()).device

    # Predict all transforms in one forward pass (matches training behaviour).
    templates, impressions, meta = dataset.build_pair_batches("unidirectional")
    templates = templates.to(device)
    impressions = impressions.to(device)
    _, transform_params_all = model(templates, impressions)
    transform_params_all = transform_params_all.cpu()

    for idx, (t_id, i_id) in enumerate(tqdm(
        meta, desc=f"warp full-res epoch {epoch}", leave=False
    )):
        impression_orig = dataset.originals[idx + 1].unsqueeze(0)  # (1, C, S, S)
        s = dataset.square_sizes[idx + 1]
        params = transform_params_all[idx : idx + 1]
        warped = apply_transform_at_resolution(params, impression_orig, out_size=(s, s))
        warped_np = warped[0].numpy()
        for c, ch in enumerate(cfg.data.channels):
            ch_dir = out_root / ch.name
            ch_dir.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(
                str(ch_dir / f"S{i_id:02d}_to_S{t_id:02d}.tiff"),
                warped_np[c].astype(np.float32),
            )

    model.train()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GumNet for neighbour-pairwise registration")
    parser.add_argument("--config", required=True, help="path to a YAML config")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="dotted overrides, e.g. training.epochs=10 model.variant=gumnet_mp",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path, args.override)

    _set_seed(cfg.training.seed)

    out_root = Path(cfg.logging.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    _write_config_snapshot(cfg_path, out_root / "config.yaml")
    # Also dump the effective (post-override) config for traceability.
    with open(out_root / "effective_config.yaml", "w") as f:
        yaml.safe_dump(_config_to_dict(cfg), f, sort_keys=False)

    device = torch.device(cfg.training.device if torch.cuda.is_available() or cfg.training.device == "cpu" else "cpu")
    if cfg.training.device == "cuda" and not torch.cuda.is_available():
        print("[warn] cuda requested but unavailable; falling back to cpu")

    dataset = SliceStack(cfg)
    templates_cpu, impressions_cpu, _ = dataset.build_pair_batches(cfg.training.pair_direction)
    templates = templates_cpu.to(device)
    impressions = impressions_cpu.to(device)
    print(
        f"[data] {dataset.num_slices} slices, {len(dataset.cfg.data.channels)} channels, "
        f"{templates.shape[0]} pairs per epoch ({cfg.training.pair_direction})"
    )

    model = build_model(cfg).to(device)
    loss_fn = build_loss(cfg).to(device)
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    log_fieldnames = ["epoch", "lr", "total", "dice", "pearson", "reg", "rot", "trans"]
    log_path = out_root / "logs" / "training_log.csv"
    log_file, writer = _open_csv_logger(log_path, log_fieldnames)

    model.train()
    try:
        for epoch in tqdm(range(1, cfg.training.epochs + 1), desc="epoch"):
            # LR used FOR this epoch's gradient step (captured before any scheduler step).
            current_lr = _current_lr(optimizer)

            losses = _epoch_step(
                model, loss_fn, optimizer, templates, impressions, cfg.training.pair_batch_size
            )

            if epoch % cfg.logging.log_every == 0:
                row = {k: "" for k in log_fieldnames}
                row["epoch"] = epoch
                row["lr"] = f"{current_lr:.3e}"
                for k, v in losses.items():
                    if k in row:
                        row[k] = f"{v:.6f}"
                writer.writerow(row)
                log_file.flush()
                tqdm.write(
                    f"epoch {epoch:4d} | lr={current_lr:.2e} | "
                    + " ".join(f"{k}={v:.4f}" for k, v in losses.items())
                )

            if cfg.logging.checkpoint_every and epoch % cfg.logging.checkpoint_every == 0:
                ckpt_dir = out_root / "checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_state = {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                }
                if scheduler is not None:
                    ckpt_state["scheduler"] = scheduler.state_dict()
                torch.save(ckpt_state, ckpt_dir / f"epoch_{epoch:04d}.pt")

            if (
                cfg.logging.save_warped_full_res_every
                and epoch % cfg.logging.save_warped_full_res_every == 0
            ):
                _save_full_resolution_warps(
                    model,
                    dataset,
                    cfg,
                    epoch,
                    out_root / "warped" / f"epoch_{epoch:04d}",
                )

            if scheduler is not None:
                scheduler.step(losses["total"])
                new_lr = _current_lr(optimizer)
                if new_lr < current_lr:
                    tqdm.write(
                        f"[scheduler] LR reduced at epoch {epoch}: "
                        f"{current_lr:.2e} -> {new_lr:.2e}"
                    )
    finally:
        log_file.close()


def _config_to_dict(cfg: Config) -> dict:
    """Best-effort YAML-friendly dump (avoids importing dataclasses.asdict's recursive
    surprises with our nested dataclasses)."""
    return {
        "model": vars(cfg.model),
        "data": {
            "root": cfg.data.root,
            "channels": [vars(c) for c in cfg.data.channels],
            "slice_start": cfg.data.slice_start,
            "slice_end": cfg.data.slice_end,
            "cache_path": cfg.data.cache_path,
        },
        "preprocessing": vars(cfg.preprocessing),
        "loss": {
            "type": cfg.loss.type,
            "lambda_reg": cfg.loss.lambda_reg,
            "lambda_rot": cfg.loss.lambda_rot,
            "lambda_trans": cfg.loss.lambda_trans,
            "channel_weights": cfg.loss.channel_weights,
            "composite": vars(cfg.loss.composite),
        },
        "training": vars(cfg.training),
        "scheduler": vars(cfg.scheduler),
        "logging": vars(cfg.logging),
    }


if __name__ == "__main__":
    main()
