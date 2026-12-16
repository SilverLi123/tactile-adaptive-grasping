"""Behavior-cloning training loop, checkpointing, and offline evaluation utilities."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from tactile_grasping.data import (
    TactileGraspDataset,
    compute_action_stats,
    compute_force_stats,
    compute_sample_weights,
)
from tactile_grasping.models import PolicyConfig, TactileGraspPolicy

LossType = Literal["smooth_l1", "mse"]


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for behavior-cloning training and evaluation."""

    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    loss_type: LossType = "smooth_l1"
    use_weighted_sampler: bool = True
    active_threshold: float = 0.001
    active_weight: float = 3.0
    grad_clip_norm: float = 1.0
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    use_amp: bool = True
    use_tactile_aug: bool = False

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.lr <= 0.0:
            raise ValueError("lr must be > 0")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0")
        if self.loss_type not in ("smooth_l1", "mse"):
            raise ValueError(f"Unsupported loss_type '{self.loss_type}'")
        if self.active_threshold < 0.0:
            raise ValueError("active_threshold must be >= 0")
        if self.active_weight <= 0.0:
            raise ValueError("active_weight must be > 0")
        if self.grad_clip_norm < 0.0:
            raise ValueError("grad_clip_norm must be >= 0")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")


@dataclass(frozen=True)
class EvalMetrics:
    """Offline evaluation metrics on physical-scale and normalized action deltas."""

    loss: float
    mae_step1: float
    mae_all: float
    active_mae: float
    active_sign_acc: float
    num_samples: int
    num_active_samples: int


@dataclass(frozen=True)
class TrainResult:
    """Summary returned after a complete training run."""

    output_dir: Path
    best_checkpoint: Path
    best_epoch: int
    best_val_metrics: EvalMetrics
    zero_baseline_metrics: EvalMetrics
    history: list[dict[str, float]]


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' to a concrete torch.device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_loss_fn(loss_type: LossType) -> nn.Module:
    if loss_type == "smooth_l1":
        return nn.SmoothL1Loss()
    return nn.MSELoss()


def prepare_tactile_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
    use_diff: bool = True,
) -> torch.Tensor:
    """Prepare a (B, H, 6, h, w) float32 tactile tensor on the target device.

    Supports both pre-normalized ``batch["tactile"]`` and raw uint8 tensors
    (``tactile_left``, ``tactile_right``, ``ref_left``, ``ref_right``) for fast
    GPU-side difference calculation and channel permutation.
    """
    if "tactile" in batch:
        return batch["tactile"].to(device, non_blocking=True)

    left = batch["tactile_left"].to(device, non_blocking=True).float()
    right = batch["tactile_right"].to(device, non_blocking=True).float()
    if use_diff:
        ref_l = batch["ref_left"].to(device, non_blocking=True).float().unsqueeze(1)
        ref_r = batch["ref_right"].to(device, non_blocking=True).float().unsqueeze(1)
        left = (left - ref_l) / 255.0
        right = (right - ref_r) / 255.0
    else:
        left = left / 255.0
        right = right / 255.0

    return torch.cat([left, right], dim=-1).permute(0, 1, 4, 2, 3).contiguous()


def augment_tactile_batch(
    tactile: torch.Tensor,
    use_diff: bool = True,
    gain_jitter: float = 0.15,
    bias_jitter: float = 0.02,
    noise_std: float = 0.015,
    max_shift: int = 4,
) -> torch.Tensor:
    """Apply lightweight, temporally-consistent GPU augmentation to tactile batches (B, H, C, h, w).

    Applies identical contrast/bias/shift across all H history frames of each sample to simulate
    cross-episode lighting, reference-frame drift, and minor sensor alignment variations without
    introducing artificial frame-to-frame flicker.
    """
    bsz, _, channels, height, width = tactile.shape
    device = tactile.device
    dtype = tactile.dtype
    out = tactile

    if gain_jitter > 0.0:
        scale = 1.0 + (torch.rand((bsz, 1, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * gain_jitter
        out = out * scale

    if bias_jitter > 0.0:
        bias = (torch.rand((bsz, 1, channels, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * bias_jitter
        out = out + bias

    if max_shift > 0 and height > 2 * max_shift and width > 2 * max_shift:
        dy = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
        dx = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
        if dy != 0 or dx != 0:
            out = torch.roll(out, shifts=(dy, dx), dims=(-2, -1))

    if noise_std > 0.0:
        out = out + torch.randn_like(out) * noise_std

    low = -1.0 if use_diff else 0.0
    return torch.clamp(out, min=low, max=1.0)


def compute_metrics_from_arrays(
    preds: np.ndarray,
    targets: np.ndarray,
    norm_loss: float,
    active_threshold: float,
) -> EvalMetrics:
    """Compute physical-scale MAE, active-frame MAE, and direction accuracy."""
    abs_err = np.abs(preds - targets)
    mae_step1 = float(np.mean(abs_err[:, 0]))
    mae_all = float(np.mean(abs_err))

    active_mask = np.max(np.abs(targets), axis=1) >= active_threshold
    num_active = int(np.sum(active_mask))
    if num_active > 0:
        active_mae = float(np.mean(abs_err[active_mask]))
        # Evaluate closing vs opening sign accuracy on cumulative horizon delta
        cum_target = targets[active_mask, -1]
        cum_pred = preds[active_mask, -1]
        non_zero = np.abs(cum_target) >= active_threshold
        if np.any(non_zero):
            sign_acc = float(np.mean(np.sign(cum_pred[non_zero]) == np.sign(cum_target[non_zero])))
        else:
            sign_acc = 0.0
    else:
        active_mae = 0.0
        sign_acc = 0.0

    return EvalMetrics(
        loss=float(norm_loss),
        mae_step1=mae_step1,
        mae_all=mae_all,
        active_mae=active_mae,
        active_sign_acc=sign_acc,
        num_samples=int(len(targets)),
        num_active_samples=num_active,
    )


def evaluate_zero_baseline(
    dataset: TactileGraspDataset,
    active_threshold: float = 0.001,
) -> EvalMetrics:
    """Evaluate a trivial always-predict-zero baseline on the given dataset."""
    targets = dataset.get_all_target_deltas()
    if len(targets) == 0:
        raise ValueError("Cannot evaluate zero baseline on an empty dataset.")
    preds = np.zeros_like(targets, dtype=np.float32)
    return compute_metrics_from_arrays(
        preds=preds,
        targets=targets,
        norm_loss=float("nan"),
        active_threshold=active_threshold,
    )


@torch.no_grad()
def evaluate_policy(
    policy: TactileGraspPolicy,
    dataset: TactileGraspDataset,
    device: torch.device,
    batch_size: int = 64,
    loss_type: LossType = "smooth_l1",
    active_threshold: float = 0.001,
    num_workers: int = 0,
    return_predictions: bool = False,
    show_progress: bool = False,
    progress_desc: str = "Evaluating",
    use_amp: bool = True,
) -> EvalMetrics | tuple[EvalMetrics, np.ndarray, np.ndarray]:
    """Run deterministic evaluation of a policy on a TactileGraspDataset."""
    if len(dataset) == 0:
        raise ValueError("Cannot evaluate policy on an empty dataset.")

    was_training = policy.training
    policy.eval()
    loss_fn = _build_loss_fn(loss_type)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    total_loss = 0.0
    total_count = 0
    pred_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []

    use_tactile = policy.config.uses_tactile_images
    use_force = policy.config.uses_force
    amp_enabled = use_amp and device.type == "cuda"

    eval_iter = (
        tqdm(loader, desc=progress_desc, unit="batch", leave=False, dynamic_ncols=True)
        if show_progress
        else loader
    )
    for batch in eval_iter:
        tactile = (
            prepare_tactile_batch(batch, device, use_diff=dataset.use_diff)
            if use_tactile
            else None
        )
        force = batch["force"].to(device, non_blocking=True) if use_force else None
        gripper_pos = batch["gripper_pos"].to(device, non_blocking=True)
        target_delta = batch["target_delta"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            pred_norm = policy(tactile, gripper_pos, force=force)
            target_norm = policy.normalize_action(target_delta)
            loss = loss_fn(pred_norm, target_norm)

        bs = len(target_delta)
        total_loss += float(loss.item()) * bs
        total_count += bs

        pred_phys = policy.denormalize_action(pred_norm.float())
        pred_chunks.append(pred_phys.cpu().numpy())
        target_chunks.append(target_delta.cpu().numpy())

    if was_training:
        policy.train()

    preds_all = np.concatenate(pred_chunks, axis=0)
    targets_all = np.concatenate(target_chunks, axis=0)
    metrics = compute_metrics_from_arrays(
        preds=preds_all,
        targets=targets_all,
        norm_loss=total_loss / max(total_count, 1),
        active_threshold=active_threshold,
    )
    if return_predictions:
        return metrics, preds_all, targets_all
    return metrics


def save_checkpoint(
    path: str | Path,
    policy: TactileGraspPolicy,
    train_config: TrainConfig,
    epoch: int,
    val_metrics: EvalMetrics,
) -> Path:
    """Save policy weights (including action stats buffers) and metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy_config": asdict(policy.config),
        "train_config": asdict(train_config),
        "epoch": int(epoch),
        "val_metrics": asdict(val_metrics),
        "state_dict": policy.state_dict(),
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[TactileGraspPolicy, dict[str, Any]]:
    """Restore a TactileGraspPolicy and checkpoint metadata from disk."""
    torch_device = resolve_device(device) if isinstance(device, str) else device
    payload = torch.load(Path(path), map_location=torch_device, weights_only=True)
    policy_cfg = PolicyConfig(**payload["policy_config"])
    policy = TactileGraspPolicy(policy_cfg).to(torch_device)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, payload


def train_policy(
    train_dataset: TactileGraspDataset,
    val_dataset: TactileGraspDataset,
    policy_config: PolicyConfig,
    train_config: TrainConfig,
    output_dir: str | Path,
    verbose: bool = True,
) -> TrainResult:
    """Train a TactileGraspPolicy via behavior cloning and save the best checkpoint."""
    policy_config.validate()
    train_config.validate()

    if len(train_dataset) == 0:
        raise ValueError("train_dataset is empty.")
    if len(val_dataset) == 0:
        raise ValueError("val_dataset is empty.")

    set_seed(train_config.seed)
    device = resolve_device(train_config.device)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Fit action (and force, if used) normalization strictly on the training split to prevent leakage
    train_stats = compute_action_stats(train_dataset, stationary_threshold=train_config.active_threshold)
    policy = TactileGraspPolicy(policy_config).to(device)
    policy.set_action_stats(train_stats.mean, train_stats.std)
    if policy_config.uses_force:
        force_mean, force_std = compute_force_stats(
            train_dataset, log_compress=policy_config.uses_log_force
        )
        policy.set_force_stats(force_mean, force_std)

    if train_config.use_weighted_sampler:
        weights = compute_sample_weights(
            train_dataset,
            active_threshold=train_config.active_threshold,
            active_weight=train_config.active_weight,
        )
        sampler = WeightedRandomSampler(
            weights=weights.tolist(),
            num_samples=len(train_dataset),
            replacement=True,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=train_config.batch_size,
            sampler=sampler,
            num_workers=train_config.num_workers,
            pin_memory=(device.type == "cuda"),
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=train_config.batch_size,
            shuffle=True,
            num_workers=train_config.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=train_config.lr,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(train_config.epochs, 1)
    )
    loss_fn = _build_loss_fn(train_config.loss_type)

    zero_metrics = evaluate_zero_baseline(
        val_dataset, active_threshold=train_config.active_threshold
    )

    best_val_loss = float("inf")
    best_epoch = 1
    best_val_metrics: EvalMetrics | None = None
    best_ckpt_path = out_path / "best.pt"
    history: list[dict[str, float]] = []
    use_tactile = policy_config.uses_tactile_images
    use_force = policy_config.uses_force
    amp_enabled = train_config.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    if verbose:
        print(
            f"Training arch={policy_config.arch} ({policy.count_parameters():,} params) on {device} "
            f"(amp={amp_enabled}) | train={len(train_dataset)}, val={len(val_dataset)}"
        )
        print(
            f"Zero baseline (val): mae_step1={zero_metrics.mae_step1:.5f}, "
            f"mae_all={zero_metrics.mae_all:.5f}, active_mae={zero_metrics.active_mae:.5f} "
            f"(active={zero_metrics.num_active_samples}/{zero_metrics.num_samples})"
        )

    for epoch in range(1, train_config.epochs + 1):
        policy.train()
        running_loss = 0.0
        seen = 0

        train_iter = (
            tqdm(
                train_loader,
                desc=f"Epoch {epoch:02d}/{train_config.epochs:02d} [train]",
                unit="batch",
                leave=False,
                dynamic_ncols=True,
            )
            if verbose
            else train_loader
        )
        for batch in train_iter:
            tactile = (
                prepare_tactile_batch(batch, device, use_diff=train_dataset.use_diff)
                if use_tactile
                else None
            )
            if tactile is not None and train_config.use_tactile_aug:
                tactile = augment_tactile_batch(tactile, use_diff=train_dataset.use_diff)
            force = batch["force"].to(device, non_blocking=True) if use_force else None
            gripper_pos = batch["gripper_pos"].to(device, non_blocking=True)
            target_delta = batch["target_delta"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                pred_norm = policy(tactile, gripper_pos, force=force)
                target_norm = policy.normalize_action(target_delta)
                loss = loss_fn(pred_norm, target_norm)

            scaler.scale(loss).backward()

            if train_config.grad_clip_norm > 0.0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(policy.parameters(), max_norm=train_config.grad_clip_norm)

            scaler.step(optimizer)
            scaler.update()

            bs = len(target_delta)
            running_loss += float(loss.item()) * bs
            seen += bs
            if verbose and isinstance(train_iter, tqdm):
                train_iter.set_postfix(loss=f"{running_loss / max(seen, 1):.4f}")

        scheduler.step()
        train_loss = running_loss / max(seen, 1)

        val_metrics = evaluate_policy(
            policy=policy,
            dataset=val_dataset,
            device=device,
            batch_size=max(train_config.batch_size, 64),
            loss_type=train_config.loss_type,
            active_threshold=train_config.active_threshold,
            num_workers=train_config.num_workers,
            return_predictions=False,
            show_progress=verbose,
            progress_desc=f"Epoch {epoch:02d}/{train_config.epochs:02d} [val]  ",
            use_amp=train_config.use_amp,
        )
        assert isinstance(val_metrics, EvalMetrics)

        record = {
            "epoch": float(epoch),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(train_loss),
            "val_loss": val_metrics.loss,
            "val_mae_step1": val_metrics.mae_step1,
            "val_mae_all": val_metrics.mae_all,
            "val_active_mae": val_metrics.active_mae,
            "val_active_sign_acc": val_metrics.active_sign_acc,
        }
        history.append(record)

        is_best = val_metrics.loss < best_val_loss
        if is_best:
            best_val_loss = val_metrics.loss
            best_epoch = epoch
            best_val_metrics = val_metrics
            save_checkpoint(best_ckpt_path, policy, train_config, epoch, val_metrics)

        if verbose:
            star = " *" if is_best else ""
            print(
                f"  epoch {epoch:03d}/{train_config.epochs:03d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_metrics.loss:.4f} | "
                f"mae1={val_metrics.mae_step1:.5f} | active_mae={val_metrics.active_mae:.5f} | "
                f"sign_acc={100.0 * val_metrics.active_sign_acc:5.1f}%{star}"
            )

    assert best_val_metrics is not None

    summary_payload = {
        "policy_config": asdict(policy_config),
        "train_config": asdict(train_config),
        "best_epoch": best_epoch,
        "best_val_metrics": asdict(best_val_metrics),
        "zero_baseline_metrics": asdict(zero_metrics),
        "history": history,
    }
    (out_path / "history.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return TrainResult(
        output_dir=out_path,
        best_checkpoint=best_ckpt_path,
        best_epoch=best_epoch,
        best_val_metrics=best_val_metrics,
        zero_baseline_metrics=zero_metrics,
        history=history,
    )
