"""CLI script to train and offline-evaluate a tactile grasping behavior-cloning policy."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tactile_grasping.data import TactileGraspDataset, get_data_root
from tactile_grasping.models import PolicyConfig
from tactile_grasping.train import (
    TrainConfig,
    evaluate_policy,
    load_checkpoint,
    resolve_device,
    train_policy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a tactile adaptive grasping policy via behavior cloning."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed dataset directory (defaults to <TACTILE_DATA_ROOT>/processed/egg_grasp).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Run output directory for checkpoints, history, and plots (defaults to outputs/runs/<arch>).",
    )
    parser.add_argument(
        "--arch",
        choices=(
            "no_tactile",
            "force_gru",
            "res_force_gru",
            "cnn_mlp",
            "cnn_gru",
            "res_cnn_gru",
            "res_multimodal_gru",
        ),
        default="cnn_mlp",
        help="Policy architecture to train.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--loss-type", choices=("smooth_l1", "mse"), default="smooth_l1")
    parser.add_argument("--history-len", type=int, default=4, help="History window length H.")
    parser.add_argument("--horizon", type=int, default=4, help="Action delta prediction horizon.")
    parser.add_argument("--dropout", type=float, default=0.1, help="MLP head dropout rate.")
    parser.add_argument(
        "--raw-tactile",
        action="store_true",
        help="Use raw tactile frames [0, 1] instead of reference-subtracted difference frames [-1, 1].",
    )
    parser.add_argument(
        "--object-only",
        action="store_true",
        help="Train/evaluate only on 'object_grasp' segments (exclude 'lid_pinch').",
    )
    parser.add_argument(
        "--min-bilateral-run",
        type=int,
        default=0,
        help="Minimum consecutive bilateral-contact frames (e.g. 10 to filter single-finger pokes).",
    )
    parser.add_argument(
        "--trim-end-frames",
        type=int,
        default=0,
        help="Optional number of trailing frames trimmed from each segment.",
    )
    parser.add_argument(
        "--no-weighted-sampler",
        action="store_true",
        help="Disable active-frame WeightedRandomSampler and use uniform shuffling.",
    )
    parser.add_argument("--active-weight", type=float, default=3.0, help="Sampler weight for active frames.")
    parser.add_argument(
        "--cache-in-memory",
        action="store_true",
        help="Preload all dataset segments into RAM for faster training (recommended on servers).",
    )
    parser.add_argument("--num-workers", type=int, default=0, help="PyTorch DataLoader worker count.")
    parser.add_argument("--device", default="auto", help="Compute device: 'auto', 'cuda', or 'cpu'.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision (FP16).")
    parser.add_argument(
        "--tactile-aug",
        action="store_true",
        help="Enable lightweight GPU tactile image augmentation during training to curb CNN overfitting.",
    )
    parser.add_argument(
        "--current-state-only",
        action="store_true",
        help="Mask past gripper positions (keep only w[t]) while preserving H-frame tactile/force history to prevent closed-loop copycat causal confusion.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def _save_loss_curves(output_path: Path, history: list[dict[str, float]], zero_active_mae: float) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_active_mae = [h["val_active_mae"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.plot(epochs, train_loss, label="train_loss", linewidth=1.6)
    ax1.plot(epochs, val_loss, label="val_loss", linewidth=1.6)
    ax1.set_title("Normalized Behavior-Cloning Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_active_mae, color="tab:green", label="val_active_mae", linewidth=1.6)
    ax2.axhline(
        zero_active_mae,
        color="tab:red",
        linestyle="--",
        linewidth=1.2,
        label=f"zero_baseline ({zero_active_mae:.5f})",
    )
    ax2.set_title("Validation Active-Frame MAE (Physical Scale)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MAE")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def _save_val_segment_predictions(
    output_path: Path,
    val_ds: TactileGraspDataset,
    preds: np.ndarray,
    targets: np.ndarray,
) -> None:
    """Plot predicted vs ground-truth step-1 and horizon-step delta_w on the first val segment."""
    if not val_ds.segments:
        return
    first_meta = val_ds.segments[0]
    first_len = int(first_meta["num_frames"]) - val_ds.trim_end_frames - val_ds.horizon
    first_len = max(1, min(first_len, len(preds)))

    t = np.arange(first_len)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.plot(t, targets[:first_len, 0], label="ground_truth delta_w[+1]", linewidth=1.5)
    ax1.plot(t, preds[:first_len, 0], label="predicted delta_w[+1]", linewidth=1.4, alpha=0.85)
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
    ax1.set_title(
        f"Validation Segment 0 ({first_meta['task_name']}, ep{first_meta['episode_index']} "
        f"{first_meta['side']}, {first_meta['segment_type']}) — 1-Step Delta"
    )
    ax1.set_ylabel("delta_w[+1]")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    last_k = targets.shape[1]
    ax2.plot(t, targets[:first_len, -1], label=f"ground_truth delta_w[+{last_k}]", linewidth=1.5)
    ax2.plot(t, preds[:first_len, -1], label=f"predicted delta_w[+{last_k}]", linewidth=1.4, alpha=0.85)
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
    ax2.set_title(f"Horizon Cumulative Delta (+{last_k} steps)")
    ax2.set_xlabel("Frame in Segment")
    ax2.set_ylabel(f"delta_w[+{last_k}]")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    processed_dir = args.processed_dir or (get_data_root() / "processed" / "egg_grasp")
    output_dir = args.output_dir or (Path("outputs") / "runs" / args.arch)
    allowed_types = ("object_grasp",) if args.object_only else None

    policy_cfg = PolicyConfig(
        arch=args.arch,
        history_len=args.history_len,
        horizon=args.horizon,
        dropout=args.dropout,
        current_state_only=args.current_state_only,
    )
    needs_tactile = policy_cfg.uses_tactile_images
    train_ds = TactileGraspDataset(
        processed_dir=processed_dir,
        split="train",
        history_len=args.history_len,
        horizon=args.horizon,
        use_diff=not args.raw_tactile,
        trim_end_frames=args.trim_end_frames,
        allowed_segment_types=allowed_types,
        min_bilateral_run=args.min_bilateral_run,
        cache_in_memory=args.cache_in_memory,
        show_progress=True,
        load_tactile=needs_tactile,
        return_raw_uint8=needs_tactile,
    )
    val_ds = TactileGraspDataset(
        processed_dir=processed_dir,
        split="val",
        history_len=args.history_len,
        horizon=args.horizon,
        use_diff=not args.raw_tactile,
        trim_end_frames=args.trim_end_frames,
        allowed_segment_types=allowed_types,
        min_bilateral_run=args.min_bilateral_run,
        cache_in_memory=args.cache_in_memory,
        show_progress=True,
        load_tactile=needs_tactile,
        return_raw_uint8=needs_tactile,
    )
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        loss_type=args.loss_type,
        use_weighted_sampler=not args.no_weighted_sampler,
        active_weight=args.active_weight,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        use_amp=not args.no_amp,
        use_tactile_aug=args.tactile_aug,
    )

    result = train_policy(
        train_dataset=train_ds,
        val_dataset=val_ds,
        policy_config=policy_cfg,
        train_config=train_cfg,
        output_dir=output_dir,
        verbose=True,
    )

    # Reload best checkpoint and generate evaluation plots
    device = resolve_device(args.device)
    best_policy, _ = load_checkpoint(result.best_checkpoint, device=device)
    eval_out = evaluate_policy(
        policy=best_policy,
        dataset=val_ds,
        device=device,
        batch_size=max(args.batch_size, 64),
        loss_type=args.loss_type,
        active_threshold=train_cfg.active_threshold,
        num_workers=args.num_workers,
        return_predictions=True,
        use_amp=train_cfg.use_amp,
    )
    assert isinstance(eval_out, tuple)
    best_metrics, preds, targets = eval_out

    loss_png = output_dir / "loss_curves.png"
    pred_png = output_dir / "val_predictions.png"
    _save_loss_curves(loss_png, result.history, result.zero_baseline_metrics.active_mae)
    _save_val_segment_predictions(pred_png, val_ds, preds, targets)

    z = result.zero_baseline_metrics
    print("\n=== Final Best-Checkpoint Validation Summary ===")
    print(f"Best epoch         : {result.best_epoch}")
    print(f"Checkpoint         : {result.best_checkpoint}")
    print(
        f"Policy ({args.arch:10s}): val_loss={best_metrics.loss:.4f} | "
        f"mae_step1={best_metrics.mae_step1:.5f} | mae_all={best_metrics.mae_all:.5f} | "
        f"active_mae={best_metrics.active_mae:.5f} | sign_acc={100.0 * best_metrics.active_sign_acc:.1f}%"
    )
    print(
        f"Zero baseline      : val_loss=   n/a | "
        f"mae_step1={z.mae_step1:.5f} | mae_all={z.mae_all:.5f} | "
        f"active_mae={z.active_mae:.5f} | sign_acc={100.0 * z.active_sign_acc:.1f}%"
    )
    print(f"Saved plots        : {loss_png}, {pred_png}")


if __name__ == "__main__":
    main()
