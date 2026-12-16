"""CLI script to pack TacVerse grasp segments into a processed PyTorch-ready dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tactile_grasping.data import (
    DatasetBuildConfig,
    SegmentationConfig,
    TactileGraspDataset,
    build_processed_dataset,
    compute_action_stats,
    compute_sample_weights,
    get_data_root,
    get_datasets_dir,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a processed tactile grasping dataset from one or more local TacVerse tasks."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        action="append",
        dest="dataset_dirs",
        default=None,
        help=(
            "Local TacVerse task directory (repeatable for multi-task builds; "
            "defaults to <TACTILE_DATASETS_DIR>/xtac-umi-g1-place-egg-into-tray)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Processed dataset output directory (defaults to <TACTILE_DATA_ROOT>/processed/egg_grasp).",
    )
    parser.add_argument("--image-height", type=int, default=128, help="Resized tactile image height.")
    parser.add_argument("--image-width", type=int, default=224, help="Resized tactile image width.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Per-task fraction of episodes for val.")
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional cap on episodes per task (useful for fast local smoke builds).",
    )
    parser.add_argument(
        "--require-bilateral",
        action="store_true",
        help="Filter single-finger contacts during build (can also be filtered at dataset load time).",
    )
    parser.add_argument("--history-len", type=int, default=4, help="History window length for inspection.")
    parser.add_argument("--horizon", type=int, default=4, help="Action delta horizon for inspection.")
    return parser.parse_args()


def _dir_size_mb(path: Path) -> float:
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total_bytes / (1024.0 * 1024.0)


def main() -> None:
    args = parse_args()
    dataset_dirs = args.dataset_dirs or [get_datasets_dir() / "xtac-umi-g1-place-egg-into-tray"]
    output_dir = args.output_dir or (get_data_root() / "processed" / "egg_grasp")

    seg_cfg = SegmentationConfig(require_bilateral_contact=args.require_bilateral)
    build_cfg = DatasetBuildConfig(
        image_size=(args.image_height, args.image_width),
        val_ratio=args.val_ratio,
        max_episodes=args.max_episodes,
        segmentation=seg_cfg,
    )

    print("Building processed tactile dataset...")
    for d in dataset_dirs:
        print(f"  input : {d}")
    print(f"  output: {output_dir}")
    print(f"  image : {build_cfg.image_size} | val_ratio={build_cfg.val_ratio}")

    summary = build_processed_dataset(
        dataset_dirs=dataset_dirs,
        output_dir=output_dir,
        config=build_cfg,
        show_progress=True,
    )

    print("\n=== Processed Dataset Summary ===")
    print(f"Episodes processed : {summary.num_episodes_processed}")
    print(
        f"Total segments     : {summary.num_segments} "
        f"(train={summary.num_train_segments}, val={summary.num_val_segments})"
    )
    print(f"Total frames       : {summary.total_frames}")
    print(f"Segment types      : {summary.segment_type_counts}")
    print(f"Reference sources  : {summary.reference_source_counts}")
    print(f"Disk footprint     : {_dir_size_mb(output_dir):.2f} MiB")

    train_ds = TactileGraspDataset(
        output_dir,
        split="train",
        history_len=args.history_len,
        horizon=args.horizon,
        use_diff=True,
    )
    val_ds = TactileGraspDataset(
        output_dir,
        split="val",
        history_len=args.history_len,
        horizon=args.horizon,
        use_diff=True,
    )

    print("\n=== PyTorch Dataset Verification ===")
    print(f"Train samples (H={args.history_len}, horizon={args.horizon}): {len(train_ds)}")
    print(f"Val samples   (H={args.history_len}, horizon={args.horizon}): {len(val_ds)}")

    if len(train_ds) > 0:
        sample = train_ds[0]
        for k, tensor in sample.items():
            print(
                f"  sample[{k:12s}]: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
                f"range=[{float(tensor.min()):.4f}, {float(tensor.max()):.4f}]"
            )
        stats = compute_action_stats(train_ds)
        weights = compute_sample_weights(train_ds, active_threshold=0.001, active_weight=5.0)
        active_frac = 100.0 * (1.0 - stats.stationary_fraction)
        print(
            f"  train delta_w mean={np.round(stats.mean, 5).tolist()}, "
            f"std={np.round(stats.std, 5).tolist()}"
        )
        print(
            f"  train delta_w q01 ={np.round(stats.q01, 5).tolist()}, "
            f"q99={np.round(stats.q99, 5).tolist()}"
        )
        print(
            f"  active samples (max|dw|>=0.001): {active_frac:.1f}% | "
            f"stationary: {100.0 * stats.stationary_fraction:.1f}% | "
            f"weights shape={tuple(weights.shape)}"
        )


if __name__ == "__main__":
    main()
