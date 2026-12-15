"""CLI script to download and inspect a real TacVerse sample dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tactile_grasping.data import (
    download_tacverse_sample,
    get_datasets_dir,
    get_hf_cache_dir,
    load_dataset_summary,
    load_episode_records,
    read_episode_video_frames,
    resolve_episode_video_slice,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and inspect a minimal TacVerse LeRobot dataset sample."
    )
    parser.add_argument(
        "--repo-id",
        default="TacVerse/xtac-umi-g1-place-egg-into-tray",
        help="Hugging Face dataset repo ID.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=get_datasets_dir(),
        help="Root directory where datasets are stored (defaults to TACTILE_DATASETS_DIR or <TACTILE_DATA_ROOT>/datasets).",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=get_hf_cache_dir(),
        help="Hugging Face cache directory (defaults to TACTILE_HF_CACHE_DIR, HF_HOME, or <TACTILE_DATA_ROOT>/hf_cache).",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=2,
        help="Number of episode files to fetch (for v2 layout; v3 fetches first shard).",
    )
    parser.add_argument(
        "--include-rgb",
        action="store_true",
        help="Also download RGB wrist/head videos in addition to tactile videos.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Inspect an already-downloaded local directory without contacting Hugging Face.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=0,
        help="Episode index to inspect and plot.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/module1_exploration"),
        help="Directory to save summary visualization PNGs.",
    )
    return parser.parse_args()


def _save_episode_visualization(
    output_path: Path,
    episode_data: dict[str, np.ndarray],
    tactile_frames: dict[str, np.ndarray],
    state_names: list[str] | None,
) -> None:
    """Save a figure with state/gripper curves and tactile keyframe snapshots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    num_tactile = len(tactile_frames)
    num_rows = 1 + max(num_tactile, 1)
    fig, axes = plt.subplots(num_rows, 4, figsize=(14, 3.2 * num_rows))
    if num_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    # Row 0: Plot state dimensions across the first row (merged)
    for ax in axes[0, 1:]:
        ax.axis("off")
    ax_state = fig.add_subplot(num_rows, 1, 1)
    axes[0, 0].axis("off")

    timestamps = episode_data.get("timestamp")
    state = episode_data.get("observation.state")
    if state is not None and state.ndim == 2:
        x = timestamps if timestamps is not None else np.arange(len(state))
        # Highlight gripper/aperture dimensions if named, otherwise plot all up to 16 dims
        gripper_dims = []
        if state_names:
            gripper_dims = [
                i
                for i, name in enumerate(state_names)
                if any(tok in name.lower() for tok in ("grip", "width", "aperture", "jaw"))
            ]
        dims_to_plot = gripper_dims if gripper_dims else list(range(min(state.shape[1], 16)))
        for d in dims_to_plot:
            label = state_names[d] if state_names and d < len(state_names) else f"state[{d}]"
            ax_state.plot(x, state[:, d], label=label, linewidth=1.4)
        ax_state.set_title("Episode State / Gripper Trajectory")
        ax_state.set_xlabel("Time (s)" if timestamps is not None else "Frame")
        ax_state.legend(loc="best", fontsize=8, ncol=2)
        ax_state.grid(True, alpha=0.3)
    else:
        ax_state.text(0.5, 0.5, "No 2D observation.state array found", ha="center", va="center")

    # Subsequent rows: tactile keyframes at 4 evenly spaced indices
    for row_idx, (key, frames) in enumerate(tactile_frames.items(), start=1):
        indices = np.linspace(0, len(frames) - 1, num=4, dtype=int)
        for col_idx, frame_idx in enumerate(indices):
            ax = axes[row_idx, col_idx]
            ax.imshow(frames[frame_idx])
            ax.set_title(f"{key.split('.')[-1]}\nframe {frame_idx}", fontsize=8)
            ax.axis("off")

    if num_tactile == 0:
        for ax in axes[1]:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    dataset_name = args.repo_id.split("/")[-1]
    dataset_dir = args.data_root / dataset_name

    if not args.skip_download:
        print(f"Downloading sample from {args.repo_id} -> {dataset_dir} ...")
        download_tacverse_sample(
            repo_id=args.repo_id,
            local_dir=dataset_dir,
            num_episodes=args.num_episodes,
            include_rgb=args.include_rgb,
            cache_dir=args.hf_cache_dir,
        )

    summary = load_dataset_summary(dataset_dir)
    print("\n=== TacVerse Dataset Summary ===")
    print(f"Directory       : {summary.dataset_dir}")
    print(f"Codebase version: {summary.codebase_version}")
    print(f"FPS             : {summary.fps}")
    print(f"Total episodes  : {summary.total_episodes}")
    print(f"Total frames    : {summary.total_frames}")
    print(f"State keys      : {summary.state_keys}")
    print(f"Action keys     : {summary.action_keys}")
    print(f"Tactile videos  : {summary.tactile_video_keys}")
    print(f"RGB videos      : {summary.rgb_video_keys}")

    print("\n=== Feature Details ===")
    for key, spec in summary.features.items():
        print(f"  - {key}: dtype={spec.get('dtype')}, shape={spec.get('shape')}, names={spec.get('names')}")

    episode = load_episode_records(dataset_dir, episode_index=args.episode_index)
    print(f"\n=== Episode {args.episode_index} Arrays ===")
    for col, arr in episode.items():
        stats = ""
        if np.issubdtype(arr.dtype, np.number) and arr.size > 0:
            stats = f", min={arr.min():.4f}, max={arr.max():.4f}"
        print(f"  - {col}: shape={arr.shape}, dtype={arr.dtype}{stats}")

    episode_len = len(next(iter(episode.values())))
    tactile_frames: dict[str, np.ndarray] = {}
    print("\n=== Tactile Video Check ===")
    for key in summary.tactile_video_keys:
        try:
            video_slice = resolve_episode_video_slice(
                dataset_dir=dataset_dir,
                video_key=key,
                episode_index=args.episode_index,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"  - {key}: unavailable ({exc})")
            continue
        if not video_slice.video_path.exists():
            print(f"  - {key}: not downloaded locally ({video_slice.video_path.name})")
            continue
        video_slice, frames = read_episode_video_frames(
            dataset_dir=dataset_dir,
            video_key=key,
            episode_index=args.episode_index,
            start_frame=0,
            max_frames=min(episode_len, 300),
        )
        tactile_frames[key] = frames
        diff_energy = np.abs(frames.astype(np.float32) - frames[0:1].astype(np.float32)).mean(axis=(1, 2, 3))
        print(
            f"  - {key}: file={video_slice.video_path.name}, "
            f"from_ts={video_slice.from_timestamp:.2f}s (start_frame={video_slice.start_frame}), "
            f"decoded_shape={frames.shape}, "
            f"diff_energy[min={diff_energy.min():.2f}, max={diff_energy.max():.2f}]"
        )

    state_spec = summary.features.get("observation.state", {})
    raw_names = state_spec.get("names")
    state_names: list[str] | None = None
    if isinstance(raw_names, list):
        state_names = [str(n) for n in raw_names]
    elif isinstance(raw_names, dict):
        first_val = next(iter(raw_names.values()), None)
        if isinstance(first_val, list):
            state_names = [str(n) for n in first_val]

    out_png = args.output_dir / f"{dataset_name}_ep{args.episode_index}.png"
    _save_episode_visualization(out_png, episode, tactile_frames, state_names)
    print(f"\nSaved inspection figure to: {out_png}")


if __name__ == "__main__":
    main()
