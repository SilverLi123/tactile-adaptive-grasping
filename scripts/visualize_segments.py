"""Visualize single-hand gripper trajectories, calibrated contact forces, and grasp segments."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tactile_grasping.data import (
    SegmentationConfig,
    compute_action_deltas,
    compute_contact_force,
    extract_hand_trajectory,
    get_datasets_dir,
    load_episode_records,
    load_episode_reference_frames,
    segment_grasp_episodes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect grasp segmentation on a locally downloaded TacVerse dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=get_datasets_dir() / "xtac-umi-g1-place-egg-into-tray",
        help="Path to local TacVerse dataset directory (defaults to <TACTILE_DATASETS_DIR>/xtac-umi-g1-place-egg-into-tray).",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=0,
        help="Episode index to visualize.",
    )
    parser.add_argument(
        "--force-on",
        type=float,
        default=0.35,
        help="Contact entry threshold on calibrated force magnitude.",
    )
    parser.add_argument(
        "--force-off",
        type=float,
        default=0.15,
        help="Contact exit threshold on calibrated force magnitude.",
    )
    parser.add_argument(
        "--pre-contact-frames",
        type=int,
        default=15,
        help="Number of approach frames included before contact onset.",
    )
    parser.add_argument(
        "--post-contact-frames",
        type=int,
        default=0,
        help="Number of trailing frames included after contact offset.",
    )
    parser.add_argument(
        "--require-bilateral",
        action="store_true",
        help="Filter out single-finger contacts lacking sustained bilateral force.",
    )
    parser.add_argument(
        "--bilateral-force-threshold",
        type=float,
        default=0.15,
        help="Per-finger calibrated force threshold for sustained bilateral contact.",
    )
    parser.add_argument(
        "--min-bilateral-frames",
        type=int,
        default=10,
        help="Minimum consecutive bilateral-contact frames when --require-bilateral is enabled.",
    )
    parser.add_argument(
        "--no-type-annotation",
        action="store_true",
        help="Disable optional grasp segment type annotations.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/module2_segmentation"),
        help="Directory to save segmentation inspection figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    episode = load_episode_records(args.dataset_dir, episode_index=args.episode_index)
    metadata_refs = load_episode_reference_frames(args.dataset_dir, episode_index=args.episode_index)
    config = SegmentationConfig(
        force_on=args.force_on,
        force_off=args.force_off,
        pre_contact_frames=args.pre_contact_frames,
        post_contact_frames=args.post_contact_frames,
        require_bilateral_contact=args.require_bilateral,
        bilateral_force_threshold=args.bilateral_force_threshold,
        min_bilateral_frames=args.min_bilateral_frames,
        annotate_segment_type=not args.no_type_annotation,
    )

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    for ax, side in zip(axes, ("left", "right")):
        traj = extract_hand_trajectory(episode, side=side, metadata_ref_frames=metadata_refs)
        profile = compute_contact_force(traj, config)
        segments = segment_grasp_episodes(traj, config, force_profile=profile)
        deltas = compute_action_deltas(traj.gripper_pos, horizon=1)

        # Check relationship between dataset 'action' and 'observation.state'
        same_step_diff = float(np.max(np.abs(traj.action_gripper_pos - traj.gripper_pos)))
        next_step_diff = float(np.max(np.abs(traj.action_gripper_pos[:-1] - traj.gripper_pos[1:])))

        print(f"\n=== {side.upper()} HAND (episode {args.episode_index}, {traj.num_frames} frames) ===")
        print(
            f"  gripper_pos range: [{traj.gripper_pos.min():.3f}, {traj.gripper_pos.max():.3f}] | "
            f"max|action[t]-state[t]|={same_step_diff:.5f}, max|action[t]-state[t+1]|={next_step_diff:.5f}"
        )
        print(
            f"  force bias L={np.round(profile.left_bias, 3).tolist()}, "
            f"R={np.round(profile.right_bias, 3).tolist()}"
        )
        print(
            f"  combined_force range: [{profile.combined_force.min():.3f}, {profile.combined_force.max():.3f}] | "
            f"1-step delta_w range: [{deltas.min():.4f}, {deltas.max():.4f}]"
        )
        print(f"  detected segments: {len(segments)}")
        for idx, seg in enumerate(segments):
            t0 = float(traj.timestamps[seg.start_frame])
            tc0 = float(traj.timestamps[seg.contact_start])
            tc1 = float(traj.timestamps[seg.contact_end - 1])
            t1 = float(traj.timestamps[seg.end_frame - 1])
            print(
                f"    [{idx}] ({seg.segment_type}) frames [{seg.start_frame}, {seg.end_frame}) "
                f"(contact [{seg.contact_start}, {seg.contact_end}), {seg.num_contact_frames}f, "
                f"bilat_run={seg.max_bilateral_run}f) | "
                f"t={t0:.2f}s..{t1:.2f}s | peak_F={seg.peak_force:.2f} "
                f"(L={seg.peak_left_force:.2f}, R={seg.peak_right_force:.2f}), "
                f"min_pos={seg.min_gripper_pos:.3f} | "
                f"ref=(L:{seg.reference_frame_left}/{seg.reference_source_left}, "
                f"R:{seg.reference_frame_right}/{seg.reference_source_right})"
            )

        # Plot gripper pos on left y-axis
        t = traj.timestamps
        line_pos = ax.plot(t, traj.gripper_pos, color="tab:blue", linewidth=1.6, label="gripper_pos")
        ax.set_ylabel("Gripper Pos [0..1]", color="tab:blue")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, alpha=0.25)

        # Plot calibrated forces on right y-axis
        ax_f = ax.twinx()
        line_fl = ax_f.plot(
            t, profile.left_finger_force, color="tab:orange", alpha=0.65, linewidth=1.0, label="left_finger_F"
        )
        line_fr = ax_f.plot(
            t, profile.right_finger_force, color="tab:red", alpha=0.65, linewidth=1.0, label="right_finger_F"
        )
        line_on = ax_f.axhline(
            config.force_on, color="tab:green", linestyle="--", linewidth=1.0, label=f"force_on={config.force_on}"
        )
        line_off = ax_f.axhline(
            config.force_off, color="gray", linestyle=":", linewidth=1.0, label=f"force_off={config.force_off}"
        )
        ax_f.set_ylabel("Calibrated Contact Force", color="tab:red")

        # Highlight detected segments (light green = pre/post padding, darker green = contact)
        for seg in segments:
            ax.axvspan(t[seg.start_frame], t[seg.end_frame - 1], color="tab:green", alpha=0.12)
            ax.axvspan(t[seg.contact_start], t[seg.contact_end - 1], color="tab:green", alpha=0.22)

        lines = line_pos + line_fl + line_fr + [line_on, line_off]
        labels = [ln.get_label() for ln in lines]
        ax.legend(lines, labels, loc="upper right", fontsize=8, ncol=3)
        ax.set_title(f"{side.capitalize()} Hand — {len(segments)} Detected Grasp Segment(s)")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Grasp Segmentation Inspection: {args.dataset_dir.name} (ep {args.episode_index})")
    fig.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{args.dataset_dir.name}_ep{args.episode_index}_segments.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved segmentation plot to: {out_path}")


if __name__ == "__main__":
    main()
