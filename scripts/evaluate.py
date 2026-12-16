"""CLI script for multi-model offline evaluation, per-task breakdown, and comparison plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tactile_grasping.data import get_data_root
from tactile_grasping.train import (
    ComparisonReport,
    compare_checkpoints,
    format_markdown_table,
    report_to_json_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare multiple trained grasping policy checkpoints on a processed dataset."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed dataset directory (defaults to <TACTILE_DATA_ROOT>/processed/egg_grasp).",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "all"),
        default="val",
        help="Dataset split to evaluate ('val' for in-distribution, 'all' for unseen-object test sets).",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        dest="checkpoints",
        required=True,
        help="Checkpoint spec as NAME=PATH or PATH (repeatable, e.g. --checkpoint cnn_gru=outputs/runs/cnn_gru/best.pt).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eval/comparison"),
        help="Directory to write report.md, report.json, and comparison figures.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--loss-type", choices=("smooth_l1", "mse"), default="smooth_l1")
    parser.add_argument("--raw-tactile", action="store_true", help="Evaluate with raw tactile frames [0, 1].")
    parser.add_argument("--object-only", action="store_true", help="Restrict to object_grasp segments.")
    parser.add_argument("--min-bilateral-run", type=int, default=0)
    parser.add_argument("--trim-end-frames", type=int, default=0)
    parser.add_argument(
        "--contact-window-radius",
        type=int,
        default=10,
        help="Half-window in frames around contact_start for braking/overclose metrics.",
    )
    parser.add_argument("--cache-in-memory", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def _parse_checkpoint_specs(specs: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for spec in specs:
        if "=" in spec:
            name, path_str = spec.split("=", 1)
            name = name.strip()
            path = Path(path_str.strip())
        else:
            path = Path(spec.strip())
            name = path.parent.name or path.stem
        if not name:
            raise ValueError(f"Invalid checkpoint specification: '{spec}'")
        if name in parsed:
            raise ValueError(f"Duplicate model name '{name}' in --checkpoint arguments.")
        parsed[name] = path
    return parsed


def _short_task_label(task_name: str) -> str:
    for prefix in ("xtac-umi-g1-", "taccap-g1-"):
        if task_name.startswith(prefix):
            return task_name[len(prefix) :]
    return task_name


def _save_metrics_comparison_plot(output_path: Path, report: ComparisonReport) -> None:
    """Save grouped bar charts comparing Active MAE and Direction Accuracy across models."""
    groups = ["overall"] + list(report.tasks) if len(report.tasks) > 1 else ["overall"]
    group_labels = ["Overall"] + [_short_task_label(t) for t in report.tasks] if len(report.tasks) > 1 else ["Overall"]

    x = np.arange(len(groups))
    n_models = len(report.models)
    width = 0.78 / max(n_models, 1)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(max(15, 4.0 * len(groups) + 6), 4.8))

    for m_idx, model in enumerate(report.models):
        offset = (m_idx - (n_models - 1) / 2.0) * width
        active_maes = []
        contact_maes = []
        overcloses = []
        for g in groups:
            metrics = model.overall if g == "overall" else model.by_task[g]
            c_metrics = model.contact_onset if g == "overall" else model.contact_onset_by_task[g]
            active_maes.append(metrics.active_mae)
            contact_maes.append(c_metrics.contact_mae)
            overcloses.append(c_metrics.post_contact_overclose)

        bars1 = ax1.bar(x + offset, active_maes, width=width * 0.92, label=model.name)
        bars2 = ax2.bar(x + offset, contact_maes, width=width * 0.92, label=model.name)
        bars3 = ax3.bar(x + offset, overcloses, width=width * 0.92, label=model.name)
        for ax, bars, vals in ((ax1, bars1, active_maes), (ax2, bars2, contact_maes), (ax3, bars3, overcloses)):
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f"{val:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=20,
                )

    radius = report.models[0].contact_onset.window_radius if report.models else 10
    ax1.set_title("Active-Frame MAE (Lower is Better)")
    ax1.set_ylabel("MAE (gripper pos units)")
    ax2.set_title(f"Contact-Onset MAE (±{radius}f, Lower is Better)")
    ax2.set_ylabel("MAE (gripper pos units)")
    ax3.set_title(f"Post-Contact Overclose (+{radius}f, Lower is Better)")
    ax3.set_ylabel("Over-Closing Error")

    for ax in (ax1, ax2, ax3):
        ax.set_xticks(x)
        ax.set_xticklabels(group_labels, rotation=15, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"Model Comparison: {report.processed_dir.name} (split={report.split})")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_trajectory_comparison_plot(output_path: Path, report: ComparisonReport) -> None:
    """Overlay ground truth and all model predictions on representative grasp segments."""
    traces = report.segment_traces
    if not traces:
        return

    n_rows = len(traces)
    fig, axes = plt.subplots(n_rows, 1, figsize=(13, 3.8 * n_rows), squeeze=False)

    for row_idx, trace in enumerate(traces):
        ax = axes[row_idx, 0]
        horizon = trace.targets.shape[1]
        t = np.arange(len(trace.targets))

        ax.plot(
            t,
            trace.targets[:, -1],
            color="black",
            linewidth=2.0,
            label=f"ground_truth (+{horizon})",
        )
        for model_name, preds in trace.predictions.items():
            ax.plot(
                t,
                preds[:, -1],
                linewidth=1.5,
                alpha=0.88,
                label=f"{model_name} (+{horizon})",
            )

        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
        ax.set_title(
            f"{_short_task_label(trace.task_name)} — ep{trace.episode_index} {trace.side} "
            f"({trace.segment_type}) | Cumulative +{horizon}-Step Delta"
        )
        ax.set_ylabel(f"delta_w[+{horizon}]")
        ax.legend(loc="best", fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Frame in Segment")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    processed_dir = args.processed_dir or (get_data_root() / "processed" / "egg_grasp")
    ckpt_map = _parse_checkpoint_specs(args.checkpoints)
    allowed_types = ("object_grasp",) if args.object_only else None

    report = compare_checkpoints(
        checkpoints=ckpt_map,
        processed_dir=processed_dir,
        split=args.split,
        use_diff=not args.raw_tactile,
        trim_end_frames=args.trim_end_frames,
        allowed_segment_types=allowed_types,
        min_bilateral_run=args.min_bilateral_run,
        batch_size=args.batch_size,
        loss_type=args.loss_type,
        contact_window_radius=args.contact_window_radius,
        cache_in_memory=args.cache_in_memory,
        num_workers=args.num_workers,
        device=args.device,
        show_progress=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    md_text = format_markdown_table(report)
    md_path = args.output_dir / "report.md"
    json_path = args.output_dir / "report.json"
    bar_png = args.output_dir / "metrics_comparison.png"
    traj_png = args.output_dir / "trajectory_comparison.png"

    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps(report_to_json_dict(report), indent=2), encoding="utf-8")
    _save_metrics_comparison_plot(bar_png, report)
    _save_trajectory_comparison_plot(traj_png, report)

    print("\n" + md_text)
    print(f"Saved evaluation artifacts to: {args.output_dir}")
    print(f"  - {md_path}")
    print(f"  - {json_path}")
    print(f"  - {bar_png}")
    print(f"  - {traj_png}")


if __name__ == "__main__":
    main()
