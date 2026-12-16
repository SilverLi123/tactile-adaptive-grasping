"""Experiment logging, trajectory plotting, and summary reporting for real-hardware trials."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tactile_grasping.control.closed_loop import ControlTrace
from tactile_grasping.control.interfaces import GripperObservation

RealOutcome = Literal["success", "damaged", "slipped", "failed", "aborted"]


@dataclass(frozen=True)
class RealTrialRecord:
    """Persistent structured record of one real-hardware closed-loop grasping trial."""

    trial_id: str
    timestamp_iso: str
    policy_name: str
    policy_arch: str
    checkpoint_path: str | None
    object_name: str
    object_category: str
    outcome: RealOutcome
    peak_force_n: float
    mean_hold_force_n: float
    min_aperture: float
    settled_step: int | None
    total_steps: int
    mean_infer_ms: float
    max_infer_ms: float
    safety_trigger_counts: dict[str, int]
    dry_run: bool = False
    notes: str = ""
    trace_file: str | None = None


def build_trial_record(
    *,
    trial_id: str,
    policy_name: str,
    policy_arch: str,
    checkpoint_path: str | None,
    object_name: str,
    object_category: str,
    outcome: RealOutcome,
    trace: ControlTrace,
    dry_run: bool = False,
    notes: str = "",
    trace_file: str | None = None,
) -> RealTrialRecord:
    """Compute quantitative telemetry summary from a ``ControlTrace`` for logging."""
    arr = trace.to_arrays()
    forces = arr["contact_force"]
    positions = arr["gripper_pos"]
    infer = arr["inference_ms"]

    peak_force = float(np.max(forces)) if forces.size > 0 else 0.0
    if trace.settled_step is not None and trace.settled_step < forces.size:
        mean_hold_force = float(np.mean(forces[trace.settled_step :]))
    elif forces.size > 0:
        tail = max(1, forces.size // 3)
        mean_hold_force = float(np.mean(forces[-tail:]))
    else:
        mean_hold_force = 0.0

    min_aperture = float(np.min(positions)) if positions.size > 0 else 1.0
    mean_infer = float(np.mean(infer)) if infer.size > 0 else 0.0
    max_infer = float(np.max(infer)) if infer.size > 0 else 0.0

    flag_counter: Counter[str] = Counter()
    for rec in trace.records:
        flag_counter.update(rec.safety_flags)

    return RealTrialRecord(
        trial_id=trial_id,
        timestamp_iso=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        policy_name=policy_name,
        policy_arch=policy_arch,
        checkpoint_path=checkpoint_path,
        object_name=object_name,
        object_category=object_category,
        outcome=outcome,
        peak_force_n=peak_force,
        mean_hold_force_n=mean_hold_force,
        min_aperture=min_aperture,
        settled_step=trace.settled_step,
        total_steps=len(trace),
        mean_infer_ms=mean_infer,
        max_infer_ms=max_infer,
        safety_trigger_counts=dict(flag_counter),
        dry_run=dry_run,
        notes=notes,
        trace_file=trace_file,
    )


def append_trial_record(jsonl_path: str | Path, record: RealTrialRecord) -> Path:
    """Append one trial record as a single JSON line (crash-safe persistence)."""
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    return path


def load_trial_records(jsonl_path: str | Path) -> list[RealTrialRecord]:
    """Load all ``RealTrialRecord`` rows from an append-only JSONL experiment log."""
    path = Path(jsonl_path)
    if not path.exists():
        return []
    records: list[RealTrialRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        records.append(RealTrialRecord(**raw))
    return records


def save_sensor_check_figure(obs: GripperObservation, output_path: str | Path) -> Path:
    """Save side-by-side left/right rectified RGB frames and 6D force diagnostics for pre-flight check."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    panels = [
        ("Left Tactile Sensor", obs.tactile_left, obs.force_left, obs.left_force_mag),
        ("Right Tactile Sensor", obs.tactile_right, obs.force_right, obs.right_force_mag),
    ]
    for ax, (title, img, force6, fmag) in zip(axes, panels):
        if img is not None:
            ax.imshow(img)
            shape_str = f"{img.shape[0]}x{img.shape[1]}x{img.shape[2]}"
        else:
            ax.text(0.5, 0.5, "Image disabled\n(force-only mode)", ha="center", va="center")
            shape_str = "None"
        f_str = ", ".join(f"{v:+.2f}" for v in force6[:3])
        ax.set_title(f"{title} ({shape_str})\n|F|={fmag:.2f}  Fxyz=[{f_str}]", fontsize=9.5)
        ax.axis("off")

    fig.suptitle(
        f"Xense Pre-Flight Sensor Check — Aperture w={obs.gripper_pos:.3f}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_trial_plot(
    trace: ControlTrace,
    output_path: str | Path,
    title: str = "",
    control_hz: float = 30.0,
    soft_force_limit: float | None = None,
    hard_force_limit: float | None = None,
) -> Path:
    """Save a 2-panel telemetry plot (aperture & bilateral contact forces) for one real trial."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = trace.to_arrays()
    t = arr["step"] / float(control_hz)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True)

    ax1.plot(t, arr["gripper_pos"], label="Measured w", linewidth=1.8)
    ax1.plot(t, arr["target_pos"], label="Target w", linestyle="--", linewidth=1.3)
    if trace.settled_step is not None:
        ax1.axvline(
            trace.settled_step / float(control_hz),
            color="green",
            linestyle=":",
            linewidth=1.2,
            label="Settled (HOLDING)",
        )
    ax1.set_ylabel("Normalized Aperture w")
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="best", fontsize=8.5)
    if title:
        ax1.set_title(title)

    ax2.plot(t, arr["contact_force"], label="Max |F|", linewidth=1.8, color="tab:red")
    ax2.plot(t, arr["left_force_mag"], label="Left |F|", linewidth=1.1, alpha=0.8)
    ax2.plot(t, arr["right_force_mag"], label="Right |F|", linewidth=1.1, alpha=0.8)
    if soft_force_limit is not None:
        ax2.axhline(soft_force_limit, color="orange", linestyle="--", linewidth=1.0, label="Soft limit")
    if hard_force_limit is not None:
        ax2.axhline(hard_force_limit, color="darkred", linestyle="--", linewidth=1.0, label="Hard limit")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Calibrated Force")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _aggregate_records(items: Sequence[RealTrialRecord]) -> dict[str, float]:
    n = float(len(items))
    return {
        "num_trials": n,
        "success_rate": sum(1.0 for r in items if r.outcome == "success") / n,
        "damage_rate": sum(1.0 for r in items if r.outcome == "damaged") / n,
        "slip_rate": sum(1.0 for r in items if r.outcome == "slipped") / n,
        "fail_rate": sum(1.0 for r in items if r.outcome in ("failed", "aborted")) / n,
        "mean_peak_force": float(np.mean([r.peak_force_n for r in items])),
        "mean_infer_ms": float(np.mean([r.mean_infer_ms for r in items])),
    }


def generate_real_eval_report(
    records: Sequence[RealTrialRecord],
    output_dir: str | Path,
    exclude_dry_run: bool = True,
) -> tuple[Path, Path]:
    """Generate ``real_eval_summary.md`` and ``real_eval_summary.json`` from trial logs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    active = [r for r in records if not (exclude_dry_run and r.dry_run)]
    policies = sorted({r.policy_name for r in active})
    objects = sorted({r.object_name for r in active})

    summary_by_policy: dict[str, dict[str, float]] = {}
    summary_by_object: dict[str, dict[str, dict[str, float]]] = {}

    for pol in policies:
        sub = [r for r in active if r.policy_name == pol]
        summary_by_policy[pol] = _aggregate_records(sub)

    for obj in objects:
        summary_by_object[obj] = {}
        for pol in policies:
            sub = [r for r in active if r.object_name == obj and r.policy_name == pol]
            if sub:
                summary_by_object[obj][pol] = _aggregate_records(sub)

    json_path = out / "real_eval_summary.json"
    json_path.write_text(
        json.dumps(
            {
                "total_trials": len(active),
                "by_policy": summary_by_policy,
                "by_object": summary_by_object,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Real-Hardware Generalization Evaluation Summary (XTac-UMI G1)",
        "",
        f"Total valid real trials: **{len(active)}**",
        "",
        "## Overall by Policy",
        "",
        "| Policy | Trials | Success Rate | Damage Rate | Slip Rate | Mean Peak Force | Mean Infer (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pol in policies:
        m = summary_by_policy[pol]
        lines.append(
            f"| `{pol}` | {int(m['num_trials'])} | {m['success_rate'] * 100:.1f}% | "
            f"{m['damage_rate'] * 100:.1f}% | {m['slip_rate'] * 100:.1f}% | "
            f"{m['mean_peak_force']:.2f} | {m['mean_infer_ms']:.2f} |"
        )

    for obj in objects:
        lines.extend(
            [
                "",
                f"## Object: `{obj}`",
                "",
                "| Policy | Trials | Success Rate | Damage Rate | Slip Rate | Mean Peak Force |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for pol, m in summary_by_object[obj].items():
            lines.append(
                f"| `{pol}` | {int(m['num_trials'])} | {m['success_rate'] * 100:.1f}% | "
                f"{m['damage_rate'] * 100:.1f}% | {m['slip_rate'] * 100:.1f}% | "
                f"{m['mean_peak_force']:.2f} |"
            )

    md_path = out / "real_eval_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, json_path
