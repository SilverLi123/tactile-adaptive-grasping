"""End-to-end grasp-and-lift closed-loop runner, batch benchmark, and visualization."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import av
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tactile_grasping.control.closed_loop import (
    ClosedLoopGraspController,
    ControlConfig,
    ControlTrace,
)
from tactile_grasping.control.interfaces import BaseGraspPolicy
from tactile_grasping.sim.mujoco_env import EpisodeOutcome, MuJoCoGraspEnv, SimConfig
from tactile_grasping.sim.scene import ObjectType

ALL_OBJECT_TYPES: tuple[ObjectType, ...] = ("rigid_block", "fragile_egg", "soft_bread")


@dataclass(frozen=True)
class EpisodeResult:
    """Combined physical outcome, control telemetry, and optional rendered frames."""

    outcome: EpisodeOutcome
    trace: ControlTrace
    frames: list[np.ndarray]


@dataclass(frozen=True)
class PolicySimSummary:
    """Aggregated closed-loop metrics for one policy across trials."""

    policy_name: str
    num_trials: int
    success_rate: float
    damage_rate: float
    slip_rate: float
    mean_peak_force_n: float
    mean_lift_gain_m: float
    by_object: dict[str, dict[str, float]]


def run_grasp_and_lift_episode(
    env: MuJoCoGraspEnv,
    policy: BaseGraspPolicy,
    object_type: ObjectType = "fragile_egg",
    seed: int = 0,
    randomize: bool = True,
    control_config: ControlConfig | None = None,
    grasp_max_steps: int = 90,
    lift_steps: int = 30,
    hold_steps: int = 20,
    keep_closed_loop_during_lift: bool = True,
    record_video: bool = False,
    video_stride: int = 2,
    camera: str = "front",
) -> EpisodeResult:
    """Execute full 5-stage workflow: calibrate -> approach/grasp -> closed-loop lift -> evaluate."""
    env.reset(object_type=object_type, seed=seed, randomize=randomize)

    cfg = control_config or ControlConfig()
    controller = ClosedLoopGraspController(backend=env, policy=policy, config=cfg)
    controller.reset()
    controller.calibrate()

    stride = max(1, int(video_stride))
    frames: list[np.ndarray] = []
    frame_tick = 0
    if record_video:
        frames.append(env.render(camera=camera))

    # Stages 1–2: Approach, contact braking, and settling
    for _ in range(grasp_max_steps):
        controller.step_once()
        frame_tick += 1
        if record_video and (frame_tick % stride == 0):
            frames.append(env.render(camera=camera))
        if controller.is_settled:
            break

    # Stage 3: Smooth vertical lift + airborne hover (closed-loop remains active by default)
    target_lift = env.config.lift_height_m
    total_lift_phase = lift_steps + hold_steps
    for idx in range(total_lift_phase):
        frac = min(1.0, (idx + 1) / max(lift_steps, 1))
        env.set_lift_target(target_lift * frac)
        if keep_closed_loop_during_lift:
            controller.step_once()
        else:
            if controller.last_target_pos is not None:
                env.send_target(controller.last_target_pos)
            env.step()
        frame_tick += 1
        if record_video and (frame_tick % stride == 0 or idx + 1 == total_lift_phase):
            frames.append(env.render(camera=camera))

    controller.trace.final_state = "COMPLETED"
    outcome = env.evaluate_outcome(
        policy_name=policy.name,
        seed=seed,
        settled_step=controller.trace.settled_step,
        total_steps=len(controller.trace),
    )
    return EpisodeResult(outcome=outcome, trace=controller.trace, frames=frames)


def summarize_outcomes(policy_name: str, outcomes: Sequence[EpisodeOutcome]) -> PolicySimSummary:
    """Aggregate success, damage, slip, and peak force across trials and object types."""
    if not outcomes:
        raise ValueError("Cannot summarize empty outcome sequence.")

    def _agg(items: Sequence[EpisodeOutcome]) -> dict[str, float]:
        n = float(len(items))
        return {
            "num_trials": n,
            "success_rate": sum(1.0 for o in items if o.success) / n,
            "damage_rate": sum(1.0 for o in items if o.damaged) / n,
            "slip_rate": sum(1.0 for o in items if o.slipped) / n,
            "mean_peak_force_n": float(np.mean([o.peak_force_n for o in items])),
            "mean_lift_gain_m": float(np.mean([o.lift_gain_m for o in items])),
        }

    overall = _agg(outcomes)
    by_obj: dict[str, dict[str, float]] = {}
    for obj_type in sorted({o.object_type for o in outcomes}):
        subset = [o for o in outcomes if o.object_type == obj_type]
        by_obj[obj_type] = _agg(subset)

    return PolicySimSummary(
        policy_name=policy_name,
        num_trials=len(outcomes),
        success_rate=overall["success_rate"],
        damage_rate=overall["damage_rate"],
        slip_rate=overall["slip_rate"],
        mean_peak_force_n=overall["mean_peak_force_n"],
        mean_lift_gain_m=overall["mean_lift_gain_m"],
        by_object=by_obj,
    )


def run_sim_benchmark(
    policies: Sequence[BaseGraspPolicy],
    object_types: Sequence[ObjectType] = ALL_OBJECT_TYPES,
    num_trials: int = 10,
    base_seed: int = 100,
    randomize: bool = True,
    sim_config: SimConfig | None = None,
    control_config: ControlConfig | None = None,
    keep_closed_loop_during_lift: bool = True,
    record_representative_video: bool = False,
    video_stride: int = 2,
) -> tuple[list[PolicySimSummary], list[EpisodeOutcome], dict[tuple[str, str], EpisodeResult]]:
    """Evaluate multiple policies on identical randomized object seeds in MuJoCo."""
    env = MuJoCoGraspEnv(config=sim_config)
    summaries: list[PolicySimSummary] = []
    all_outcomes: list[EpisodeOutcome] = []
    representative: dict[tuple[str, str], EpisodeResult] = {}

    try:
        for policy in policies:
            policy_outcomes: list[EpisodeOutcome] = []
            for obj_idx, obj_type in enumerate(object_types):
                for trial in range(num_trials):
                    seed = base_seed + obj_idx * 1000 + trial
                    want_video = record_representative_video and trial == 0
                    res = run_grasp_and_lift_episode(
                        env=env,
                        policy=policy,
                        object_type=obj_type,
                        seed=seed,
                        randomize=randomize,
                        control_config=control_config,
                        keep_closed_loop_during_lift=keep_closed_loop_during_lift,
                        record_video=want_video,
                        video_stride=video_stride,
                    )
                    policy_outcomes.append(res.outcome)
                    all_outcomes.append(res.outcome)
                    if trial == 0:
                        representative[(policy.name, obj_type)] = res
            summaries.append(summarize_outcomes(policy.name, policy_outcomes))
    finally:
        env.close()

    return summaries, all_outcomes, representative


def save_video_mp4(frames: Sequence[np.ndarray], path: str | Path, fps: int = 30) -> Path:
    """Encode RGB ``uint8`` frames to an H.264 MP4 video using PyAV."""
    if not frames:
        raise ValueError("Cannot save video with zero frames.")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]

    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.codec_context.width = w
        stream.codec_context.height = h
        stream.codec_context.pix_fmt = "yuv420p"
        for frame in frames:
            av_frame = av.VideoFrame.from_ndarray(np.asarray(frame, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return out_path


def save_benchmark_outputs(
    output_dir: str | Path,
    summaries: Sequence[PolicySimSummary],
    outcomes: Sequence[EpisodeOutcome],
    representative: dict[tuple[str, str], EpisodeResult],
    object_types: Sequence[ObjectType],
    fps: int = 30,
    video_fps: int | None = None,
) -> Path:
    """Save ``sim_report.md``, ``sim_report.json``, comparison plot, and optional MP4 videos."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. JSON
    payload = {
        "summaries": [asdict(s) for s in summaries],
        "outcomes": [asdict(o) for o in outcomes],
    }
    (out / "sim_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Markdown report
    lines = [
        "# MuJoCo Closed-Loop Adaptive Grasping Benchmark",
        "",
        "## Overall Summary",
        "",
        "| Policy | Trials | Success Rate | Damage Rate | Slip Rate | Mean Peak Force (N) | Mean Lift Gain (m) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.policy_name}` | {s.num_trials} | {s.success_rate * 100:.1f}% | "
            f"{s.damage_rate * 100:.1f}% | {s.slip_rate * 100:.1f}% | "
            f"{s.mean_peak_force_n:.2f} | {s.mean_lift_gain_m:.3f} |"
        )

    for obj_type in object_types:
        lines.extend(
            [
                "",
                f"## Object: `{obj_type}`",
                "",
                "| Policy | Success Rate | Damage Rate | Slip Rate | Mean Peak Force (N) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for s in summaries:
            m = s.by_object.get(obj_type)
            if m is None:
                continue
            lines.append(
                f"| `{s.policy_name}` | {m['success_rate'] * 100:.1f}% | "
                f"{m['damage_rate'] * 100:.1f}% | {m['slip_rate'] * 100:.1f}% | "
                f"{m['mean_peak_force_n']:.2f} |"
            )

    (out / "sim_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. Grouped bar chart (Success vs Damage vs Slip)
    if summaries:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
        names = [s.policy_name for s in summaries]
        x = np.arange(len(names))
        width = 0.24
        for ax, (metric_key, title) in zip(
            axes,
            [
                ("success_rate", "Success Rate (%) ↑"),
                ("damage_rate", "Damage / Crush Rate (%) ↓"),
                ("slip_rate", "Slip / Drop Rate (%) ↓"),
            ],
        ):
            for idx, obj_type in enumerate(object_types):
                vals = [
                    s.by_object.get(obj_type, {}).get(metric_key, 0.0) * 100.0 for s in summaries
                ]
                offset = (idx - (len(object_types) - 1) / 2.0) * width
                ax.bar(x + offset, vals, width=width, label=obj_type)
            ax.set_title(title)
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=20, ha="right")
            ax.set_ylim(0, 108)
            ax.grid(axis="y", alpha=0.3)
        axes[0].legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "sim_comparison.png", dpi=150)
        plt.close(fig)

    # 4. Representative trajectory plot (aperture & contact force)
    if representative:
        fig, axes = plt.subplots(2, len(object_types), figsize=(4.8 * len(object_types), 6.2), squeeze=False)
        for col, obj_type in enumerate(object_types):
            ax_pos = axes[0, col]
            ax_force = axes[1, col]
            damage_lim: float | None = None
            for s in summaries:
                ep = representative.get((s.policy_name, obj_type))
                if ep is None:
                    continue
                arr = ep.trace.to_arrays()
                t = arr["step"] / float(fps)
                ax_pos.plot(t, arr["gripper_pos"], label=s.policy_name, linewidth=1.6)
                ax_force.plot(t, arr["contact_force"], label=s.policy_name, linewidth=1.6)
                damage_lim = ep.outcome.damage_force_n
            if damage_lim is not None:
                ax_force.axhline(
                    damage_lim, color="red", linestyle="--", linewidth=1.1, label="damage limit"
                )
            ax_pos.set_title(f"{obj_type} — Aperture w")
            ax_pos.set_ylabel("Normalized w")
            ax_pos.set_ylim(-0.02, 1.02)
            ax_pos.grid(alpha=0.3)
            ax_force.set_title(f"{obj_type} — Contact Force")
            ax_force.set_xlabel("Time (s)")
            ax_force.set_ylabel("Force (N)")
            ax_force.grid(alpha=0.3)
        axes[0, 0].legend(loc="best", fontsize=8)
        axes[1, 0].legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "sim_trajectories.png", dpi=150)
        plt.close(fig)

    # 5. Optional videos
    video_dir = out / "videos"
    out_video_fps = max(1, int(video_fps if video_fps is not None else fps))
    for (policy_name, obj_type), ep in representative.items():
        if ep.frames:
            safe_name = policy_name.replace("/", "_").replace(" ", "_")
            save_video_mp4(ep.frames, video_dir / f"{safe_name}_{obj_type}.mp4", fps=out_video_fps)

    return out
