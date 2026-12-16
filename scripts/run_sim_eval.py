"""CLI benchmark runner for closed-loop adaptive grasping in MuJoCo."""

from __future__ import annotations

import argparse
from pathlib import Path

from tactile_grasping.control import (
    BaseGraspPolicy,
    ControlConfig,
    ForceThresholdPolicy,
    LearnedPolicyAdapter,
    OpenLoopClosePolicy,
    SafetyConfig,
)
from tactile_grasping.sim import (
    ALL_OBJECT_TYPES,
    ObjectType,
    SimConfig,
    run_sim_benchmark,
    save_benchmark_outputs,
)


def _parse_checkpoint_spec(raw: str) -> tuple[str | None, Path]:
    if "=" in raw:
        name, path_str = raw.split("=", 1)
        return name.strip() or None, Path(path_str.strip())
    return None, Path(raw.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MuJoCo closed-loop adaptive grasping evaluation across stiffness classes."
    )
    parser.add_argument(
        "--gripper-model",
        choices=("xtac_umi_g1", "simple"),
        default="xtac_umi_g1",
        help="MuJoCo gripper model: official XTac-UMI G1 RS00 MJCF (default) or simple fallback.",
    )
    parser.add_argument(
        "--side",
        choices=("left", "right"),
        default="right",
        help="Which official RS00 slave hand model to load when --gripper-model xtac_umi_g1.",
    )
    parser.add_argument(
        "--objects",
        nargs="+",
        choices=ALL_OBJECT_TYPES,
        default=list(ALL_OBJECT_TYPES),
        help="Object stiffness classes to evaluate.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=10,
        help="Number of randomized trials per object class.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=100,
        help="Base random seed for deterministic multi-trial comparison.",
    )
    parser.add_argument(
        "--no-randomize",
        action="store_true",
        help="Use canonical (non-randomized) object dimensions and masses.",
    )
    parser.add_argument(
        "--include-baselines",
        nargs="*",
        choices=("open_loop_blind", "force_threshold"),
        default=["open_loop_blind", "force_threshold"],
        help="Built-in rule-based baselines to include alongside checkpoints.",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="Learned policy checkpoint as 'path/to/best.pt' or 'label=path/to/best.pt' (repeatable).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device for learned checkpoints (auto/cpu/cuda).",
    )
    parser.add_argument(
        "--force-scale",
        type=float,
        default=1.0,
        help="Multiplicative scale converting sim force (N) to policy training force scale.",
    )
    parser.add_argument(
        "--action-mode",
        choices=("first_step", "temporal_ensemble"),
        default="first_step",
        help="How multi-step action chunks are converted into single-step targets.",
    )
    parser.add_argument(
        "--anchor-mode",
        choices=("measured", "commanded"),
        default="commanded",
        help="Whether relative delta_w anchors to previous command (default) or measured aperture.",
    )
    parser.add_argument(
        "--approach-mode",
        choices=("policy_only", "pre_contact_assist"),
        default="policy_only",
        help="Optional gentle pre-contact approach before handing over to the policy.",
    )
    parser.add_argument(
        "--enable-force-guard",
        action="store_true",
        help="Enable hard over-force safety guard (off by default to expose raw policy overclose).",
    )
    parser.add_argument(
        "--soft-force-limit",
        type=float,
        default=2.2,
        help="Soft contact force limit (N) when --enable-force-guard is set.",
    )
    parser.add_argument(
        "--hard-force-limit",
        type=float,
        default=3.0,
        help="Hard contact force relief threshold (N) when --enable-force-guard is set.",
    )
    parser.add_argument(
        "--lock-during-lift",
        action="store_true",
        help="Freeze gripper target during lift instead of keeping 30 Hz closed-loop active.",
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Render representative MP4 videos (trial 0 per policy/object) via MuJoCo EGL.",
    )
    parser.add_argument(
        "--video-stride",
        type=int,
        default=2,
        help="Render every N control steps when --record-video is enabled (2 = 15 fps real-time).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "sim_eval",
        help="Directory to write sim_report.md, sim_report.json, plots, and optional videos.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    policies: list[BaseGraspPolicy] = []
    if "open_loop_blind" in args.include_baselines:
        policies.append(OpenLoopClosePolicy(target_pos=0.25, close_step=0.01))
    if "force_threshold" in args.include_baselines:
        policies.append(ForceThresholdPolicy())

    for spec in args.checkpoint:
        label, ckpt_path = _parse_checkpoint_spec(spec)
        policies.append(
            LearnedPolicyAdapter.from_checkpoint(
                checkpoint_path=ckpt_path,
                device=args.device,
                name=label,
                force_scale=args.force_scale,
            )
        )

    if not policies:
        raise SystemExit("No policies selected. Enable --include-baselines or pass --checkpoint.")

    safety_cfg = SafetyConfig(
        anchor_mode=args.anchor_mode,
        enable_force_guard=args.enable_force_guard,
        soft_force_limit=args.soft_force_limit,
        hard_force_limit=args.hard_force_limit,
    )
    control_cfg = ControlConfig(
        action_mode=args.action_mode,
        approach_mode=args.approach_mode,
        safety=safety_cfg,
    )
    sim_cfg = SimConfig(gripper_model=args.gripper_model, gripper_side=args.side)
    object_types: tuple[ObjectType, ...] = tuple(args.objects)

    summaries, outcomes, representative = run_sim_benchmark(
        policies=policies,
        object_types=object_types,
        num_trials=args.trials,
        base_seed=args.seed,
        randomize=not args.no_randomize,
        sim_config=sim_cfg,
        control_config=control_cfg,
        keep_closed_loop_during_lift=not args.lock_during_lift,
        record_representative_video=args.record_video,
        video_stride=args.video_stride,
    )

    out_dir = save_benchmark_outputs(
        output_dir=args.output_dir,
        summaries=summaries,
        outcomes=outcomes,
        representative=representative,
        object_types=object_types,
        fps=int(round(sim_cfg.control_hz)),
        video_fps=max(1, int(round(sim_cfg.control_hz / max(1, args.video_stride)))),
    )

    print(f"\nSaved simulation benchmark outputs to: {out_dir}")
    for s in summaries:
        print(
            f"  [{s.policy_name}] success={s.success_rate * 100:5.1f}% | "
            f"damage={s.damage_rate * 100:5.1f}% | slip={s.slip_rate * 100:5.1f}% | "
            f"mean_peak_F={s.mean_peak_force_n:.2f} N"
        )


if __name__ == "__main__":
    main()
