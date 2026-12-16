"""Real-hardware Xense XTac-UMI G1 closed-loop generalization test runner.

Progressive 4-level safety workflow for lab deployment:
  1. --scan          : Zero-motion hardware discovery via xense.taccap.scan_grippers().
  2. --check-sensors : Read-only sensor & orientation check (saves sensor_check.png, motor OFF).
  3. --dry-run       : Live 30 Hz sensor + policy inference check (motor OFF, never commands).
  4. Real trials     : 30 Hz closed-loop grasp -> lift/disturb hold -> smooth release -> log & report.
"""

from __future__ import annotations

import argparse
import select
import sys
import time
from pathlib import Path

from tactile_grasping.control import (
    BaseGraspPolicy,
    ClosedLoopGraspController,
    ControlConfig,
    ForceThresholdPolicy,
    LearnedPolicyAdapter,
    OpenLoopClosePolicy,
    RealOutcome,
    SafetyConfig,
    XenseHardwareBackend,
    XenseHardwareConfig,
    append_trial_record,
    build_trial_record,
    generate_real_eval_report,
    load_trial_records,
    save_sensor_check_figure,
    save_trial_plot,
    scan_available_grippers,
)


def _parse_sensor_id(raw: str) -> str | int:
    text = raw.strip()
    return int(text) if text.isdigit() else text


def _stdin_enter_pressed() -> bool:
    """Non-blocking check whether the user pressed ENTER on stdin (POSIX)."""
    try:
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if ready:
            sys.stdin.readline()
            return True
    except Exception:
        return False
    return False


def _prompt_outcome() -> tuple[RealOutcome, str]:
    mapping: dict[str, RealOutcome] = {
        "s": "success",
        "success": "success",
        "d": "damaged",
        "damaged": "damaged",
        "l": "slipped",
        "slipped": "slipped",
        "f": "failed",
        "failed": "failed",
        "a": "aborted",
        "aborted": "aborted",
    }
    while True:
        raw = input("  Outcome [s=success / d=damaged / l=slipped / f=failed / a=aborted]: ").strip().lower()
        if raw in mapping:
            notes = input("  Optional notes (press ENTER to skip): ").strip()
            return mapping[raw], notes
        print("  Invalid choice. Please enter s, d, l, f, or a.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-hardware Xense XTac-UMI G1 adaptive grasping & generalization runner."
    )

    # Diagnostic / offline modes
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Scan connected XTac-UMI G1 grippers (zero motion) and exit.",
    )
    parser.add_argument(
        "--check-sensors",
        action="store_true",
        help="Read 30 frames from sensors (motor OFF), print diagnostics, save sensor_check.png.",
    )
    parser.add_argument(
        "--summarize-only",
        type=Path,
        default=None,
        help="Regenerate real_eval_summary.md/.json from an existing JSONL log without hardware.",
    )

    # Hardware connection options
    parser.add_argument("--side", choices=("left", "right"), default="right", help="Gripper side.")
    parser.add_argument(
        "--mcu-device",
        type=str,
        default=None,
        help="Explicit serial device path (e.g. /dev/ttyUSB0). Auto-discovered if omitted.",
    )
    parser.add_argument(
        "--left-sensor",
        type=str,
        default="0",
        help="Left fingertip Xense sensor SN (e.g. OP000064) or camera index.",
    )
    parser.add_argument(
        "--right-sensor",
        type=str,
        default="1",
        help="Right fingertip Xense sensor SN or camera index.",
    )
    parser.add_argument(
        "--swap-fingers",
        action="store_true",
        help="Swap left and right tactile sensor IDs if USB indices are inverted.",
    )
    parser.add_argument(
        "--image-rotate",
        choices=("auto_ccw90", "auto_cw90", "none", "cw90", "ccw90", "180"),
        default="auto_ccw90",
        help="Rotation aligning xensesdk Rectify frames with TacVerse landscape (400x700) training data.",
    )
    parser.add_argument(
        "--no-bgr-to-rgb",
        action="store_true",
        help="Disable BGR->RGB channel conversion (keep enabled for standard xensesdk Rectify).",
    )
    parser.add_argument(
        "--sensor-only",
        action="store_true",
        help="Connect only tactile sensors without opening FollowerGripper (useful with --check-sensors/--dry-run).",
    )

    # Policy options
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to a trained policy checkpoint (best.pt). Supports all 7 architectures.",
    )
    parser.add_argument(
        "--baseline",
        choices=("force_threshold", "open_loop_blind"),
        default=None,
        help="Run a built-in rule-based baseline instead of a learned checkpoint.",
    )
    parser.add_argument(
        "--policy-name",
        type=str,
        default=None,
        help="Custom label for this policy in logs and reports.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Torch device (auto/cpu/cuda).")
    parser.add_argument(
        "--force-scale",
        type=float,
        default=1.0,
        help="Optional linear multiplier on 12D force input (1.0 on real Xense sensors).",
    )

    # Experiment & closed-loop parameters
    parser.add_argument(
        "--object-name",
        type=str,
        default="unseen_object",
        help="Object name logged for generalization analysis (e.g. raw_egg, paper_cup, sponge).",
    )
    parser.add_argument(
        "--object-category",
        type=str,
        default="unseen",
        help="Object category (e.g. seen_egg, unseen_fragile, unseen_soft, unseen_rigid).",
    )
    parser.add_argument("--trials", type=int, default=5, help="Number of grasp trials to execute.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run live 30 Hz sensor + policy inference loop WITHOUT enabling motor or moving gripper.",
    )
    parser.add_argument("--hz", type=float, default=30.0, help="Closed-loop control frequency (Hz).")
    parser.add_argument(
        "--initial-open",
        type=float,
        default=0.85,
        help="Normalized open aperture [0..1] used for calibration and release.",
    )
    parser.add_argument(
        "--calibration-frames",
        type=int,
        default=10,
        help="Idle unloaded frames used to estimate force zero-bias and tactile reference image.",
    )
    parser.add_argument(
        "--grasp-seconds",
        type=float,
        default=4.0,
        help="Max duration (s) for approach + contact braking before entering hold phase.",
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=3.0,
        help="Closed-loop hold duration (s) for lifting/disturbance slip check (or press ENTER early).",
    )
    parser.add_argument(
        "--approach-mode",
        choices=("pre_contact_assist", "policy_only"),
        default="pre_contact_assist",
        help="Whether to gently close until initial contact (>=0.15) before handing over to policy.",
    )
    parser.add_argument(
        "--approach-step",
        type=float,
        default=0.006,
        help="Normalized closing step per 30 Hz tick during pre_contact_assist.",
    )
    parser.add_argument(
        "--action-mode",
        choices=("first_step", "temporal_ensemble"),
        default="first_step",
        help="How multi-step policy action chunks are aggregated.",
    )
    parser.add_argument(
        "--anchor-mode",
        choices=("commanded", "measured"),
        default="commanded",
        help="Anchor mode for relative delta_w (commanded recommended for ImpedanceController).",
    )

    # Hardware safety limits (ON by default on real hardware!)
    parser.add_argument("--pos-min", type=float, default=0.02, help="Min safe aperture [0..1].")
    parser.add_argument("--pos-max", type=float, default=0.98, help="Max safe aperture [0..1].")
    parser.add_argument(
        "--max-close-step",
        type=float,
        default=0.015,
        help="Max normalized closing increment per tick (safety velocity cap).",
    )
    parser.add_argument(
        "--max-open-step",
        type=float,
        default=0.020,
        help="Max normalized opening increment per tick.",
    )
    parser.add_argument(
        "--soft-force-limit",
        type=float,
        default=4.0,
        help="Contact force threshold blocking further closing when force guard is enabled.",
    )
    parser.add_argument(
        "--hard-force-limit",
        type=float,
        default=6.0,
        help="Contact force threshold triggering active opening relief when force guard is enabled.",
    )
    parser.add_argument(
        "--no-force-guard",
        action="store_true",
        help="Disable software over-force guard (NOT recommended on fragile objects; firmware limits still apply).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "real_eval",
        help="Directory for JSONL logs, per-trial .npz traces, plots, and summary reports.",
    )
    return parser.parse_args()


def _load_policy(args: argparse.Namespace) -> tuple[BaseGraspPolicy, str, str | None]:
    if args.checkpoint is not None:
        adapter = LearnedPolicyAdapter.from_checkpoint(
            checkpoint_path=args.checkpoint,
            device=args.device,
            name=args.policy_name,
            force_scale=args.force_scale,
        )
        return adapter, adapter.policy.config.arch, str(args.checkpoint)

    if args.baseline == "force_threshold":
        pol = ForceThresholdPolicy(name=args.policy_name or "force_threshold")
        return pol, "rule_force_threshold", None

    if args.baseline == "open_loop_blind":
        pol = OpenLoopClosePolicy(
            target_pos=0.25, close_step=0.008, name=args.policy_name or "open_loop_blind"
        )
        return pol, "rule_open_loop", None

    raise SystemExit("Please specify either --checkpoint <best.pt> or --baseline <name>.")


def _run_sensor_check(args: argparse.Namespace) -> None:
    hw_cfg = XenseHardwareConfig(
        side=args.side,
        mcu_device=args.mcu_device,
        left_sensor_id=_parse_sensor_id(args.left_sensor),
        right_sensor_id=_parse_sensor_id(args.right_sensor),
        read_tactile_images=True,
        swap_fingers=args.swap_fingers,
        bgr_to_rgb=not args.no_bgr_to_rgb,
        image_rotate=args.image_rotate,
        dry_run=True,
        sensor_only=args.sensor_only,
    )
    print("Running read-only sensor check (motor OFF)...")
    with XenseHardwareBackend(hw_cfg) as backend:
        t0 = time.monotonic()
        last_obs = None
        for idx in range(30):
            obs = backend.get_observation()
            last_obs = obs
            if idx % 10 == 0 or idx == 29:
                shape_l = obs.tactile_left.shape if obs.tactile_left is not None else None
                shape_r = obs.tactile_right.shape if obs.tactile_right is not None else None
                print(
                    f"  [frame {idx + 1:2d}/30] w={obs.gripper_pos:.3f} | "
                    f"|F_L|={obs.left_force_mag:.3f} |F_R|={obs.right_force_mag:.3f} | "
                    f"img_L={shape_l} img_R={shape_r}"
                )
            time.sleep(1.0 / args.hz)
        elapsed = max(time.monotonic() - t0, 1e-6)
        print(f"Observed loop rate: {30.0 / elapsed:.1f} Hz")
        if last_obs is not None:
            fig_path = save_sensor_check_figure(last_obs, args.output_dir / "sensor_check.png")
            print(f"Saved visual orientation & force diagnostic to: {fig_path}")
            print("Verify left/right images are landscape (H < W) and match finger sides before grasping.")


def main() -> None:
    args = parse_args()

    if args.summarize_only is not None:
        records = load_trial_records(args.summarize_only)
        md_path, json_path = generate_real_eval_report(records, args.output_dir)
        print(f"Regenerated summary from {len(records)} records:\n  - {md_path}\n  - {json_path}")
        return

    if args.scan:
        found = scan_available_grippers()
        if not found:
            print("No XTac-UMI G1 grippers detected.")
        else:
            print(f"Detected {len(found)} gripper(s):")
            for item in found:
                print(
                    f"  side={item['side']:5s} | role={item['role']:15s} | "
                    f"sn={item['firmware_sn']} | device={item['mcu_device']}"
                )
        return

    if args.check_sensors:
        _run_sensor_check(args)
        return

    policy, policy_arch, ckpt_str = _load_policy(args)
    needs_images = policy.uses_tactile_images
    hw_cfg = XenseHardwareConfig(
        side=args.side,
        mcu_device=args.mcu_device,
        left_sensor_id=_parse_sensor_id(args.left_sensor),
        right_sensor_id=_parse_sensor_id(args.right_sensor),
        read_tactile_images=needs_images,
        swap_fingers=args.swap_fingers,
        bgr_to_rgb=not args.no_bgr_to_rgb,
        image_rotate=args.image_rotate,
        dry_run=args.dry_run,
        sensor_only=args.sensor_only,
        open_on_close=not args.dry_run,
        open_on_close_target=args.initial_open,
    )

    safety_cfg = SafetyConfig(
        pos_min=args.pos_min,
        pos_max=args.pos_max,
        max_close_step=args.max_close_step,
        max_open_step=args.max_open_step,
        anchor_mode=args.anchor_mode,
        enable_force_guard=not args.no_force_guard,
        soft_force_limit=args.soft_force_limit,
        hard_force_limit=args.hard_force_limit,
    )
    grasp_steps = max(1, int(round(args.grasp_seconds * args.hz)))
    hold_steps = max(1, int(round(args.hold_seconds * args.hz)))
    ctrl_cfg = ControlConfig(
        control_hz=args.hz,
        realtime=True,
        max_steps=grasp_steps,
        calibration_frames=args.calibration_frames,
        action_mode=args.action_mode,
        safety=safety_cfg,
        approach_mode=args.approach_mode,
        approach_close_step=args.approach_step,
        stop_when_settled=True,
    )

    print(
        f"\nPolicy: {policy.name} (arch={policy_arch}, H={policy.history_len}, "
        f"horizon={policy.horizon}, images={needs_images})"
    )
    print(
        f"Mode: {'DRY-RUN (motor OFF)' if args.dry_run else 'REAL HARDWARE (motor ON)'} | "
        f"Object: {args.object_name} ({args.object_category}) | "
        f"Force guard: {'ON' if safety_cfg.enable_force_guard else 'OFF'}"
    )
    if not args.dry_run:
        confirm = input("Confirm hardware workspace is clear and press ENTER to enable motor ('q' to abort): ")
        if confirm.strip().lower() == "q":
            print("Aborted before enabling motor.")
            return

    jsonl_path = args.output_dir / "real_eval_log.jsonl"
    period = 1.0 / args.hz

    with XenseHardwareBackend(hw_cfg) as backend:
        controller = ClosedLoopGraspController(backend=backend, policy=policy, config=ctrl_cfg)

        for trial_idx in range(1, args.trials + 1):
            trial_id = (
                f"{policy.name}_{args.object_name}_t{trial_idx:02d}_{int(time.time())}"
            ).replace("/", "_").replace(" ", "_")
            print(f"\n=== Trial {trial_idx}/{args.trials} ({trial_id}) ===")

            # 1. Open gripper smoothly for unloaded calibration
            if not args.dry_run:
                backend.move_smooth(args.initial_open, duration_s=0.8, hz=args.hz)
            ready = input("  Keep fingers unloaded, press ENTER to calibrate ('q' to stop session): ")
            if ready.strip().lower() == "q":
                break

            controller.reset()
            controller.calibrate()
            print(
                f"  Calibrated bias |F_L|={float((controller.history.force_bias_left[:3] ** 2).sum() ** 0.5):.3f}, "
                f"|F_R|={float((controller.history.force_bias_right[:3] ** 2).sum() ** 0.5):.3f}"
            )

            # 2. Place object and start 30 Hz closed-loop grasp
            go = input("  Place object between fingertips and press ENTER to start closed-loop grasp: ")
            if go.strip().lower() == "q":
                break

            aborted = False
            try:
                t_loop = time.monotonic()
                for tick in range(grasp_steps):
                    rec = controller.step_once()
                    if tick % 10 == 0 or controller.is_settled:
                        print(
                            f"    [grasp {tick:3d}] state={rec.state:11s} w={rec.gripper_pos:.3f}->"
                            f"{rec.target_pos:.3f} dw={rec.applied_delta_w:+.4f} "
                            f"|F|={rec.contact_force:.2f} infer={rec.inference_ms:.1f}ms "
                            f"flags={rec.safety_flags}"
                        )
                    if controller.is_settled:
                        print("  -> Grasp settled (HOLDING). Lift/disturb object now (press ENTER early to release).")
                        break
                    rem = (t_loop + (tick + 1) * period) - time.monotonic()
                    if rem > 0.0:
                        time.sleep(rem)

                # 3. Continue 30 Hz closed-loop during lift / slip test
                t_hold = time.monotonic()
                for htick in range(hold_steps):
                    if _stdin_enter_pressed():
                        break
                    rec = controller.step_once()
                    if htick % 15 == 0:
                        print(
                            f"    [hold  {htick:3d}] w={rec.gripper_pos:.3f}->{rec.target_pos:.3f} "
                            f"|F|={rec.contact_force:.2f} flags={rec.safety_flags}"
                        )
                    rem = (t_hold + (htick + 1) * period) - time.monotonic()
                    if rem > 0.0:
                        time.sleep(rem)

                controller.trace.final_state = "COMPLETED"
            except KeyboardInterrupt:
                print("\n  [!] Interrupted by user — releasing gripper safely.")
                controller.trace.final_state = "ABORTED"
                aborted = True
            finally:
                if not args.dry_run:
                    backend.move_smooth(args.initial_open, duration_s=0.8, hz=args.hz)

            # 4. Save trace, plot, and outcome record
            trace_path = controller.trace.save_npz(args.output_dir / "traces" / f"{trial_id}.npz")
            plot_path = save_trial_plot(
                controller.trace,
                args.output_dir / "plots" / f"{trial_id}.png",
                title=f"{policy.name} on {args.object_name} ({'dry-run' if args.dry_run else 'real'})",
                control_hz=args.hz,
                soft_force_limit=safety_cfg.soft_force_limit if safety_cfg.enable_force_guard else None,
                hard_force_limit=safety_cfg.hard_force_limit if safety_cfg.enable_force_guard else None,
            )

            if aborted:
                outcome: RealOutcome = "aborted"
                notes = "user_interrupt"
            elif args.dry_run:
                outcome = "success"
                notes = "dry_run"
            else:
                outcome, notes = _prompt_outcome()

            record = build_trial_record(
                trial_id=trial_id,
                policy_name=policy.name,
                policy_arch=policy_arch,
                checkpoint_path=ckpt_str,
                object_name=args.object_name,
                object_category=args.object_category,
                outcome=outcome,
                trace=controller.trace,
                dry_run=args.dry_run,
                notes=notes,
                trace_file=str(trace_path),
            )
            append_trial_record(jsonl_path, record)
            print(
                f"  Saved trial log -> {jsonl_path} | plot -> {plot_path} | "
                f"peak_F={record.peak_force_n:.2f} infer={record.mean_infer_ms:.2f}ms"
            )

    all_records = load_trial_records(jsonl_path)
    if all_records:
        md_path, json_path = generate_real_eval_report(all_records, args.output_dir)
        print(f"\nUpdated summary report:\n  - {md_path}\n  - {json_path}")


if __name__ == "__main__":
    main()
