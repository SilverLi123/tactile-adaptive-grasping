"""Lab-bench friendly runner for real Xense XTac-UMI G1 generalization tests.

Supports TWO effortless workflows:
  1) Zero-argument interactive menu:
       .venv/bin/python scripts/run_real_grasp.py
  2) Concise subcommands (auto-reading configs/real_hardware.yaml):
       .venv/bin/python scripts/run_real_grasp.py init
       .venv/bin/python scripts/run_real_grasp.py scan
       .venv/bin/python scripts/run_real_grasp.py check
       .venv/bin/python scripts/run_real_grasp.py dry --model ms_h1_force_gru
       .venv/bin/python scripts/run_real_grasp.py run --model ms_h1_force_gru --preset paper_cup
       .venv/bin/python scripts/run_real_grasp.py report
"""

from __future__ import annotations

import argparse
import select
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from tactile_grasping.control import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_RUNS_DIR,
    OBJECT_PRESET_MAP,
    OBJECT_PRESETS,
    BaseGraspPolicy,
    ClosedLoopGraspController,
    ControlConfig,
    DiagnosticRecorder,
    ForceThresholdPolicy,
    LearnedPolicyAdapter,
    ObjectPreset,
    OpenLoopClosePolicy,
    RealHardwareProfile,
    RealOutcome,
    SafetyConfig,
    XenseHardwareBackend,
    XenseHardwareConfig,
    append_trial_record,
    build_trial_record,
    discover_policies,
    generate_real_eval_report,
    load_hardware_profile,
    load_trial_records,
    probe_xense_sdk_compatibility,
    resolve_model_spec,
    save_hardware_profile,
    save_sensor_check_figure,
    save_trial_plot,
    scan_available_grippers,
)


def _parse_sensor_id(raw: str | int) -> str | int:
    if isinstance(raw, int):
        return raw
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


def _prompt_default(prompt: str, default: str) -> str:
    ans = input(f"{prompt} [{default}]: ").strip()
    return ans if ans else default


def _prompt_yes_no(prompt: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    ans = input(f"{prompt} [{hint}]: ").strip().lower()
    if not ans:
        return default
    return ans in ("y", "yes", "1", "true")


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
        raw = input(
            "  结果记录 [s=成功 / d=捏碎压坏 / l=滑落 / f=未抓起 / a=中止]: "
        ).strip().lower()
        if raw in mapping:
            notes = input("  备注现象（如未刹停/过冲/滑移，直接回车跳过）: ").strip()
            return mapping[raw], notes
        print("  输入无效，请输入 s / d / l / f / a。")


def _instantiate_policy(
    model_spec: str,
    profile: RealHardwareProfile,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    custom_name: str | None = None,
) -> tuple[BaseGraspPolicy, str, str | None]:
    ckpt_path, baseline_key, auto_name = resolve_model_spec(model_spec, runs_dir=runs_dir)
    label = custom_name or auto_name

    if ckpt_path is not None:
        adapter = LearnedPolicyAdapter.from_checkpoint(
            checkpoint_path=ckpt_path,
            device=profile.device,
            name=label,
            force_scale=profile.force_scale,
        )
        return adapter, adapter.policy.config.arch, str(ckpt_path)

    if baseline_key == "force_threshold":
        return ForceThresholdPolicy(name=label), "rule_force_threshold", None
    if baseline_key == "open_loop_blind":
        return (
            OpenLoopClosePolicy(target_pos=0.25, close_step=0.008, name=label),
            "rule_open_loop",
            None,
        )
    raise ValueError(f"Unsupported model spec: {model_spec}")


def _cmd_scan() -> None:
    found = scan_available_grippers()
    if not found:
        print("未检测到连接的 XTac-UMI G1 夹爪。")
        return
    print(f"检测到 {len(found)} 台夹爪设备：")
    for idx, item in enumerate(found, 1):
        print(
            f"  [{idx}] side={item['side']:5s} | role={item['role']:12s} | "
            f"sn={item['firmware_sn']} | device={item['mcu_device']}"
        )


def _cmd_init_config(config_path: Path) -> RealHardwareProfile:
    current = load_hardware_profile(config_path)
    print(f"\n=== 硬件配置向导 ({config_path}) ===")
    try:
        _cmd_scan()
    except Exception as exc:
        print(f"（未检测到 xense.taccap 或无设备在线，将直接手动配置：{exc}）")

    side = _prompt_default("夹爪侧 (right/left)", current.side).lower()
    if side not in ("left", "right"):
        side = current.side
    mcu_raw = _prompt_default(
        "串口路径（留空 auto 自动扫描）", current.mcu_device or "auto"
    )
    mcu_device = None if mcu_raw.lower() in ("", "auto", "none") else mcu_raw
    left_s = _parse_sensor_id(_prompt_default("左指传感器 SN 或编号", str(current.left_sensor)))
    right_s = _parse_sensor_id(_prompt_default("右指传感器 SN 或编号", str(current.right_sensor)))
    swap = _prompt_yes_no("是否互换左右指传感器？", default=current.swap_fingers)
    rot = _prompt_default(
        "触觉图旋转对齐 (auto_ccw90 / auto_cw90 / none / 180)", current.image_rotate
    )
    rec_diag = _prompt_yes_no(
        "实验时默认同步采集完整诊断数据（图像+多步预测+关键帧图）？",
        default=current.record_diagnostics,
    )
    out_dir = _prompt_default("默认实验输出目录", current.output_dir)

    updated = replace(
        current,
        side=side,  # type: ignore[arg-type]
        mcu_device=mcu_device,
        left_sensor=left_s,
        right_sensor=right_s,
        swap_fingers=swap,
        image_rotate=rot,  # type: ignore[arg-type]
        record_diagnostics=rec_diag,
        output_dir=out_dir,
    )
    saved = save_hardware_profile(updated, config_path)
    print(f"已保存硬件配置至: {saved}")
    return updated


def _cmd_check_sensors(profile: RealHardwareProfile, sensor_only: bool = False) -> None:
    print("\n=== [1/2] 只读 SDK 兼容性自检 ===")
    compat = probe_xense_sdk_compatibility()
    print(f"  xense.taccap: {compat['taccap']}")
    print(f"  xensesdk    : {compat['xensesdk']}")
    if not compat["compatible"]:
        print(f"  [!] 检测到缺失或版本不兼容符号: {compat['missing']}")
        if not sensor_only:
            return

    hw_cfg = XenseHardwareConfig(
        side=profile.side,
        mcu_device=profile.mcu_device,
        left_sensor_id=_parse_sensor_id(profile.left_sensor),
        right_sensor_id=_parse_sensor_id(profile.right_sensor),
        read_tactile_images=True,
        swap_fingers=profile.swap_fingers,
        bgr_to_rgb=profile.bgr_to_rgb,
        image_rotate=profile.image_rotate,
        dry_run=True,
        sensor_only=sensor_only,
    )
    print("\n=== [2/2] 只读传感器、开度映射与 30Hz 读帧耗时核验（电机不上电）===")
    with XenseHardwareBackend(hw_cfg) as backend:
        last_obs = None
        read_ms_list: list[float] = []
        w_list: list[float] = []
        for idx in range(30):
            t_read = time.perf_counter()
            obs = backend.get_observation()
            read_ms_list.append((time.perf_counter() - t_read) * 1000.0)
            w_list.append(obs.gripper_pos)
            last_obs = obs
            if idx % 10 == 0 or idx == 29:
                sl = obs.tactile_left.shape if obs.tactile_left is not None else None
                sr = obs.tactile_right.shape if obs.tactile_right is not None else None
                fl_str = ",".join(f"{v:+.2f}" for v in obs.force_left[:3])
                fr_str = ",".join(f"{v:+.2f}" for v in obs.force_right[:3])
                print(
                    f"  [帧 {idx + 1:2d}/30] w={obs.gripper_pos:.3f} | "
                    f"F_L=[{fl_str}] (|{obs.left_force_mag:.2f}|) | "
                    f"F_R=[{fr_str}] (|{obs.right_force_mag:.2f}|) | "
                    f"img={sl}/{sr} | read={read_ms_list[-1]:.1f}ms"
                )
            time.sleep(1.0 / profile.control_hz)

        r_arr = np.array(read_ms_list, dtype=np.float64)
        budget_ms = 1000.0 / profile.control_hz
        p95_ms = float(np.percentile(r_arr, 95))
        print(
            f"开度观测范围: [{min(w_list):.4f}, {max(w_list):.4f}]（应位于归一化 [0=全闭, 1=全开]）"
        )
        print(
            f"单帧传感器读取耗时: mean={r_arr.mean():.1f}ms | p95={p95_ms:.1f}ms | "
            f"max={r_arr.max():.1f}ms（30Hz 周期预算 {budget_ms:.1f}ms）"
        )
        if p95_ms > budget_ms * 0.7:
            print("  [WARN] 传感器读帧耗时接近 30Hz 预算，建议力模型关闭读图或降低控制频率。")
        if last_obs is not None:
            fig_path = save_sensor_check_figure(
                last_obs, Path(profile.output_dir) / "preflight" / "sensor_check.png"
            )
            print(f"已保存图像朝向与受力核验图: {fig_path}")
            print("请确认左右图均为横屏 (H < W) 且与物理左右指一致（否则修改 swap_fingers / image_rotate）。")


def _cmd_report(output_dir: Path, log_path: Path | None = None) -> None:
    jsonl = log_path or (output_dir / "real_eval_log.jsonl")
    records = load_trial_records(jsonl)
    if not records:
        print(f"未在 {jsonl} 找到有效实验记录。")
        return
    md_path, json_path = generate_real_eval_report(records, output_dir)
    print(f"\n已刷新汇总报告：\n  - {md_path}\n  - {json_path}\n")
    print(md_path.read_text(encoding="utf-8"))


def _execute_trial_batch(
    *,
    backend: XenseHardwareBackend,
    policy: BaseGraspPolicy,
    policy_arch: str,
    ckpt_str: str | None,
    object_name: str,
    object_category: str,
    trials: int,
    profile: RealHardwareProfile,
    safety_cfg: SafetyConfig,
    dry_run: bool,
    record_diagnostics: bool,
) -> None:
    output_dir = Path(profile.output_dir)
    jsonl_path = output_dir / "real_eval_log.jsonl"
    grasp_steps = max(1, int(round(profile.grasp_seconds * profile.control_hz)))
    hold_steps = max(1, int(round(profile.hold_seconds * profile.control_hz)))
    period = 1.0 / profile.control_hz

    ctrl_cfg = ControlConfig(
        control_hz=profile.control_hz,
        realtime=True,
        max_steps=grasp_steps,
        calibration_frames=profile.calibration_frames,
        action_mode=profile.action_mode,  # type: ignore[arg-type]
        safety=safety_cfg,
        approach_mode=profile.approach_mode,  # type: ignore[arg-type]
        approach_close_step=profile.approach_step,
        stop_when_settled=True,
    )
    controller = ClosedLoopGraspController(backend=backend, policy=policy, config=ctrl_cfg)
    recorder = DiagnosticRecorder(image_size=ctrl_cfg.image_size) if record_diagnostics else None

    print(
        f"\n>>> 当前策略: {policy.name} ({policy_arch}, H={policy.history_len}, horizon={policy.horizon}) | "
        f"物体: {object_name} ({object_category}) | "
        f"护栏: {'ON' if safety_cfg.enable_force_guard else 'OFF'} "
        f"({safety_cfg.soft_force_limit}/{safety_cfg.hard_force_limit}) | "
        f"诊断采集: {'ON' if record_diagnostics else 'OFF'}"
    )
    if isinstance(policy, LearnedPolicyAdapter) and policy.policy.config.uses_force:
        f_mean = policy.policy.force_mean.detach().cpu().numpy()
        f_std = policy.policy.force_std.detach().cpu().numpy()
        print(
            f"    [力尺度对照] 模型训练期 force_std(L xyz)={np.round(f_std[:3], 3)}, "
            f"(R xyz)={np.round(f_std[6:9], 3)} | force_mean(L xyz)={np.round(f_mean[:3], 3)}"
        )

    for trial_idx in range(1, trials + 1):
        trial_id = (
            f"{policy.name}_{object_name}_t{trial_idx:02d}_{int(time.time())}"
        ).replace("/", "_").replace(" ", "_")
        print(f"\n=== 第 {trial_idx}/{trials} 轮 ({trial_id}) ===")

        if not dry_run:
            backend.move_smooth(profile.initial_open, duration_s=0.8, hz=profile.control_hz)
        ready = input("  保持夹爪空载，按 ENTER 开始标定（输入 q 结束本组）: ")
        if ready.strip().lower() == "q":
            break

        controller.reset()
        controller.calibrate()
        if recorder is not None:
            recorder.reset()
            recorder.set_calibration(
                controller.history.force_bias_left,
                controller.history.force_bias_right,
                ref_left=controller.history.ref_left,
                ref_right=controller.history.ref_right,
            )

        print(
            f"  零偏标定完成: |bias_L|={float((controller.history.force_bias_left[:3] ** 2).sum() ** 0.5):.3f}, "
            f"|bias_R|={float((controller.history.force_bias_right[:3] ** 2).sum() ** 0.5):.3f}"
        )

        go = input("  放入物体后按 ENTER 启动 30Hz 闭环抓取（q 跳过）: ")
        if go.strip().lower() == "q":
            break

        aborted = False
        try:
            t_loop = time.monotonic()
            for tick in range(grasp_steps):
                rec = controller.step_once()
                if recorder is not None and controller.last_observation is not None:
                    recorder.record_step(controller.last_observation, rec)
                if tick % 10 == 0 or controller.is_settled:
                    print(
                        f"    [grasp {tick:3d}] {rec.state:11s} w={rec.gripper_pos:.3f}->"
                        f"{rec.target_pos:.3f} raw_dw={rec.raw_delta_w:+.4f} "
                        f"app_dw={rec.applied_delta_w:+.4f} |F|={rec.contact_force:.2f} "
                        f"({rec.inference_ms:.1f}ms) {rec.safety_flags or ''}"
                    )
                if controller.is_settled:
                    print("  -> 已进入稳态 HOLDING！请提起/轻拉物体测抗滑（提前结束请按 ENTER）...")
                    break
                rem = (t_loop + (tick + 1) * period) - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)

            t_hold = time.monotonic()
            for htick in range(hold_steps):
                if _stdin_enter_pressed():
                    break
                rec = controller.step_once()
                if recorder is not None and controller.last_observation is not None:
                    recorder.record_step(controller.last_observation, rec)
                if htick % 15 == 0:
                    print(
                        f"    [hold  {htick:3d}] w={rec.gripper_pos:.3f}->{rec.target_pos:.3f} "
                        f"|F|={rec.contact_force:.2f} {rec.safety_flags or ''}"
                    )
                rem = (t_hold + (htick + 1) * period) - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)

            controller.trace.final_state = "COMPLETED"
        except KeyboardInterrupt:
            print("\n  [!] 捕获 Ctrl-C：已立即停止闭环（未自动张开，防止凌空摔碎物体）。")
            controller.trace.final_state = "ABORTED"
            aborted = True
        except Exception as exc:
            print(f"\n  [!] 运行异常中止（未自动张开）: {exc}")
            controller.trace.final_state = "ABORTED"
            aborted = True

        # Only auto-open on normal completion; on abort let operator catch object first!
        if not dry_run:
            if not aborted:
                backend.move_smooth(profile.initial_open, duration_s=0.8, hz=profile.control_hz)
            else:
                try:
                    rel = input("  请先托住物体：输入 o 缓慢张开，或直接回车跳过张开: ").strip().lower()
                    if rel == "o":
                        backend.move_smooth(profile.initial_open, duration_s=1.0, hz=profile.control_hz)
                except KeyboardInterrupt:
                    print("\n  跳过张开，准备直接失能退出。")

        arr = controller.trace.to_arrays()
        if arr["loop_ms"].size > 0:
            budget_ms = 1000.0 / profile.control_hz
            overruns = int(np.sum(arr["loop_ms"] > budget_ms))
            p95_loop = float(np.percentile(arr["loop_ms"], 95))
            stale_cnt = sum(1 for r in controller.trace.records if r.is_stale)
            print(
                f"  [实时性统计] loop_ms mean={arr['loop_ms'].mean():.1f} | p95={p95_loop:.1f} | "
                f"max={arr['loop_ms'].max():.1f} | overruns(>{budget_ms:.1f}ms)={overruns}/{arr['loop_ms'].size} | "
                f"stale_holds={stale_cnt}"
            )
            if overruns > 0:
                print("  [WARN] 检测到端到端单步超过 30Hz 周期，建议切 CUDA 推理或适当降低 --hz。")

        trace_path = controller.trace.save_npz(output_dir / "traces" / f"{trial_id}.npz")
        plot_path = save_trial_plot(
            controller.trace,
            output_dir / "plots" / f"{trial_id}.png",
            title=f"{policy.name} on {object_name} ({'dry-run' if dry_run else 'real'})",
            control_hz=profile.control_hz,
            soft_force_limit=safety_cfg.soft_force_limit if safety_cfg.enable_force_guard else None,
            hard_force_limit=safety_cfg.hard_force_limit if safety_cfg.enable_force_guard else None,
        )

        diag_path_str: str | None = None
        if recorder is not None and len(recorder) > 0:
            diag_npz = recorder.save_npz(output_dir / "diagnostics" / f"{trial_id}_diag.npz")
            diag_path_str = str(diag_npz)
            kf_png = recorder.save_keyframes(
                output_dir / "diagnostics" / f"{trial_id}_keyframes.png",
                title=f"Diagnostic Keyframes: {policy.name} on {object_name}",
            )
            kf_msg = f" | keyframes -> {kf_png.name}" if kf_png is not None else ""
            print(f"  诊断数据已保存 -> {diag_npz}{kf_msg}")

        if aborted:
            outcome: RealOutcome = "aborted"
            notes = "user_interrupt"
        elif dry_run:
            outcome = "success"
            notes = "dry_run"
        else:
            outcome, notes = _prompt_outcome()

        record = build_trial_record(
            trial_id=trial_id,
            policy_name=policy.name,
            policy_arch=policy_arch,
            checkpoint_path=ckpt_str,
            object_name=object_name,
            object_category=object_category,
            outcome=outcome,
            trace=controller.trace,
            dry_run=dry_run,
            notes=notes,
            trace_file=str(trace_path),
            diagnostic_file=diag_path_str,
        )
        append_trial_record(jsonl_path, record)
        print(
            f"  已记录: outcome={outcome} | peak_F={record.peak_force_n:.2f} | "
            f"infer={record.mean_infer_ms:.2f}ms | plot -> {plot_path.name}"
        )

    all_records = load_trial_records(jsonl_path)
    if all_records:
        md_path, _ = generate_real_eval_report(all_records, output_dir)
        print(f"  实时汇总表已更新: {md_path}")


def _select_policy_interactive(
    profile: RealHardwareProfile,
    runs_dir: Path = DEFAULT_RUNS_DIR,
) -> tuple[BaseGraspPolicy, str, str | None] | None:
    candidates = discover_policies(runs_dir=runs_dir, include_baselines=True)
    print("\n请选择要测试的策略：")
    for idx, item in enumerate(candidates, 1):
        print(f"  [{idx:2d}] {item.name:24s} ({item.summary_tag})")
    print("  [ c] 手动输入自定义权重路径")
    print("  [ 0] 返回上一级")

    while True:
        choice = input("请输入编号: ").strip().lower()
        if choice == "0":
            return None
        if choice == "c":
            raw_path = input("请输入 best.pt 路径: ").strip()
            try:
                return _instantiate_policy(raw_path, profile, runs_dir=runs_dir)
            except Exception as exc:
                print(f"加载失败: {exc}")
                continue
        if choice.isdigit():
            i = int(choice) - 1
            if 0 <= i < len(candidates):
                chosen = candidates[i]
                spec = str(chosen.checkpoint_path) if chosen.checkpoint_path else str(chosen.baseline_key)
                return _instantiate_policy(spec, profile, runs_dir=runs_dir, custom_name=chosen.name)
        print("编号无效，请重新输入。")


def _select_object_interactive(profile: RealHardwareProfile) -> ObjectPreset | None:
    print("\n请选择测试物体（自动匹配推荐安全力护栏）：")
    for idx, preset in enumerate(OBJECT_PRESETS, 1):
        print(
            f"  [{idx}] {preset.display_name:26s} "
            f"[{preset.category:14s}] 护栏={preset.soft_force_limit:.1f}/{preset.hard_force_limit:.1f}"
        )
    print("  [c] 自定义物体名称与力护栏")
    print("  [0] 返回上一级")

    while True:
        choice = input("请输入编号: ").strip().lower()
        if choice == "0":
            return None
        if choice == "c":
            name = _prompt_default("物体英文短名（如 ceramic_mug）", "custom_object")
            cat = _prompt_default("物体类别（unseen_rigid/unseen_soft/unseen_fragile）", "unseen")
            soft = float(_prompt_default("软过力阻断阈值", str(profile.soft_force_limit)))
            hard = float(_prompt_default("硬过力回退阈值", str(max(soft + 1.0, profile.hard_force_limit))))
            return ObjectPreset(name, name, cat, soft, hard, profile.max_close_step)
        if choice.isdigit():
            i = int(choice) - 1
            if 0 <= i < len(OBJECT_PRESETS):
                return OBJECT_PRESETS[i]
        print("编号无效，请重新输入。")


def _run_interactive_session(
    profile: RealHardwareProfile,
    dry_run: bool,
    runs_dir: Path = DEFAULT_RUNS_DIR,
) -> None:
    pol_bundle = _select_policy_interactive(profile, runs_dir=runs_dir)
    if pol_bundle is None:
        return
    obj_preset = _select_object_interactive(profile)
    if obj_preset is None:
        return

    trials = int(_prompt_default("每组测试轮数", "1" if dry_run else "5"))
    record_diag = _prompt_yes_no(
        "是否同步采集诊断数据（触觉图像序列 + 多步预测 + 关键帧分析图）？",
        default=profile.record_diagnostics,
    )
    use_guard = _prompt_yes_no(
        f"是否开启软件过力安全护栏 ({obj_preset.soft_force_limit}/{obj_preset.hard_force_limit})？",
        default=True,
    )

    if not dry_run:
        confirm = input("确认夹爪工作区安全无障碍，按 ENTER 使能电机（q 取消）: ")
        if confirm.strip().lower() == "q":
            print("已取消，电机未使能。")
            return

    # Enable image reading if diagnostic recording is ON or if user may switch to image models in session
    hw_cfg = XenseHardwareConfig(
        side=profile.side,
        mcu_device=profile.mcu_device,
        left_sensor_id=_parse_sensor_id(profile.left_sensor),
        right_sensor_id=_parse_sensor_id(profile.right_sensor),
        read_tactile_images=record_diag or pol_bundle[0].uses_tactile_images,
        swap_fingers=profile.swap_fingers,
        bgr_to_rgb=profile.bgr_to_rgb,
        image_rotate=profile.image_rotate,
        dry_run=dry_run,
        open_on_close=False,
        open_on_close_target=profile.initial_open,
    )

    with XenseHardwareBackend(hw_cfg) as backend:
        while True:
            policy, policy_arch, ckpt_str = pol_bundle
            if policy.uses_tactile_images and not backend.config.read_tactile_images:
                print("提示：当前会话启动时未开启图像读取，请退出后重新选择图像策略或开启诊断采集。")
                break

            safety_cfg = SafetyConfig(
                pos_min=profile.pos_min,
                pos_max=profile.pos_max,
                max_close_step=obj_preset.max_close_step,
                max_open_step=0.02,
                anchor_mode=profile.anchor_mode,  # type: ignore[arg-type]
                enable_force_guard=use_guard,
                soft_force_limit=obj_preset.soft_force_limit,
                hard_force_limit=obj_preset.hard_force_limit,
            )
            _execute_trial_batch(
                backend=backend,
                policy=policy,
                policy_arch=policy_arch,
                ckpt_str=ckpt_str,
                object_name=obj_preset.key,
                object_category=obj_preset.category,
                trials=trials,
                profile=profile,
                safety_cfg=safety_cfg,
                dry_run=dry_run,
                record_diagnostics=record_diag,
            )

            print("\n本组实验结束，无需重连设备，请选择下一步：")
            print("  [1] 换下一个模型（继续测同一物体）")
            print("  [2] 换下一个物体（继续测当前模型）")
            print("  [3] 打印当前实时汇总报告")
            print("  [0] 结束会话并安全释放夹爪")
            nxt = input("请选择: ").strip()
            if nxt == "1":
                new_pol = _select_policy_interactive(profile, runs_dir=runs_dir)
                if new_pol is not None:
                    pol_bundle = new_pol
            elif nxt == "2":
                new_obj = _select_object_interactive(profile)
                if new_obj is not None:
                    obj_preset = new_obj
            elif nxt == "3":
                _cmd_report(Path(profile.output_dir))
                if not _prompt_yes_no("是否继续下一组实验？", default=True):
                    break
            else:
                break


def _interactive_main_menu(config_path: Path, runs_dir: Path) -> None:
    while True:
        profile = load_hardware_profile(config_path)
        cfg_status = "已加载" if config_path.exists() else "未创建(使用默认)"
        print("\n====================================================")
        print("   XTac-UMI G1 真机泛化评测与模型诊断控制台")
        print("====================================================")
        print(
            f"配置 ({config_path}, {cfg_status}): side={profile.side}, "
            f"L={profile.left_sensor}, R={profile.right_sensor}, "
            f"rotate={profile.image_rotate}, diag={'ON' if profile.record_diagnostics else 'OFF'}"
        )
        print("  [1] 扫描夹爪设备（零动作）")
        print("  [2] 传感器核验（电机不上电，保存 sensor_check.png）")
        print("  [3] Dry-Run 推理验证（电机不上电，手捏测模型刹车）")
        print("  [4] 开始真机泛化实验（点选模型与物体，连续测试）")
        print("  [5] 查看 / 导出当前实验汇总报告")
        print("  [6] 创建 / 修改硬件配置文件")
        print("  [0] 退出")

        choice = input("请选择操作 [0-6]: ").strip()
        try:
            if choice == "1":
                _cmd_scan()
            elif choice == "2":
                _cmd_check_sensors(profile)
            elif choice == "3":
                _run_interactive_session(profile, dry_run=True, runs_dir=runs_dir)
            elif choice == "4":
                _run_interactive_session(profile, dry_run=False, runs_dir=runs_dir)
            elif choice == "5":
                _cmd_report(Path(profile.output_dir))
            elif choice == "6":
                _cmd_init_config(config_path)
            elif choice == "0":
                print("已退出。")
                return
            else:
                print("请输入 0-6 之间的数字。")
        except Exception as exc:
            print(f"\n[错误] {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="XTac-UMI G1 real-hardware runner (run with no args for interactive menu)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to hardware YAML profile (default: configs/real_hardware.yaml).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help="Directory scanned for trained best.pt checkpoints.",
    )

    sub = parser.add_subparsers(dest="command")

    sub.add_parser("init", help="Interactive wizard to create/update configs/real_hardware.yaml.")
    sub.add_parser("scan", help="Zero-motion scan of connected XTac-UMI G1 grippers.")

    p_check = sub.add_parser("check", help="Read-only 30-frame sensor check (saves sensor_check.png).")
    p_check.add_argument("--sensor-only", action="store_true", help="Skip FollowerGripper connection.")

    for cmd_name, help_text in (
        ("dry", "Live 30 Hz sensor + policy inference test with motor OFF."),
        ("run", "Real closed-loop generalization trials with motor ON."),
    ):
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument(
            "--model",
            "-m",
            type=str,
            required=True,
            help="Run folder short name (e.g. ms_h1_force_gru), baseline name, or path to best.pt.",
        )
        p.add_argument("--policy-name", type=str, default=None, help="Optional custom label.")
        p.add_argument(
            "--preset",
            "-p",
            choices=tuple(OBJECT_PRESET_MAP.keys()),
            default=None,
            help="Object stiffness preset (auto-sets category and recommended force guard).",
        )
        p.add_argument("--object-name", "-o", type=str, default=None, help="Custom object name.")
        p.add_argument("--object-category", type=str, default=None, help="Custom object category.")
        p.add_argument(
            "--trials",
            "-n",
            type=int,
            default=1 if cmd_name == "dry" else 5,
            help="Number of trials to execute.",
        )
        p.add_argument(
            "--record-data",
            dest="record_data",
            action="store_true",
            default=None,
            help="Record full diagnostic .npz (images + 6D force + raw chunks) and 4-keyframe strip.",
        )
        p.add_argument(
            "--no-record-data",
            dest="record_data",
            action="store_false",
            help="Disable diagnostic data recording for this run.",
        )
        p.add_argument("--soft-force-limit", type=float, default=None, help="Override soft limit.")
        p.add_argument("--hard-force-limit", type=float, default=None, help="Override hard limit.")
        p.add_argument("--no-force-guard", action="store_true", help="Disable software force guard.")
        p.add_argument("--sensor-only", action="store_true", help="Skip FollowerGripper (dry-run).")
        p.add_argument("--output-dir", type=Path, default=None, help="Override output directory.")

    p_rep = sub.add_parser("report", help="Print and regenerate real_eval_summary.md/.json.")
    p_rep.add_argument("--log", type=Path, default=None, help="Explicit path to JSONL log.")
    p_rep.add_argument("--output-dir", type=Path, default=None, help="Override output directory.")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        _interactive_main_menu(args.config, args.runs_dir)
        return

    if args.command == "init":
        _cmd_init_config(args.config)
        return

    if args.command == "scan":
        _cmd_scan()
        return

    profile = load_hardware_profile(args.config)

    if args.command == "check":
        _cmd_check_sensors(profile, sensor_only=args.sensor_only)
        return

    if args.command == "report":
        out_dir = args.output_dir or Path(profile.output_dir)
        _cmd_report(out_dir, log_path=args.log)
        return

    if args.command in ("dry", "run"):
        dry_run = args.command == "dry"
        if args.output_dir is not None:
            profile = replace(profile, output_dir=str(args.output_dir))

        policy, policy_arch, ckpt_str = _instantiate_policy(
            args.model, profile, runs_dir=args.runs_dir, custom_name=args.policy_name
        )

        preset = OBJECT_PRESET_MAP[args.preset] if args.preset else None
        obj_name = args.object_name or (preset.key if preset else "unseen_object")
        obj_cat = args.object_category or (preset.category if preset else "unseen")
        soft_lim = (
            args.soft_force_limit
            if args.soft_force_limit is not None
            else (preset.soft_force_limit if preset else profile.soft_force_limit)
        )
        hard_lim = (
            args.hard_force_limit
            if args.hard_force_limit is not None
            else (preset.hard_force_limit if preset else profile.hard_force_limit)
        )
        max_close = preset.max_close_step if preset else profile.max_close_step
        record_diag = (
            profile.record_diagnostics if args.record_data is None else bool(args.record_data)
        )

        if not dry_run:
            confirm = input("确认夹爪工作区安全无障碍，按 ENTER 使能电机（q 取消）: ")
            if confirm.strip().lower() == "q":
                print("已取消，电机未使能。")
                return

        hw_cfg = XenseHardwareConfig(
            side=profile.side,
            mcu_device=profile.mcu_device,
            left_sensor_id=_parse_sensor_id(profile.left_sensor),
            right_sensor_id=_parse_sensor_id(profile.right_sensor),
            read_tactile_images=record_diag or policy.uses_tactile_images,
            swap_fingers=profile.swap_fingers,
            bgr_to_rgb=profile.bgr_to_rgb,
            image_rotate=profile.image_rotate,
            dry_run=dry_run,
            sensor_only=args.sensor_only,
            open_on_close=not dry_run,
            open_on_close_target=profile.initial_open,
        )
        safety_cfg = SafetyConfig(
            pos_min=profile.pos_min,
            pos_max=profile.pos_max,
            max_close_step=max_close,
            max_open_step=0.02,
            anchor_mode=profile.anchor_mode,  # type: ignore[arg-type]
            enable_force_guard=not args.no_force_guard,
            soft_force_limit=soft_lim,
            hard_force_limit=hard_lim,
        )
        with XenseHardwareBackend(hw_cfg) as backend:
            _execute_trial_batch(
                backend=backend,
                policy=policy,
                policy_arch=policy_arch,
                ckpt_str=ckpt_str,
                object_name=obj_name,
                object_category=obj_cat,
                trials=args.trials,
                profile=profile,
                safety_cfg=safety_cfg,
                dry_run=dry_run,
                record_diagnostics=record_diag,
            )


if __name__ == "__main__":
    main()
