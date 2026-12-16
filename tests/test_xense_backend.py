"""Pure software mock unit tests for Module 7B (Xense SDK backend & real-hardware eval runner).

Never touches physical hardware or serial/USB devices.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tactile_grasping.control import (
    OBJECT_PRESET_MAP,
    ClosedLoopGraspController,
    ControlConfig,
    DiagnosticRecorder,
    ForceThresholdPolicy,
    GripperObservation,
    LearnedPolicyAdapter,
    ObservationHistoryBuffer,
    OpenLoopClosePolicy,
    RealHardwareProfile,
    SafetyConfig,
    SafetyGuard,
    XenseHardwareBackend,
    XenseHardwareConfig,
    append_trial_record,
    build_trial_record,
    discover_policies,
    extract_snapshot_position,
    generate_real_eval_report,
    load_hardware_profile,
    load_trial_records,
    preprocess_xense_rectify,
    probe_xense_sdk_compatibility,
    resolve_model_spec,
    save_hardware_profile,
    save_sensor_check_figure,
    save_trial_plot,
    scan_available_grippers,
)
from tactile_grasping.models import PolicyConfig, TactileGraspPolicy


class _FakeOutputType(Enum):
    Rectify = "Rectify"
    ForceResultant = "ForceResultant"


class _FakeXenseSensor:
    """In-memory mock matching xensesdk.Sensor API."""

    OutputType = _FakeOutputType
    created_instances: list[_FakeXenseSensor] = []

    def __init__(self, sensor_id: str | int) -> None:
        self.sensor_id = sensor_id
        self.released = False
        self.requested_outputs: list[tuple[_FakeOutputType, ...]] = []
        self.fail_next_n = 0
        self.base_force = np.array(
            [0.4 if str(sensor_id) in ("0", "L") else 0.8, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )
        # Portrait BGR image (70, 40, 3) mimicking xensesdk (700, 400, 3)
        self.bgr_frame = np.zeros((70, 40, 3), dtype=np.uint8)
        self.bgr_frame[:, :, 0] = 20   # B
        self.bgr_frame[:, :, 1] = 100  # G
        self.bgr_frame[:, :, 2] = 200 if str(sensor_id) in ("0", "L") else 150  # R

    @classmethod
    def create(cls, sensor_id: str | int) -> _FakeXenseSensor:
        inst = cls(sensor_id)
        cls.created_instances.append(inst)
        return inst

    def selectSensorInfo(self, *outputs: _FakeOutputType) -> Any:
        self.requested_outputs.append(outputs)
        if self.fail_next_n > 0:
            self.fail_next_n -= 1
            return tuple(None for _ in outputs) if len(outputs) > 1 else None
        res = []
        for out in outputs:
            if out == _FakeOutputType.Rectify:
                res.append(self.bgr_frame.copy())
            elif out == _FakeOutputType.ForceResultant:
                res.append(self.base_force.copy())
        return tuple(res) if len(res) > 1 else res[0]

    def release(self) -> None:
        self.released = True


class _FakeSide(Enum):
    Left = 0
    Right = 1


class _FakeRole(Enum):
    Leader = 0
    Follower = 1


@dataclass
class _FakeGripperInfo:
    side: _FakeSide
    role: _FakeRole
    firmware_sn: str
    mcu_device: str


class _FakeMotor:
    def __init__(self) -> None:
        self.enabled = False
        self.enable_calls = 0
        self.disable_calls = 0

    def enable(self) -> None:
        self.enabled = True
        self.enable_calls += 1

    def disable(self) -> None:
        self.enabled = False
        self.disable_calls += 1

    def get_spec(self) -> str:
        return "RS00"


class _FakeFollowerGripper:
    def __init__(self, mcu_device: str) -> None:
        self.mcu_device = mcu_device
        self.motor = _FakeMotor()
        self.position = 0.85
        self.closed = False

    def snapshot(self) -> SimpleNamespace:
        return SimpleNamespace(position=self.position)

    def close(self) -> None:
        self.closed = True


class _FakeImpedanceConfig:
    @staticmethod
    def for_spec(spec: str) -> dict[str, str]:
        return {"spec": spec}


class _FakeImpedanceController:
    def __init__(self, follower: _FakeFollowerGripper, config: dict[str, str]) -> None:
        self.follower = follower
        self.config = config
        self.targets: list[float] = []
        self.stopped = False

    def set_target(self, target: float) -> None:
        self.targets.append(float(target))
        # Simulate smooth tracking
        self.follower.position = float(self.follower.position + 0.5 * (target - self.follower.position))

    def snapshot(self) -> SimpleNamespace:
        return SimpleNamespace(position=self.follower.position, holding=False, arrived=False)

    def stop(self) -> None:
        self.stopped = True


def _make_fake_taccap() -> SimpleNamespace:
    holders: dict[str, Any] = {"followers": [], "controllers": []}

    def _follower_factory(dev: str) -> _FakeFollowerGripper:
        f = _FakeFollowerGripper(dev)
        holders["followers"].append(f)
        return f

    def _ctrl_factory(follower: _FakeFollowerGripper, cfg: dict[str, str]) -> _FakeImpedanceController:
        c = _FakeImpedanceController(follower, cfg)
        holders["controllers"].append(c)
        return c

    def _scan() -> list[_FakeGripperInfo]:
        return [
            _FakeGripperInfo(_FakeSide.Left, _FakeRole.Leader, "SN-L-01", "/dev/ttyUSB0"),
            _FakeGripperInfo(_FakeSide.Right, _FakeRole.Follower, "SN-R-02", "/dev/ttyUSB1"),
        ]

    return SimpleNamespace(
        Side=_FakeSide,
        Role=_FakeRole,
        scan_grippers=_scan,
        FollowerGripper=_follower_factory,
        ImpedanceConfig=_FakeImpedanceConfig,
        ImpedanceController=_ctrl_factory,
        _holders=holders,
    )


def test_preprocess_xense_rectify_bgr_and_rotation() -> None:
    bgr_portrait = np.zeros((70, 40, 3), dtype=np.uint8)
    bgr_portrait[:, :, 0] = 10   # B
    bgr_portrait[:, :, 1] = 20   # G
    bgr_portrait[:, :, 2] = 240  # R

    rgb_landscape = preprocess_xense_rectify(bgr_portrait, bgr_to_rgb=True, image_rotate="auto_ccw90")
    assert rgb_landscape.shape == (40, 70, 3)
    assert rgb_landscape.dtype == np.uint8
    # Channel 0 is now R (240), channel 2 is B (10)
    assert int(rgb_landscape[0, 0, 0]) == 240
    assert int(rgb_landscape[0, 0, 2]) == 10

    # Landscape input stays landscape under auto rotation
    already_landscape = np.zeros((40, 70, 3), dtype=np.uint8)
    out = preprocess_xense_rectify(already_landscape, bgr_to_rgb=False, image_rotate="auto_cw90")
    assert out.shape == (40, 70, 3)


def test_scan_available_grippers_discovers_devices() -> None:
    taccap = _make_fake_taccap()
    found = scan_available_grippers(taccap_module=taccap)
    assert len(found) == 2
    assert found[1]["side"] == "Right"
    assert found[1]["role"] == "Follower"
    assert found[1]["mcu_device"] == "/dev/ttyUSB1"


def test_xense_backend_full_lifecycle_swap_and_force_only() -> None:
    _FakeXenseSensor.created_instances.clear()
    taccap = _make_fake_taccap()

    cfg = XenseHardwareConfig(
        side="right",
        left_sensor_id="L",
        right_sensor_id="R",
        read_tactile_images=True,
        swap_fingers=True,
        dry_run=False,
    )
    with XenseHardwareBackend(cfg, taccap_module=taccap, sensor_cls=_FakeXenseSensor) as backend:
        assert backend.is_connected
        assert backend.resolved_mcu_device == "/dev/ttyUSB1"
        follower = taccap._holders["followers"][0]
        ctrl = taccap._holders["controllers"][0]
        assert follower.motor.enable_calls == 1
        assert ctrl.config == {"spec": "RS00"}

        obs = backend.get_observation()
        assert abs(obs.gripper_pos - 0.85) < 1e-6
        assert obs.tactile_left is not None and obs.tactile_left.shape == (40, 70, 3)
        # Because swap_fingers=True, left receives sensor "R" (force 0.8, R=150)
        assert np.isclose(obs.left_force_mag, 0.8)
        assert np.isclose(obs.right_force_mag, 0.4)
        assert int(obs.tactile_left[0, 0, 0]) == 150

        backend.send_target(0.60)
        assert ctrl.targets[-1] == pytest.approx(0.60)
        backend.move_smooth(0.80, duration_s=0.1, hz=30.0, realtime=False)
        assert ctrl.targets[-1] == pytest.approx(0.80)

    # Verify clean safe teardown
    assert ctrl.stopped
    assert follower.motor.disable_calls == 1
    assert follower.closed
    assert all(s.released for s in _FakeXenseSensor.created_instances)


def test_xense_backend_dry_run_never_enables_motor_and_force_only_skips_images() -> None:
    _FakeXenseSensor.created_instances.clear()
    taccap = _make_fake_taccap()

    cfg = XenseHardwareConfig(
        side="right",
        left_sensor_id="L",
        right_sensor_id="R",
        read_tactile_images=False,
        dry_run=True,
    )
    with XenseHardwareBackend(cfg, taccap_module=taccap, sensor_cls=_FakeXenseSensor) as backend:
        follower = taccap._holders["followers"][0]
        assert follower.motor.enable_calls == 0
        assert len(taccap._holders["controllers"]) == 0

        obs = backend.get_observation()
        assert obs.tactile_left is None and obs.tactile_right is None
        assert np.isclose(obs.left_force_mag, 0.4)
        # Verify Rectify was never requested
        for sensor in _FakeXenseSensor.created_instances:
            assert all(_FakeOutputType.Rectify not in req for req in sensor.requested_outputs)

        backend.send_target(0.42)
        assert backend.last_dry_run_target == pytest.approx(0.42)
        assert follower.position == pytest.approx(0.85)  # Unchanged


def test_xense_backend_transient_drop_resilience_and_hard_abort() -> None:
    _FakeXenseSensor.created_instances.clear()
    taccap = _make_fake_taccap()

    cfg = XenseHardwareConfig(
        side="right",
        left_sensor_id="L",
        right_sensor_id="R",
        dry_run=True,
        max_consecutive_read_errors=3,
    )
    with XenseHardwareBackend(cfg, taccap_module=taccap, sensor_cls=_FakeXenseSensor) as backend:
        obs0 = backend.get_observation()
        assert obs0.tactile_left is not None

        # Inject 2 transient None frames -> should gracefully reuse last valid frame
        _FakeXenseSensor.created_instances[0].fail_next_n = 2
        obs1 = backend.get_observation()
        obs2 = backend.get_observation()
        assert np.allclose(obs1.force_left, obs0.force_left)
        assert np.allclose(obs2.force_left, obs0.force_left)

        # Next valid frame resets error counter
        obs3 = backend.get_observation()
        assert np.allclose(obs3.force_left, obs0.force_left)

        # 3 consecutive failures must abort loudly
        _FakeXenseSensor.created_instances[0].fail_next_n = 3
        backend.get_observation()
        backend.get_observation()
        with pytest.raises(RuntimeError, match="3 consecutive sensor reads"):
            backend.get_observation()


@pytest.mark.parametrize(
    ("arch", "cso"),
    [
        ("res_force_gru", True),
        ("res_cnn_gru", True),
        ("res_multimodal_gru", True),
        ("res_multimodal_gru", False),
    ],
)
def test_xense_backend_closed_loop_with_latest_residual_multimodal_models(
    tmp_path: Path, arch: str, cso: bool
) -> None:
    _FakeXenseSensor.created_instances.clear()
    taccap = _make_fake_taccap()

    p_cfg = PolicyConfig(
        arch=arch,  # type: ignore[arg-type]
        history_len=4,
        horizon=4,
        hidden_dim=16,
        tactile_embed_dim=16,
        force_embed_dim=16,
        gru_hidden_dim=16,
        current_state_only=cso,
    )
    model = TactileGraspPolicy(p_cfg)
    model.set_action_stats(np.zeros(4, dtype=np.float32), np.full(4, 0.005, dtype=np.float32))
    if p_cfg.uses_force:
        model.set_force_stats(np.zeros(12, dtype=np.float32), np.ones(12, dtype=np.float32))

    ckpt_path = tmp_path / f"{arch}_{cso}.pt"
    torch.save({"policy_config": p_cfg.__dict__, "state_dict": model.state_dict()}, ckpt_path)

    adapter = LearnedPolicyAdapter.from_checkpoint(ckpt_path, device="cpu", name=f"{arch}_cso{cso}")
    hw_cfg = XenseHardwareConfig(
        side="right",
        left_sensor_id="L",
        right_sensor_id="R",
        read_tactile_images=adapter.uses_tactile_images,
        dry_run=False,
    )
    ctrl_cfg = ControlConfig(
        control_hz=30.0,
        realtime=False,
        max_steps=8,
        calibration_frames=2,
        approach_mode="pre_contact_assist",
        image_size=(16, 28),
        safety=SafetyConfig(enable_force_guard=True, soft_force_limit=4.0, hard_force_limit=6.0),
    )

    with XenseHardwareBackend(hw_cfg, taccap_module=taccap, sensor_cls=_FakeXenseSensor) as backend:
        ctrl = ClosedLoopGraspController(backend=backend, policy=adapter, config=ctrl_cfg)
        trace = ctrl.run()
        assert len(trace) == 8
        assert all(0.0 <= r.target_pos <= 1.0 for r in trace.records)


def test_real_eval_logging_plotting_and_summary_generation(tmp_path: Path) -> None:
    _FakeXenseSensor.created_instances.clear()
    taccap = _make_fake_taccap()
    hw_cfg = XenseHardwareConfig(
        side="right", left_sensor_id="L", right_sensor_id="R", read_tactile_images=True, dry_run=False
    )
    with XenseHardwareBackend(hw_cfg, taccap_module=taccap, sensor_cls=_FakeXenseSensor) as backend:
        obs = backend.get_observation()
        check_fig = save_sensor_check_figure(obs, tmp_path / "sensor_check.png")
        assert check_fig.exists()

        ctrl = ClosedLoopGraspController(
            backend=backend,
            policy=ForceThresholdPolicy(name="force_threshold"),
            config=ControlConfig(realtime=False, max_steps=6, calibration_frames=2),
        )
        trace = ctrl.run()

    plot_path = save_trial_plot(
        trace,
        tmp_path / "trial.png",
        title="Test Trial",
        soft_force_limit=4.0,
        hard_force_limit=6.0,
    )
    assert plot_path.exists()

    jsonl = tmp_path / "real_eval_log.jsonl"
    rec1 = build_trial_record(
        trial_id="t1",
        policy_name="res_multimodal_gru",
        policy_arch="res_multimodal_gru",
        checkpoint_path="outputs/runs/best.pt",
        object_name="paper_cup",
        object_category="unseen_soft",
        outcome="success",
        trace=trace,
        dry_run=False,
        notes="clean hold",
    )
    rec2 = build_trial_record(
        trial_id="t2",
        policy_name="no_tactile",
        policy_arch="no_tactile",
        checkpoint_path="outputs/runs/no_tac.pt",
        object_name="paper_cup",
        object_category="unseen_soft",
        outcome="damaged",
        trace=trace,
        dry_run=False,
        notes="crushed cup",
    )
    rec_dry = build_trial_record(
        trial_id="t_dry",
        policy_name="no_tactile",
        policy_arch="no_tactile",
        checkpoint_path=None,
        object_name="paper_cup",
        object_category="unseen_soft",
        outcome="success",
        trace=trace,
        dry_run=True,
    )
    for r in (rec1, rec2, rec_dry):
        append_trial_record(jsonl, r)

    loaded = load_trial_records(jsonl)
    assert len(loaded) == 3

    md_path, json_path = generate_real_eval_report(loaded, tmp_path / "summary")
    assert md_path.exists() and json_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    # Dry-run trial excluded -> 2 valid trials total
    assert "Total valid real trials: **2**" in md_text
    assert "`res_multimodal_gru`" in md_text
    assert "`paper_cup`" in md_text


def test_hardware_profile_yaml_roundtrip_and_policy_discovery(tmp_path: Path) -> None:
    cfg_path = tmp_path / "real_hardware.yaml"
    # Missing file falls back cleanly to defaults
    default_prof = load_hardware_profile(cfg_path)
    assert default_prof.side == "right"
    assert default_prof.record_diagnostics is True

    custom = RealHardwareProfile(
        side="left",
        left_sensor="OP000011",
        right_sensor="OP000012",
        swap_fingers=True,
        record_diagnostics=False,
        output_dir="outputs/custom_real",
    )
    save_hardware_profile(custom, cfg_path)
    reloaded = load_hardware_profile(cfg_path)
    assert reloaded == custom

    # Auto-discovery of checkpoints + short-name resolution
    runs_dir = tmp_path / "runs"
    p_cfg = PolicyConfig(arch="res_multimodal_gru", history_len=4, horizon=4, current_state_only=True)
    model = TactileGraspPolicy(p_cfg)
    ckpt = runs_dir / "demo_mm" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    torch.save({"policy_config": p_cfg.__dict__, "state_dict": model.state_dict()}, ckpt)

    discovered = discover_policies(runs_dir=runs_dir, include_baselines=True)
    names = [d.name for d in discovered]
    assert "demo_mm" in names
    assert "force_threshold" in names
    mm_entry = next(d for d in discovered if d.name == "demo_mm")
    assert mm_entry.uses_images and mm_entry.uses_force and mm_entry.current_state_only

    resolved_ckpt, resolved_base, label = resolve_model_spec("demo_mm", runs_dir=runs_dir)
    assert resolved_ckpt == ckpt and resolved_base is None and label == "demo_mm"
    b_ckpt, b_key, b_label = resolve_model_spec("force_threshold", runs_dir=runs_dir)
    assert b_ckpt is None and b_key == "force_threshold" and b_label == "force_threshold"
    assert "paper_cup" in OBJECT_PRESET_MAP


def test_diagnostic_recorder_saves_module3_compatible_npz_and_keyframes(tmp_path: Path) -> None:
    _FakeXenseSensor.created_instances.clear()
    taccap = _make_fake_taccap()
    hw_cfg = XenseHardwareConfig(
        side="right", left_sensor_id="L", right_sensor_id="R", read_tactile_images=True, dry_run=False
    )
    policy = ForceThresholdPolicy(horizon=4, name="force_threshold")
    ctrl_cfg = ControlConfig(realtime=False, max_steps=6, calibration_frames=2)

    recorder = DiagnosticRecorder(image_size=(32, 56))
    with XenseHardwareBackend(hw_cfg, taccap_module=taccap, sensor_cls=_FakeXenseSensor) as backend:
        ctrl = ClosedLoopGraspController(backend=backend, policy=policy, config=ctrl_cfg)
        ctrl.reset()
        ctrl.calibrate()
        recorder.set_calibration(
            ctrl.history.force_bias_left,
            ctrl.history.force_bias_right,
            ref_left=ctrl.history.ref_left,
            ref_right=ctrl.history.ref_right,
        )
        for step in range(6):
            # Ramp force on tick 2 to simulate contact onset and peak
            if step == 2:
                _FakeXenseSensor.created_instances[0].base_force[0] = 2.5
            rec = ctrl.step_once()
            assert ctrl.last_observation is not None
            recorder.record_step(ctrl.last_observation, rec)

    assert len(recorder) == 6
    assert recorder.has_images

    diag_npz = recorder.save_npz(tmp_path / "trial_diag.npz")
    assert diag_npz.exists()
    with np.load(diag_npz) as data:
        assert data["tactile_left"].shape == (6, 32, 56, 3)
        assert data["tactile_left"].dtype == np.uint8
        assert data["ref_left"].shape == (32, 56, 3)
        assert data["force_left"].shape == (6, 6)
        assert data["force_left_raw"].shape == (6, 6)
        assert data["raw_chunks"].shape == (6, 4)

    kf_png = recorder.save_keyframes(tmp_path / "trial_keyframes.png", title="Mock Diagnostic")
    assert kf_png is not None and kf_png.exists()


def test_stale_frame_blocks_closing_and_marks_stale_obs_hold() -> None:
    _FakeXenseSensor.created_instances.clear()
    taccap = _make_fake_taccap()
    cfg = XenseHardwareConfig(
        side="right",
        left_sensor_id="L",
        right_sensor_id="R",
        read_tactile_images=False,
        dry_run=False,
        max_consecutive_read_errors=3,
    )
    policy = OpenLoopClosePolicy(target_pos=0.10, close_step=0.015)
    ctrl_cfg = ControlConfig(realtime=False, calibration_frames=2, max_steps=10)

    with XenseHardwareBackend(cfg, taccap_module=taccap, sensor_cls=_FakeXenseSensor) as backend:
        ctrl = ClosedLoopGraspController(backend=backend, policy=policy, config=ctrl_cfg)
        ctrl.reset()
        ctrl.calibrate()
        rec0 = ctrl.step_once()
        assert not rec0.is_stale
        assert rec0.applied_delta_w < 0.0
        target_before_drop = rec0.target_pos

        # Drop 2 frames -> backend marks is_stale=True, controller MUST HOLD target (zero closing!)
        _FakeXenseSensor.created_instances[0].fail_next_n = 2
        rec_stale1 = ctrl.step_once()
        rec_stale2 = ctrl.step_once()
        assert rec_stale1.is_stale and rec_stale2.is_stale
        assert "stale_obs_hold" in rec_stale1.safety_flags
        assert rec_stale1.applied_delta_w == pytest.approx(0.0)
        assert rec_stale1.target_pos == pytest.approx(target_before_drop)
        assert rec_stale2.target_pos == pytest.approx(target_before_drop)


def test_nan_and_inf_force_guards_across_all_three_layers() -> None:
    # Layer 3: SafetyGuard must NEVER let NaN contact_force silently bypass soft/hard limits
    guard = SafetyGuard(SafetyConfig(enable_force_guard=True, soft_force_limit=3.0, hard_force_limit=5.0))
    cmd_nan = guard.apply(w_measured=0.50, w_cmd_prev=0.49, raw_delta_w=-0.01, contact_force=float("nan"))
    assert "non_finite_state_hold" in cmd_nan.safety_flags
    assert cmd_nan.applied_delta_w == pytest.approx(0.0)
    assert cmd_nan.target_pos == pytest.approx(0.49)

    # Layer 2: ObservationHistoryBuffer rejects NaN/Inf in calibrate() and push()
    buf = ObservationHistoryBuffer(history_len=4, use_tactile=False)
    bad_obs = GripperObservation(
        timestamp=0.0,
        gripper_pos=0.8,
        force_left=np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        force_right=np.zeros(6, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Non-finite"):
        buf.calibrate([bad_obs])
    with pytest.raises(ValueError, match="Non-finite"):
        buf.push(bad_obs)

    # Layer 1: XenseHardwareBackend catches NaN from xensesdk -> stale hold -> hard abort at limit
    _FakeXenseSensor.created_instances.clear()
    taccap = _make_fake_taccap()
    cfg = XenseHardwareConfig(
        side="right", left_sensor_id="L", right_sensor_id="R", read_tactile_images=False, dry_run=True, max_consecutive_read_errors=2
    )
    with XenseHardwareBackend(cfg, taccap_module=taccap, sensor_cls=_FakeXenseSensor) as backend:
        obs_ok = backend.get_observation()
        assert not obs_ok.is_stale
        _FakeXenseSensor.created_instances[0].base_force[0] = np.nan
        obs_stale = backend.get_observation()
        assert obs_stale.is_stale
        assert np.all(np.isfinite(obs_stale.force_left))
        with pytest.raises(RuntimeError, match="2 consecutive sensor reads"):
            backend.get_observation()


def test_discovery_refuses_leader_fallback_and_rejects_non_normalized_units() -> None:
    _FakeXenseSensor.created_instances.clear()
    taccap = _make_fake_taccap()
    # Left side only has a Leader in _make_fake_taccap() -> MUST NOT fall back to Leader!
    cfg = XenseHardwareConfig(side="left", left_sensor_id="L", right_sensor_id="R", dry_run=True)
    with pytest.raises(RuntimeError, match="Refusing to fall back to non-Follower"):
        with XenseHardwareBackend(cfg, taccap_module=taccap, sensor_cls=_FakeXenseSensor):
            pass

    # Non-normalized aperture (e.g. 45 mm instead of [0, 1]) must raise loudly
    with pytest.raises(RuntimeError, match="outside normalized"):
        extract_snapshot_position(SimpleNamespace(position=45.0))


def test_emergency_exit_never_sends_open_motion_command() -> None:
    _FakeXenseSensor.created_instances.clear()
    taccap = _make_fake_taccap()
    cfg = XenseHardwareConfig(
        side="right",
        left_sensor_id="L",
        right_sensor_id="R",
        read_tactile_images=False,
        dry_run=False,
        open_on_close=True,  # Even if open_on_close=True, exception exit MUST NOT send targets!
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
        with XenseHardwareBackend(cfg, taccap_module=taccap, sensor_cls=_FakeXenseSensor) as backend:
            backend.send_target(0.50)
            raise RuntimeError("simulated crash")

    ctrl = taccap._holders["controllers"][0]
    follower = taccap._holders["followers"][0]
    # Only the single pre-crash 0.50 target was ever sent; zero open_on_close commands!
    assert ctrl.targets == [pytest.approx(0.50)]
    assert ctrl.stopped
    assert follower.motor.disable_calls == 1
    assert follower.closed


def test_probe_xense_sdk_compatibility_reports_ok_and_missing_symbols() -> None:
    taccap = _make_fake_taccap()
    ok = probe_xense_sdk_compatibility(taccap_module=taccap, sensor_cls=_FakeXenseSensor)
    assert ok["compatible"] is True
    assert ok["missing"] == []

    broken_taccap = SimpleNamespace(scan_grippers=lambda: [])
    bad = probe_xense_sdk_compatibility(taccap_module=broken_taccap, sensor_cls=_FakeXenseSensor)
    assert bad["compatible"] is False
    assert "xense.taccap.FollowerGripper" in bad["missing"]
