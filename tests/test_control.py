"""Unit tests for the backend-agnostic closed-loop control package (no MuJoCo required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tactile_grasping.control import (
    ActionAggregator,
    ClosedLoopGraspController,
    ControlConfig,
    ForceThresholdPolicy,
    GripperObservation,
    LearnedPolicyAdapter,
    ObservationHistoryBuffer,
    OpenLoopClosePolicy,
    SafetyConfig,
    SafetyGuard,
)
from tactile_grasping.models import PolicyConfig, TactileGraspPolicy


class _FakeCompliantGripper:
    """Minimal in-memory spring-contact gripper backend for deterministic control unit tests."""

    def __init__(
        self,
        initial_pos: float = 0.85,
        object_surface_pos: float = 0.45,
        stiffness: float = 40.0,
        force_bias: float = 0.2,
        include_tactile: bool = False,
    ) -> None:
        self.pos = float(initial_pos)
        self.target = float(initial_pos)
        self.object_surface_pos = float(object_surface_pos)
        self.stiffness = float(stiffness)
        self.force_bias = float(force_bias)
        self.include_tactile = include_tactile
        self.time_s = 0.0
        self.closed = False

    def get_observation(self) -> GripperObservation:
        compression = max(0.0, self.object_surface_pos - self.pos)
        fn = self.stiffness * compression
        f_l = np.array([fn + self.force_bias, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        f_r = np.array([-fn + self.force_bias, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        tac_l = tac_r = None
        if self.include_tactile:
            base = np.full((16, 24, 3), 100, dtype=np.uint8)
            delta_pix = int(min(100, round(fn * 10.0)))
            tac_l = np.clip(base.astype(np.int32) + delta_pix, 0, 255).astype(np.uint8)
            tac_r = tac_l.copy()

        return GripperObservation(
            timestamp=self.time_s,
            gripper_pos=self.pos,
            force_left=f_l,
            force_right=f_r,
            tactile_left=tac_l,
            tactile_right=tac_r,
        )

    def send_target(self, target_pos: float) -> None:
        self.target = float(np.clip(target_pos, 0.0, 1.0))

    def step(self) -> None:
        # First-order lag toward commanded target
        self.pos = float(self.pos + 0.6 * (self.target - self.pos))
        self.time_s += 1.0 / 30.0

    def close(self) -> None:
        self.closed = True


def test_safety_guard_clamping_overforce_and_anti_windup() -> None:
    guard = SafetyGuard(
        SafetyConfig(
            pos_min=0.05,
            pos_max=0.95,
            max_close_step=0.02,
            max_open_step=0.015,
            anchor_mode="measured",
            enable_force_guard=True,
            soft_force_limit=3.0,
            hard_force_limit=5.0,
            emergency_relief_step=0.006,
        )
    )

    # 1) Step clamping
    cmd = guard.apply(w_measured=0.50, w_cmd_prev=0.50, raw_delta_w=-0.08, contact_force=0.0)
    assert np.isclose(cmd.target_pos, 0.48)
    assert "clamped_step" in cmd.safety_flags

    # 2) Soft force limit blocks further closing, allows opening
    cmd_block = guard.apply(w_measured=0.50, w_cmd_prev=0.50, raw_delta_w=-0.01, contact_force=3.5)
    assert np.isclose(cmd_block.target_pos, 0.50)
    assert "overforce_block" in cmd_block.safety_flags

    cmd_open = guard.apply(w_measured=0.50, w_cmd_prev=0.50, raw_delta_w=+0.01, contact_force=3.5)
    assert np.isclose(cmd_open.target_pos, 0.51)

    # 3) Hard force limit forces emergency relief
    cmd_relief = guard.apply(w_measured=0.50, w_cmd_prev=0.50, raw_delta_w=-0.01, contact_force=5.5)
    assert np.isclose(cmd_relief.target_pos, 0.506)
    assert "emergency_relief" in cmd_relief.safety_flags

    # 4) Position hard limits
    cmd_lim = guard.apply(w_measured=0.055, w_cmd_prev=0.055, raw_delta_w=-0.02, contact_force=0.0)
    assert np.isclose(cmd_lim.target_pos, 0.05)
    assert "pos_limit" in cmd_lim.safety_flags

    # 5) Commanded anchor anti-windup prevents runaway target penetration
    cmd_guard = SafetyGuard(
        SafetyConfig(anchor_mode="commanded", max_tracking_lag=0.03, enable_force_guard=False)
    )
    cmd_aw = cmd_guard.apply(w_measured=0.40, w_cmd_prev=0.36, raw_delta_w=-0.015, contact_force=0.0)
    assert np.isclose(cmd_aw.target_pos, 0.37)
    assert "anti_windup" in cmd_aw.safety_flags


def test_action_aggregator_first_step_and_temporal_ensemble() -> None:
    agg_first = ActionAggregator(mode="first_step")
    d0 = agg_first.update(0, 0.5, np.array([-0.01, -0.02, -0.03, -0.04], dtype=np.float32))
    assert np.isclose(d0, -0.01)

    agg_ens = ActionAggregator(mode="temporal_ensemble", ensemble_decay=0.5)
    # Step 0 predicts t=1 -> 0.49, t=2 -> 0.47
    d0_e = agg_ens.update(0, 0.50, np.array([-0.01, -0.03], dtype=np.float32))
    assert np.isclose(d0_e, -0.01)
    # Step 1 (at anchor=0.49) predicts t=2 -> 0.48; combines age=1 (0.47) and age=0 (0.48)
    d1_e = agg_ens.update(1, 0.49, np.array([-0.01, -0.02], dtype=np.float32))
    w_old = np.exp(-0.5)
    w_new = 1.0
    expected_target = (w_old * 0.47 + w_new * 0.48) / (w_old + w_new)
    assert np.isclose(d1_e, expected_target - 0.49, atol=1e-6)


def test_observation_history_buffer_calibration_and_cold_start() -> None:
    buf = ObservationHistoryBuffer(
        history_len=4, use_tactile=True, image_size=(8, 12), use_tactile_diff=True
    )
    idle_img = np.full((16, 24, 3), 100, dtype=np.uint8)
    idle_obs = GripperObservation(
        timestamp=0.0,
        gripper_pos=0.9,
        force_left=np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        force_right=np.array([-0.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        tactile_left=idle_img,
        tactile_right=idle_img,
    )
    buf.calibrate([idle_obs, idle_obs])

    # Push first active observation -> cold start should replicate to length 4
    active_img = np.full((16, 24, 3), 151, dtype=np.uint8)
    active_obs = GripperObservation(
        timestamp=0.033,
        gripper_pos=0.8,
        force_left=np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        force_right=np.array([-1.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        tactile_left=active_img,
        tactile_right=active_img,
    )
    win = buf.push(active_obs)
    assert win.gripper_pos.shape == (4, 1)
    assert win.force.shape == (4, 12)
    assert win.tactile is not None and win.tactile.shape == (4, 6, 8, 12)
    # Bias of 0.2 removed -> calibrated force magnitude is 1.0
    assert np.isclose(win.contact_force, 1.0, atol=1e-5)
    # Diff image: (151 - 100) / 255.0 = 0.2
    assert np.allclose(win.tactile, 51.0 / 255.0, atol=1e-4)


def test_closed_loop_controller_settles_with_force_threshold_and_logs_trace(tmp_path: Path) -> None:
    backend = _FakeCompliantGripper(initial_pos=0.80, object_surface_pos=0.45, stiffness=40.0)
    policy = ForceThresholdPolicy(
        close_step=0.01,
        contact_on=0.25,
        target_force_low=1.0,
        target_force_high=1.8,
    )
    cfg = ControlConfig(
        max_steps=120,
        calibration_frames=3,
        settle_force_min=0.8,
        settle_delta_eps=0.001,
        settle_hold_frames=6,
        stop_when_settled=True,
        safety=SafetyConfig(enable_force_guard=False),
    )
    ctrl = ClosedLoopGraspController(backend=backend, policy=policy, config=cfg)
    trace = ctrl.run()

    assert ctrl.is_settled
    assert trace.final_state == "HOLDING"
    assert trace.settled_step is not None
    assert len(trace) < 120
    # Final calibrated force should lie inside the target band without overshooting
    assert 0.8 <= trace.records[-1].contact_force <= 2.2

    npz_path = trace.save_npz(tmp_path / "trace.npz")
    assert npz_path.exists()
    with np.load(npz_path) as data:
        assert data["gripper_pos"].shape == (len(trace),)
        assert data["force_12d"].shape == (len(trace), 12)


@pytest.mark.parametrize("arch", ["no_tactile", "force_gru", "cnn_gru"])
def test_learned_policy_adapter_checkpoint_closed_loop(tmp_path: Path, arch: str) -> None:
    p_cfg = PolicyConfig(
        arch=arch,  # type: ignore[arg-type]
        history_len=4,
        horizon=4,
        hidden_dim=16,
        tactile_embed_dim=16,
        force_embed_dim=16,
        gru_hidden_dim=16,
    )
    model = TactileGraspPolicy(p_cfg)
    model.set_action_stats(np.zeros(4, dtype=np.float32), np.full(4, 0.005, dtype=np.float32))
    if p_cfg.uses_force:
        model.set_force_stats(np.zeros(12, dtype=np.float32), np.ones(12, dtype=np.float32))

    ckpt_path = tmp_path / f"{arch}.pt"
    torch.save(
        {
            "policy_config": p_cfg.__dict__,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    adapter = LearnedPolicyAdapter.from_checkpoint(ckpt_path, device="cpu", name=f"test_{arch}")
    backend = _FakeCompliantGripper(include_tactile=p_cfg.uses_tactile_images)
    cfg = ControlConfig(
        max_steps=12,
        calibration_frames=2,
        action_mode="temporal_ensemble",
        approach_mode="pre_contact_assist",
        image_size=(16, 24),
    )
    ctrl = ClosedLoopGraspController(backend=backend, policy=adapter, config=cfg)
    trace = ctrl.run()

    assert len(trace) == 12
    assert all(np.isfinite(r.target_pos) for r in trace.records)
    assert all(0.0 <= r.target_pos <= 1.0 for r in trace.records)


def test_open_loop_blind_policy_closes_to_target() -> None:
    backend = _FakeCompliantGripper(initial_pos=0.80, object_surface_pos=0.10)
    policy = OpenLoopClosePolicy(target_pos=0.30, close_step=0.02)
    ctrl = ClosedLoopGraspController(
        backend=backend,
        policy=policy,
        config=ControlConfig(max_steps=60, calibration_frames=2, safety=SafetyConfig(max_close_step=0.02)),
    )
    ctrl.run()
    assert abs(backend.pos - 0.30) < 0.02
