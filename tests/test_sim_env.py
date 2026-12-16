"""Unit and integration tests for the MuJoCo multi-stiffness adaptive grasping environment."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

if sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

mujoco = pytest.importorskip("mujoco")

from tactile_grasping.control import (
    ControlConfig,
    ForceThresholdPolicy,
    OpenLoopClosePolicy,
    SafetyConfig,
)
from tactile_grasping.sim import (
    ALL_OBJECT_TYPES,
    MuJoCoGraspEnv,
    SimConfig,
    run_grasp_and_lift_episode,
    run_sim_benchmark,
    save_benchmark_outputs,
    sample_object_spec,
)


def test_object_spec_sampling_determinism() -> None:
    for obj_type in ALL_OBJECT_TYPES:
        s1 = sample_object_spec(obj_type, rng=np.random.default_rng(42), randomize=True)
        s2 = sample_object_spec(obj_type, rng=np.random.default_rng(42), randomize=True)
        assert s1 == s2
        assert 0.015 < s1.width_m < 0.075
        assert s1.damage_force_n > 0.0


@pytest.mark.parametrize("gripper_model", ["xtac_umi_g1", "simple"])
def test_mujoco_env_aperture_and_contact_force_physics(gripper_model: str) -> None:
    env = MuJoCoGraspEnv(
        SimConfig(gripper_model=gripper_model, force_noise_std=0.0, pos_noise_std=0.0)  # type: ignore[arg-type]
    )
    try:
        obs0 = env.reset(object_type="rigid_block", seed=0, randomize=False)
        assert abs(obs0.gripper_pos - 0.85) < 0.03
        # Unloaded gripper must have near-zero contact forces on both pads
        assert obs0.contact_force_mag < 1e-4

        # Command close onto the rigid block
        env.send_target(0.15)
        for _ in range(30):
            env.step()
        obs_contact = env.get_observation()
        assert obs_contact.gripper_pos < 0.65
        # Both left and right finger pads must sense symmetric contact force
        assert obs_contact.left_force_mag > 1.0
        assert obs_contact.right_force_mag > 1.0
        assert abs(obs_contact.left_force_mag - obs_contact.right_force_mag) < 0.5 * max(
            obs_contact.left_force_mag, obs_contact.right_force_mag
        )

        # Headless EGL rendering returns valid RGB uint8 image
        frame = env.render(camera="front")
        assert frame.shape == (env.config.render_height, env.config.render_width, 3)
        assert frame.dtype == np.uint8
    finally:
        env.close()


def test_xtac_umi_g1_contact_occurs_at_actual_gel_pad_no_ghost_hull() -> None:
    """Regression test: contact must occur on the real silicone gel pads, not a concave hull chord."""
    env = MuJoCoGraspEnv(
        SimConfig(gripper_model="xtac_umi_g1", force_noise_std=0.0, pos_noise_std=0.0)
    )
    try:
        env.reset(object_type="rigid_block", seed=100, randomize=True)
        assert env.spec is not None
        for step in range(85):
            env.send_target(max(0.0, 0.85 - step * 0.01))
            env.step()
            if env.get_observation().contact_force_mag > 0.1:
                gap_m = env.get_fingertip_gap_m()
                assert abs(gap_m - env.spec.width_m) < 0.004, (
                    f"Ghost contact gap detected: gel_gap={gap_m:.4f} vs obj_width={env.spec.width_m:.4f}"
                )
                return
        pytest.fail("Gripper closed without making contact with rigid_block")
    finally:
        env.close()


@pytest.mark.parametrize("object_type", ALL_OBJECT_TYPES)
def test_force_threshold_succeeds_across_all_stiffness_classes(object_type: str) -> None:
    env = MuJoCoGraspEnv(SimConfig(force_noise_std=0.01, pos_noise_std=0.0003))
    policy = ForceThresholdPolicy(
        close_step=0.008,
        contact_on=0.25,
        target_force_low=1.0,
        target_force_high=1.8,
    )
    ctrl_cfg = ControlConfig(
        calibration_frames=3,
        safety=SafetyConfig(enable_force_guard=False),
    )
    try:
        res = run_grasp_and_lift_episode(
            env=env,
            policy=policy,
            object_type=object_type,  # type: ignore[arg-type]
            seed=7,
            randomize=False,
            control_config=ctrl_cfg,
            keep_closed_loop_during_lift=True,
        )
        assert res.outcome.lifted, f"Expected lift on {object_type}, outcome={res.outcome}"
        assert not res.outcome.damaged, f"Unexpected damage on {object_type}, outcome={res.outcome}"
        assert res.outcome.success
    finally:
        env.close()


def test_blind_open_loop_damages_fragile_egg_and_benchmark_writes_artifacts(tmp_path: Path) -> None:
    blind = OpenLoopClosePolicy(target_pos=0.20, close_step=0.012)
    tactile = ForceThresholdPolicy(
        close_step=0.008,
        contact_on=0.25,
        target_force_low=1.0,
        target_force_high=1.8,
    )
    ctrl_cfg = ControlConfig(
        calibration_frames=2,
        safety=SafetyConfig(enable_force_guard=False),
    )

    summaries, outcomes, rep = run_sim_benchmark(
        policies=[blind, tactile],
        object_types=("fragile_egg", "soft_bread"),
        num_trials=2,
        base_seed=10,
        randomize=True,
        sim_config=SimConfig(render_width=160, render_height=120),
        control_config=ctrl_cfg,
        record_representative_video=True,
        video_stride=25,
    )

    by_name = {s.policy_name: s for s in summaries}
    assert by_name["open_loop_blind"].damage_rate > 0.5
    assert by_name["force_threshold"].success_rate >= by_name["open_loop_blind"].success_rate
    assert len(outcomes) == 8

    out_dir = save_benchmark_outputs(
        output_dir=tmp_path / "sim_eval",
        summaries=summaries,
        outcomes=outcomes,
        representative=rep,
        object_types=("fragile_egg", "soft_bread"),
    )
    assert (out_dir / "sim_report.md").exists()
    assert (out_dir / "sim_report.json").exists()
    assert (out_dir / "sim_comparison.png").exists()
    assert (out_dir / "sim_trajectories.png").exists()
    assert (out_dir / "videos" / "force_threshold_fragile_egg.mp4").exists()
