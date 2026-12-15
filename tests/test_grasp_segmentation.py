"""Unit tests for single-hand trajectory extraction and grasp segmentation."""

from __future__ import annotations

import numpy as np
import pytest

from tactile_grasping.data import (
    SegmentationConfig,
    compute_action_deltas,
    compute_contact_force,
    extract_hand_trajectory,
    segment_grasp_episodes,
)


def _make_synthetic_episode(
    num_frames: int = 120,
    right_contact_windows: list[tuple[int, int, float]] | None = None,
    static_bias: tuple[float, float, float] = (0.2, -0.3, 0.5),
) -> dict[str, np.ndarray]:
    """Create a synthetic bimanual TacVerse-format episode dictionary."""
    state = np.zeros((num_frames, 29), dtype=np.float32)
    action = np.zeros((num_frames, 29), dtype=np.float32)
    timestamps = np.arange(num_frames, dtype=np.float32) / 30.0

    # Left gripper stays open; right gripper closes during contact windows.
    state[:, 9] = 0.95
    state[:, 19] = 0.95

    force_ll = np.zeros((num_frames, 6), dtype=np.float32)
    force_lr = np.zeros((num_frames, 6), dtype=np.float32)
    force_rl = np.zeros((num_frames, 6), dtype=np.float32)
    force_rr = np.zeros((num_frames, 6), dtype=np.float32)

    bias = np.asarray(static_bias, dtype=np.float32)
    force_ll[:, :3] = bias
    force_lr[:, :3] = bias
    force_rl[:, :3] = bias
    force_rr[:, :3] = bias

    for start, end, peak_fz in right_contact_windows or []:
        state[start:end, 19] = 0.30
        force_rl[start:end, 2] += peak_fz
        force_rr[start:end, 2] += 0.8 * peak_fz

    action[:-1] = state[1:]
    action[-1] = state[-1]

    return {
        "timestamp": timestamps,
        "observation.state": state,
        "action": action,
        "observation.tactile.left_tactile_left.force_resultant": force_ll,
        "observation.tactile.left_tactile_right.force_resultant": force_lr,
        "observation.tactile.right_tactile_left.force_resultant": force_rl,
        "observation.tactile.right_tactile_right.force_resultant": force_rr,
    }


def test_extract_hand_trajectory_left_and_right() -> None:
    ep = _make_synthetic_episode(num_frames=40, right_contact_windows=[(10, 25, 1.5)])

    left = extract_hand_trajectory(ep, side="left")
    right = extract_hand_trajectory(ep, side="right")

    assert left.num_frames == 40
    assert right.num_frames == 40
    assert np.allclose(left.gripper_pos, 0.95)
    assert np.isclose(right.gripper_pos[15], 0.30)
    assert left.tactile_video_keys == (
        "observation.images.left_tactile_left",
        "observation.images.left_tactile_right",
    )
    assert right.tactile_video_keys == (
        "observation.images.right_tactile_left",
        "observation.images.right_tactile_right",
    )


def test_extract_hand_trajectory_invalid_inputs() -> None:
    ep = _make_synthetic_episode(num_frames=10)
    with pytest.raises(ValueError, match="Unsupported side"):
        extract_hand_trajectory(ep, side="middle")  # type: ignore[arg-type]

    del ep["observation.tactile.right_tactile_left.force_resultant"]
    with pytest.raises(KeyError, match="right_tactile_left"):
        extract_hand_trajectory(ep, side="right")


def test_compute_contact_force_removes_static_bias() -> None:
    ep = _make_synthetic_episode(
        num_frames=80,
        right_contact_windows=[(30, 55, 2.0)],
        static_bias=(1.5, -2.0, 0.8),
    )
    right = extract_hand_trajectory(ep, side="right")
    cfg = SegmentationConfig(smooth_window=1)
    profile = compute_contact_force(right, cfg)

    assert np.allclose(profile.left_bias, [1.5, -2.0, 0.8], atol=1e-4)
    assert np.allclose(profile.right_bias, [1.5, -2.0, 0.8], atol=1e-4)
    assert np.allclose(profile.combined_force[:25], 0.0, atol=1e-4)
    assert np.allclose(profile.combined_force[30:55], 2.0, atol=1e-4)


def test_segment_single_grasp_with_context_padding() -> None:
    ep = _make_synthetic_episode(num_frames=120, right_contact_windows=[(40, 80, 1.8)])
    right = extract_hand_trajectory(ep, side="right")
    cfg = SegmentationConfig(
        force_on=0.5,
        force_off=0.2,
        smooth_window=1,
        min_contact_frames=15,
        pre_contact_frames=10,
        post_contact_frames=5,
    )

    segments = segment_grasp_episodes(right, cfg)
    assert len(segments) == 1
    seg = segments[0]
    assert seg.side == "right"
    assert seg.contact_start == 40
    assert seg.contact_end == 80
    assert seg.start_frame == 30
    assert seg.end_frame == 85
    assert seg.num_frames == 55
    assert seg.num_contact_frames == 40
    assert np.isclose(seg.peak_force, 1.8, atol=1e-4)
    assert np.isclose(seg.min_gripper_pos, 0.30, atol=1e-4)


def test_segment_merges_short_gap_and_filters_brief_spike() -> None:
    # Two contact bouts separated by a 4-frame gap (merged) + one 5-frame brief spike (filtered)
    ep = _make_synthetic_episode(
        num_frames=150,
        right_contact_windows=[(20, 45, 1.2), (49, 75, 1.4), (110, 115, 1.5)],
    )
    right = extract_hand_trajectory(ep, side="right")
    cfg = SegmentationConfig(
        force_on=0.5,
        force_off=0.2,
        smooth_window=1,
        merge_gap_frames=8,
        min_contact_frames=15,
        pre_contact_frames=5,
        post_contact_frames=5,
    )

    segments = segment_grasp_episodes(right, cfg)
    assert len(segments) == 1
    assert segments[0].contact_start == 20
    assert segments[0].contact_end == 75
    assert segments[0].start_frame == 15
    assert segments[0].end_frame == 80


def test_segment_returns_empty_when_no_contact() -> None:
    ep = _make_synthetic_episode(num_frames=60, right_contact_windows=[])
    left = extract_hand_trajectory(ep, side="left")
    assert segment_grasp_episodes(left) == []


def test_segmentation_config_validation() -> None:
    with pytest.raises(ValueError, match="force_on"):
        SegmentationConfig(force_on=0.2, force_off=0.3).validate()


def test_compute_action_deltas_single_and_multi_horizon() -> None:
    pos = np.array([1.0, 0.8, 0.5, 0.5], dtype=np.float32)

    d1 = compute_action_deltas(pos, horizon=1)
    assert d1.shape == (4, 1)
    assert np.allclose(d1[:, 0], [-0.2, -0.3, 0.0, 0.0])

    d2 = compute_action_deltas(pos, horizon=2)
    assert d2.shape == (4, 2)
    assert np.allclose(d2[0], [-0.2, -0.5])
    assert np.allclose(d2[1], [-0.3, -0.3])
    assert np.allclose(d2[3], [0.0, 0.0])

    with pytest.raises(ValueError, match="horizon"):
        compute_action_deltas(pos, horizon=0)
