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


def test_default_config_values() -> None:
    cfg = SegmentationConfig()
    assert cfg.force_on == 0.35
    assert cfg.force_off == 0.15
    assert cfg.merge_gap_frames == 10
    assert cfg.post_contact_frames == 0
    assert cfg.require_bilateral_contact is False
    assert cfg.annotate_segment_type is True


def test_optional_sustained_bilateral_contact_filtering() -> None:
    # Build 3 contact events on right hand:
    # 1) [20, 50): single-finger right poke only (left=0, right=1.5)
    # 2) [75, 110): brief non-contiguous 3-frame bilateral blips inside single-finger contact
    # 3) [135, 175): true sustained bilateral grasp (left=1.2, right=1.5 for 40 frames)
    ep = _make_synthetic_episode(num_frames=200, right_contact_windows=[], static_bias=(0.0, 0.0, 0.0))
    fr = ep["observation.tactile.right_tactile_right.force_resultant"]
    fl = ep["observation.tactile.right_tactile_left.force_resultant"]
    state = ep["observation.state"]

    state[20:50, 19] = 0.28
    fr[20:50, 2] = 1.5

    state[75:110, 19] = 0.28
    fr[75:110, 2] = 1.5
    fl[80:83, 2] = 0.8
    fl[90:93, 2] = 0.8

    state[135:175, 19] = 0.28
    fl[135:175, 2] = 1.2
    fr[135:175, 2] = 1.5

    traj = extract_hand_trajectory(ep, side="right")

    # Default (require_bilateral_contact=False): preserves max-force detection for all 3
    default_segs = segment_grasp_episodes(
        traj, SegmentationConfig(smooth_window=1, require_bilateral_contact=False)
    )
    assert len(default_segs) == 3
    assert default_segs[0].max_bilateral_run == 0
    assert default_segs[1].max_bilateral_run == 3
    assert default_segs[2].max_bilateral_run == 40

    # Enabled (require_bilateral_contact=True, min_bilateral_frames=10): keeps only sustained bilateral grasp
    bilateral_segs = segment_grasp_episodes(
        traj,
        SegmentationConfig(
            smooth_window=1,
            require_bilateral_contact=True,
            bilateral_force_threshold=0.15,
            min_bilateral_frames=10,
        ),
    )
    assert len(bilateral_segs) == 1
    assert bilateral_segs[0].contact_start == 135
    assert bilateral_segs[0].contact_end == 175
    assert bilateral_segs[0].max_bilateral_run == 40


def test_adjacent_segments_never_overlap_even_with_padding() -> None:
    # Gap is 11 frames (> merge_gap_frames=10), mirroring ep03 right seg#5/#6
    ep = _make_synthetic_episode(
        num_frames=120,
        right_contact_windows=[(20, 40, 1.5), (51, 71, 1.5)],
        static_bias=(0.0, 0.0, 0.0),
    )
    traj = extract_hand_trajectory(ep, side="right")

    for post_pad in (0, 5, 15):
        cfg = SegmentationConfig(
            smooth_window=1,
            merge_gap_frames=10,
            pre_contact_frames=15,
            post_contact_frames=post_pad,
        )
        segs = segment_grasp_episodes(traj, cfg)
        assert len(segs) == 2
        assert segs[0].end_frame <= segs[1].start_frame
        for s in segs:
            assert s.start_frame <= s.contact_start < s.contact_end <= s.end_frame


def test_unloaded_reference_validation_and_metadata_fallback() -> None:
    # Two adjacent segments with residual force at seg#1 start_frame so it fails validation
    ep = _make_synthetic_episode(
        num_frames=140,
        right_contact_windows=[(20, 40, 1.5), (51, 75, 1.5)],
        static_bias=(0.0, 0.0, 0.0),
    )
    # Contaminate frames 40..50 with residual force 0.12 (< force_off=0.15, > max_reference_force=0.05)
    ep["observation.tactile.right_tactile_left.force_resultant"][40:51, 2] = 0.12
    ep["observation.tactile.right_tactile_right.force_resultant"][40:51, 2] = 0.12

    cfg = SegmentationConfig(smooth_window=1, merge_gap_frames=10, pre_contact_frames=15, max_reference_force=0.05)

    # Case 1: Official metadata reference provided (frame 0 is unloaded)
    traj_with_meta = extract_hand_trajectory(
        ep,
        side="right",
        metadata_ref_frames={"right_tactile_left": 0, "right_tactile_right": 0},
    )
    segs_meta = segment_grasp_episodes(traj_with_meta, cfg)
    assert len(segs_meta) == 2
    assert segs_meta[0].reference_frame_left == segs_meta[0].start_frame
    assert segs_meta[0].reference_source_left == "segment_start"
    assert segs_meta[1].reference_frame_left == 0
    assert segs_meta[1].reference_source_left == "metadata"
    assert segs_meta[1].reference_frame_right == 0
    assert segs_meta[1].reference_source_right == "metadata"

    # Case 2: No metadata provided -> falls back to trajectory minimum-force frame
    traj_no_meta = extract_hand_trajectory(ep, side="right")
    segs_fallback = segment_grasp_episodes(traj_no_meta, cfg)
    assert segs_fallback[1].reference_source_left == "trajectory_min_force"
    assert segs_fallback[1].reference_source_right == "trajectory_min_force"


def test_preserves_lid_pinch_and_optional_type_annotations() -> None:
    ep = _make_synthetic_episode(
        num_frames=180,
        right_contact_windows=[(20, 45, 1.5), (70, 95, 1.2), (120, 145, 1.0)],
        static_bias=(0.0, 0.0, 0.0),
    )
    # 0: object grasp (min_pos=0.28), 1: lid pinch (min_pos=0.03), 2: wide contact (min_pos=0.60)
    ep["observation.state"][20:45, 19] = 0.28
    ep["observation.state"][70:95, 19] = 0.03
    ep["observation.state"][120:145, 19] = 0.60

    traj = extract_hand_trajectory(ep, side="right")

    annotated = segment_grasp_episodes(traj, SegmentationConfig(smooth_window=1, annotate_segment_type=True))
    assert [s.segment_type for s in annotated] == ["object_grasp", "lid_pinch", "wide_contact"]

    unannotated = segment_grasp_episodes(traj, SegmentationConfig(smooth_window=1, annotate_segment_type=False))
    assert len(unannotated) == 3
    assert all(s.segment_type is None for s in unannotated)
