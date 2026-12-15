"""Single-hand trajectory extraction, contact force calibration, and grasp segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

HandSide = Literal["left", "right"]
ReferenceSource = Literal["segment_start", "metadata", "trajectory_min_force"]
SegmentType = Literal["object_grasp", "lid_pinch", "wide_contact"]

_HAND_SPEC: dict[HandSide, dict[str, object]] = {
    "left": {
        "gripper_idx": 9,
        "sensor_names": ("left_tactile_left", "left_tactile_right"),
        "force_left_key": "observation.tactile.left_tactile_left.force_resultant",
        "force_right_key": "observation.tactile.left_tactile_right.force_resultant",
        "video_keys": (
            "observation.images.left_tactile_left",
            "observation.images.left_tactile_right",
        ),
    },
    "right": {
        "gripper_idx": 19,
        "sensor_names": ("right_tactile_left", "right_tactile_right"),
        "force_left_key": "observation.tactile.right_tactile_left.force_resultant",
        "force_right_key": "observation.tactile.right_tactile_right.force_resultant",
        "video_keys": (
            "observation.images.right_tactile_left",
            "observation.images.right_tactile_right",
        ),
    },
}


@dataclass(frozen=True)
class HandTrajectory:
    """Single-hand gripper state, action, and bilateral 6-axis tactile forces."""

    side: HandSide
    timestamps: np.ndarray
    gripper_pos: np.ndarray
    action_gripper_pos: np.ndarray
    force_left: np.ndarray
    force_right: np.ndarray
    tactile_video_keys: tuple[str, str]
    metadata_ref_frames: tuple[int | None, int | None] = (None, None)

    @property
    def num_frames(self) -> int:
        return int(len(self.gripper_pos))


@dataclass(frozen=True)
class ContactForceProfile:
    """Zero-bias-calibrated tactile contact force signals for one hand."""

    left_finger_force: np.ndarray
    right_finger_force: np.ndarray
    combined_force: np.ndarray
    left_bias: np.ndarray
    right_bias: np.ndarray


@dataclass(frozen=True)
class SegmentationConfig:
    """Thresholds and window parameters for hysteresis grasp segmentation."""

    force_on: float = 0.35
    force_off: float = 0.15
    smooth_window: int = 5
    merge_gap_frames: int = 10
    min_contact_frames: int = 15
    pre_contact_frames: int = 15
    post_contact_frames: int = 0
    baseline_open_fraction: float = 0.15
    open_pos_min: float = 0.70
    # Optional sustained bilateral-contact filter (max-force detection is always preserved)
    require_bilateral_contact: bool = False
    bilateral_force_threshold: float = 0.15
    min_bilateral_frames: int = 10
    # Unloaded reference frame validation threshold
    max_reference_force: float = 0.05
    # Optional segment type annotation (preserves lid-pinching segments)
    annotate_segment_type: bool = True
    lid_pinch_max_pos: float = 0.12
    wide_contact_min_pos: float = 0.45

    def validate(self) -> None:
        if self.force_off < 0.0:
            raise ValueError("force_off must be >= 0.0")
        if self.force_on <= self.force_off:
            raise ValueError("force_on must be strictly greater than force_off")
        if self.smooth_window < 1:
            raise ValueError("smooth_window must be >= 1")
        if self.merge_gap_frames < 0:
            raise ValueError("merge_gap_frames must be >= 0")
        if self.min_contact_frames < 1:
            raise ValueError("min_contact_frames must be >= 1")
        if self.pre_contact_frames < 0 or self.post_contact_frames < 0:
            raise ValueError("pre_contact_frames and post_contact_frames must be >= 0")
        if not (0.0 < self.baseline_open_fraction <= 1.0):
            raise ValueError("baseline_open_fraction must be in (0, 1]")
        if self.bilateral_force_threshold < 0.0:
            raise ValueError("bilateral_force_threshold must be >= 0.0")
        if self.min_bilateral_frames < 1:
            raise ValueError("min_bilateral_frames must be >= 1")
        if self.max_reference_force < 0.0:
            raise ValueError("max_reference_force must be >= 0.0")
        if self.lid_pinch_max_pos < 0.0 or self.wide_contact_min_pos <= self.lid_pinch_max_pos:
            raise ValueError("Require 0 <= lid_pinch_max_pos < wide_contact_min_pos")


@dataclass(frozen=True)
class GraspSegment:
    """Frame boundaries [start_frame, end_frame), statistics, and reference metadata."""

    side: HandSide
    start_frame: int
    contact_start: int
    contact_end: int
    end_frame: int
    peak_force: float
    mean_contact_force: float
    start_gripper_pos: float
    min_gripper_pos: float
    peak_left_force: float = 0.0
    peak_right_force: float = 0.0
    max_bilateral_run: int = 0
    reference_frame_left: int = 0
    reference_frame_right: int = 0
    reference_source_left: ReferenceSource = "segment_start"
    reference_source_right: ReferenceSource = "segment_start"
    segment_type: SegmentType | None = None

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def num_contact_frames(self) -> int:
        return self.contact_end - self.contact_start


def extract_hand_trajectory(
    episode: dict[str, np.ndarray],
    side: HandSide = "right",
    metadata_ref_frames: dict[str, int] | tuple[int | None, int | None] | None = None,
) -> HandTrajectory:
    """Extract a symmetric single-hand trajectory from a bimanual TacVerse episode."""
    if side not in _HAND_SPEC:
        raise ValueError(f"Unsupported side '{side}'. Expected 'left' or 'right'.")

    spec = _HAND_SPEC[side]
    gripper_idx = int(spec["gripper_idx"])  # type: ignore[arg-type]
    sensor_names = spec["sensor_names"]
    force_left_key = str(spec["force_left_key"])
    force_right_key = str(spec["force_right_key"])
    video_keys = spec["video_keys"]

    required = ("observation.state", "action", "timestamp", force_left_key, force_right_key)
    for key in required:
        if key not in episode:
            raise KeyError(f"Missing required episode key: '{key}'")

    state = np.asarray(episode["observation.state"], dtype=np.float32)
    action = np.asarray(episode["action"], dtype=np.float32)
    timestamps = np.asarray(episode["timestamp"], dtype=np.float32).reshape(-1)
    force_left = np.asarray(episode[force_left_key], dtype=np.float32)
    force_right = np.asarray(episode[force_right_key], dtype=np.float32)

    if state.ndim != 2 or state.shape[1] <= gripper_idx:
        raise ValueError(f"Unexpected observation.state shape {state.shape} for gripper_idx={gripper_idx}")
    if action.ndim != 2 or action.shape[1] <= gripper_idx:
        raise ValueError(f"Unexpected action shape {action.shape} for gripper_idx={gripper_idx}")
    if force_left.ndim != 2 or force_left.shape[1] < 3:
        raise ValueError(f"Unexpected force_left shape {force_left.shape}")
    if force_right.ndim != 2 or force_right.shape[1] < 3:
        raise ValueError(f"Unexpected force_right shape {force_right.shape}")

    n = len(timestamps)
    if n == 0:
        raise ValueError("Episode trajectory is empty.")
    if not (len(state) == len(action) == len(force_left) == len(force_right) == n):
        raise ValueError("Inconsistent trajectory lengths across state, action, timestamp, and forces.")

    resolved_refs: tuple[int | None, int | None] = (None, None)
    if isinstance(metadata_ref_frames, dict):
        left_sensor, right_sensor = sensor_names  # type: ignore[misc]
        left_ref = metadata_ref_frames.get(str(left_sensor))
        right_ref = metadata_ref_frames.get(str(right_sensor))
        resolved_refs = (
            int(left_ref) if left_ref is not None else None,
            int(right_ref) if right_ref is not None else None,
        )
    elif isinstance(metadata_ref_frames, tuple):
        if len(metadata_ref_frames) != 2:
            raise ValueError("metadata_ref_frames tuple must have length 2 (left, right).")
        resolved_refs = (
            int(metadata_ref_frames[0]) if metadata_ref_frames[0] is not None else None,
            int(metadata_ref_frames[1]) if metadata_ref_frames[1] is not None else None,
        )

    return HandTrajectory(
        side=side,
        timestamps=timestamps,
        gripper_pos=state[:, gripper_idx].copy(),
        action_gripper_pos=action[:, gripper_idx].copy(),
        force_left=force_left.copy(),
        force_right=force_right.copy(),
        tactile_video_keys=video_keys,  # type: ignore[arg-type]
        metadata_ref_frames=resolved_refs,
    )


def _moving_average(signal: np.ndarray, window: int) -> np.ndarray:
    """Edge-padded centered moving average preserving signal length."""
    if window <= 1 or len(signal) <= 1:
        return signal.astype(np.float32, copy=True)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(signal.astype(np.float32), (pad_left, pad_right), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _max_contiguous_true_run(mask: np.ndarray) -> int:
    """Return the length of the longest contiguous True run in a 1D boolean array."""
    best = 0
    current = 0
    for flag in mask:
        if flag:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def _resolve_unloaded_reference(
    finger_force: np.ndarray,
    seg_start: int,
    metadata_ref: int | None,
    max_reference_force: float,
) -> tuple[int, ReferenceSource]:
    """Validate seg_start as unloaded; fall back to metadata ref or trajectory minimum."""
    if float(finger_force[seg_start]) <= max_reference_force:
        return seg_start, "segment_start"

    if (
        metadata_ref is not None
        and 0 <= metadata_ref < len(finger_force)
        and float(finger_force[metadata_ref]) <= max_reference_force
    ):
        return int(metadata_ref), "metadata"

    best_idx = int(np.argmin(finger_force))
    return best_idx, "trajectory_min_force"


def _classify_segment_type(min_gripper_pos: float, cfg: SegmentationConfig) -> SegmentType | None:
    """Optionally classify a grasp segment by minimum aperture without discarding pinches."""
    if not cfg.annotate_segment_type:
        return None
    if min_gripper_pos <= cfg.lid_pinch_max_pos:
        return "lid_pinch"
    if min_gripper_pos >= cfg.wide_contact_min_pos:
        return "wide_contact"
    return "object_grasp"


def compute_contact_force(
    traj: HandTrajectory,
    config: SegmentationConfig | None = None,
) -> ContactForceProfile:
    """Estimate zero-bias-calibrated contact force magnitudes from bilateral 3D forces."""
    cfg = config or SegmentationConfig()
    cfg.validate()

    f_left = traj.force_left[:, :3].astype(np.float32)
    f_right = traj.force_right[:, :3].astype(np.float32)

    # Prefer wide-open gripper frames to estimate unloaded sensor static bias.
    if float(np.max(traj.gripper_pos)) >= cfg.open_pos_min:
        open_q = float(np.quantile(traj.gripper_pos, 1.0 - cfg.baseline_open_fraction))
        ref_mask = traj.gripper_pos >= max(cfg.open_pos_min, open_q)
    else:
        raw_mag = np.maximum(np.linalg.norm(f_left, axis=1), np.linalg.norm(f_right, axis=1))
        low_q = float(np.quantile(raw_mag, cfg.baseline_open_fraction))
        ref_mask = raw_mag <= low_q

    if not np.any(ref_mask):
        ref_mask = np.ones(traj.num_frames, dtype=bool)

    left_bias = np.median(f_left[ref_mask], axis=0).astype(np.float32)
    right_bias = np.median(f_right[ref_mask], axis=0).astype(np.float32)

    left_mag = np.linalg.norm(f_left - left_bias, axis=1).astype(np.float32)
    right_mag = np.linalg.norm(f_right - right_bias, axis=1).astype(np.float32)

    left_smooth = _moving_average(left_mag, cfg.smooth_window)
    right_smooth = _moving_average(right_mag, cfg.smooth_window)
    combined = np.maximum(left_smooth, right_smooth)

    return ContactForceProfile(
        left_finger_force=left_smooth,
        right_finger_force=right_smooth,
        combined_force=combined,
        left_bias=left_bias,
        right_bias=right_bias,
    )


def segment_grasp_episodes(
    traj: HandTrajectory,
    config: SegmentationConfig | None = None,
    force_profile: ContactForceProfile | None = None,
    metadata_ref_frames: tuple[int | None, int | None] | None = None,
) -> list[GraspSegment]:
    """Detect contact-based grasp segments with hysteresis thresholding and context padding."""
    cfg = config or SegmentationConfig()
    cfg.validate()

    profile = force_profile or compute_contact_force(traj, cfg)
    force = profile.combined_force
    n = len(force)

    # 1. Hysteresis state machine on max-finger force to detect raw [start, end) intervals
    raw_intervals: list[tuple[int, int]] = []
    in_contact = False
    start_idx = 0
    for t, value in enumerate(force):
        if not in_contact and value >= cfg.force_on:
            in_contact = True
            start_idx = t
        elif in_contact and value < cfg.force_off:
            in_contact = False
            raw_intervals.append((start_idx, t))
    if in_contact:
        raw_intervals.append((start_idx, n))

    if not raw_intervals:
        return []

    # 2. Merge intervals separated by short transient drops
    merged: list[tuple[int, int]] = [raw_intervals[0]]
    for c_start, c_end in raw_intervals[1:]:
        prev_start, prev_end = merged[-1]
        if c_start - prev_end <= cfg.merge_gap_frames:
            merged[-1] = (prev_start, c_end)
        else:
            merged.append((c_start, c_end))

    # 3. Filter out brief accidental touches and optional single-finger contacts
    kept: list[tuple[int, int, int]] = []
    for c_start, c_end in merged:
        if (c_end - c_start) < cfg.min_contact_frames:
            continue
        bilateral_mask = (
            (profile.left_finger_force[c_start:c_end] >= cfg.bilateral_force_threshold)
            & (profile.right_finger_force[c_start:c_end] >= cfg.bilateral_force_threshold)
        )
        max_bilateral_run = _max_contiguous_true_run(bilateral_mask)
        if cfg.require_bilateral_contact and max_bilateral_run < cfg.min_bilateral_frames:
            continue
        kept.append((c_start, c_end, max_bilateral_run))

    if not kept:
        return []

    # 4. Expand each contact interval without overlap and validate unloaded reference frames
    meta_left, meta_right = (
        metadata_ref_frames if metadata_ref_frames is not None else traj.metadata_ref_frames
    )
    segments: list[GraspSegment] = []
    prev_end_frame = 0
    for idx, (c_start, c_end, max_bilateral_run) in enumerate(kept):
        next_contact_start = kept[idx + 1][0] if idx + 1 < len(kept) else n
        seg_start = max(prev_end_frame, c_start - cfg.pre_contact_frames)
        seg_start = min(seg_start, c_start)
        seg_end = min(n, next_contact_start, c_end + cfg.post_contact_frames)

        contact_slice = force[c_start:c_end]
        left_slice = profile.left_finger_force[c_start:c_end]
        right_slice = profile.right_finger_force[c_start:c_end]
        seg_gripper = traj.gripper_pos[seg_start:seg_end]
        min_pos = float(np.min(seg_gripper))

        ref_left, src_left = _resolve_unloaded_reference(
            profile.left_finger_force, seg_start, meta_left, cfg.max_reference_force
        )
        ref_right, src_right = _resolve_unloaded_reference(
            profile.right_finger_force, seg_start, meta_right, cfg.max_reference_force
        )

        segments.append(
            GraspSegment(
                side=traj.side,
                start_frame=seg_start,
                contact_start=c_start,
                contact_end=c_end,
                end_frame=seg_end,
                peak_force=float(np.max(contact_slice)),
                mean_contact_force=float(np.mean(contact_slice)),
                start_gripper_pos=float(traj.gripper_pos[seg_start]),
                min_gripper_pos=min_pos,
                peak_left_force=float(np.max(left_slice)),
                peak_right_force=float(np.max(right_slice)),
                max_bilateral_run=max_bilateral_run,
                reference_frame_left=ref_left,
                reference_frame_right=ref_right,
                reference_source_left=src_left,
                reference_source_right=src_right,
                segment_type=_classify_segment_type(min_pos, cfg),
            )
        )
        prev_end_frame = seg_end

    return segments


def compute_action_deltas(
    gripper_pos: np.ndarray,
    horizon: int = 1,
    target_pos: np.ndarray | None = None,
) -> np.ndarray:
    """Compute future gripper aperture increments delta_w[t, k] = target[t+k+1] - gripper[t].

    Indices past the end of the trajectory are clamped to the final frame.
    Returns an array of shape (T, horizon) with dtype float32.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    pos = np.asarray(gripper_pos, dtype=np.float32).reshape(-1)
    tgt = pos if target_pos is None else np.asarray(target_pos, dtype=np.float32).reshape(-1)
    if len(pos) != len(tgt):
        raise ValueError("gripper_pos and target_pos must have the same length.")
    if len(pos) == 0:
        raise ValueError("gripper_pos must not be empty.")

    n = len(pos)
    t_idx = np.arange(n)[:, None]
    offsets = np.arange(1, horizon + 1)[None, :]
    future_idx = np.minimum(t_idx + offsets, n - 1)
    deltas = tgt[future_idx] - pos[:, None]
    return deltas.astype(np.float32)
