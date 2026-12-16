"""Closed-loop grasping controller with calibration, history buffering, and telemetry logging."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from tactile_grasping.control.interfaces import (
    BaseGraspPolicy,
    GripperBackend,
    GripperCommand,
    GripperObservation,
    ObservationWindow,
)
from tactile_grasping.control.safety import ActionAggregator, ActionMode, SafetyConfig, SafetyGuard

ControllerState = Literal[
    "IDLE",
    "CALIBRATING",
    "APPROACHING",
    "GRASPING",
    "HOLDING",
    "COMPLETED",
    "ABORTED",
]
ApproachMode = Literal["policy_only", "pre_contact_assist"]


@dataclass(frozen=True)
class ControlConfig:
    """Configuration for ``ClosedLoopGraspController``."""

    control_hz: float = 30.0
    realtime: bool = False
    max_steps: int = 120
    calibration_frames: int = 3
    action_mode: ActionMode = "first_step"
    ensemble_decay: float = 0.5
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    approach_mode: ApproachMode = "policy_only"
    approach_close_step: float = 0.008
    approach_contact_threshold: float = 0.15
    settle_force_min: float = 0.35
    settle_delta_eps: float = 0.0015
    settle_hold_frames: int = 10
    stop_when_settled: bool = False
    image_size: tuple[int, int] = (128, 224)
    use_tactile_diff: bool = True

    def validate(self) -> None:
        if self.control_hz <= 0.0:
            raise ValueError("control_hz must be positive.")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1.")
        if self.calibration_frames < 0:
            raise ValueError("calibration_frames must be >= 0.")
        if self.approach_mode not in ("policy_only", "pre_contact_assist"):
            raise ValueError(f"Unsupported approach_mode '{self.approach_mode}'.")
        if self.approach_close_step <= 0.0:
            raise ValueError("approach_close_step must be positive.")
        if self.settle_hold_frames < 1:
            raise ValueError("settle_hold_frames must be >= 1.")
        self.safety.validate()


def _resize_rgb_uint8(img: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize ``(H, W, 3)`` RGB image to ``target_hw`` using bilinear interpolation."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB tactile image (H, W, 3), got {arr.shape}")
    if arr.shape[:2] == target_hw:
        return arr
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    resized = F.interpolate(tensor, size=target_hw, mode="bilinear", align_corners=False)
    return resized.squeeze(0).permute(1, 2, 0).numpy().astype(np.float32)


class ObservationHistoryBuffer:
    """Maintains zero-bias force calibration, tactile reference frames, and sliding history."""

    def __init__(
        self,
        history_len: int,
        use_tactile: bool = False,
        image_size: tuple[int, int] = (128, 224),
        use_tactile_diff: bool = True,
    ) -> None:
        if history_len < 1:
            raise ValueError("history_len must be >= 1.")
        self.history_len = int(history_len)
        self.use_tactile = bool(use_tactile)
        self.image_size = image_size
        self.use_tactile_diff = bool(use_tactile_diff)

        self.force_bias_left = np.zeros(6, dtype=np.float32)
        self.force_bias_right = np.zeros(6, dtype=np.float32)
        self.ref_left: np.ndarray | None = None
        self.ref_right: np.ndarray | None = None

        self._pos_hist: deque[float] = deque(maxlen=self.history_len)
        self._force_hist: deque[np.ndarray] = deque(maxlen=self.history_len)
        self._tac_hist: deque[np.ndarray] = deque(maxlen=self.history_len)

    def reset(self, keep_calibration: bool = False) -> None:
        """Clear sliding windows (and optionally zero-bias calibration)."""
        self._pos_hist.clear()
        self._force_hist.clear()
        self._tac_hist.clear()
        if not keep_calibration:
            self.force_bias_left = np.zeros(6, dtype=np.float32)
            self.force_bias_right = np.zeros(6, dtype=np.float32)
            self.ref_left = None
            self.ref_right = None

    def calibrate(self, samples: list[GripperObservation]) -> None:
        """Estimate static force bias and unloaded reference images from idle samples."""
        if not samples:
            return
        for s in samples:
            if (
                not np.isfinite(s.gripper_pos)
                or not np.all(np.isfinite(s.force_left))
                or not np.all(np.isfinite(s.force_right))
            ):
                raise ValueError("Non-finite gripper_pos or force sample encountered during calibration.")
        fl = np.stack([s.force_left for s in samples], axis=0)
        fr = np.stack([s.force_right for s in samples], axis=0)
        self.force_bias_left = np.median(fl, axis=0).astype(np.float32)
        self.force_bias_right = np.median(fr, axis=0).astype(np.float32)

        if self.use_tactile:
            last = samples[-1]
            if last.tactile_left is not None and last.tactile_right is not None:
                self.ref_left = _resize_rgb_uint8(last.tactile_left, self.image_size)
                self.ref_right = _resize_rgb_uint8(last.tactile_right, self.image_size)

    def push(self, obs: GripperObservation) -> ObservationWindow:
        """Calibrate one observation, append to the history ring buffer, and return window."""
        if (
            not np.isfinite(obs.gripper_pos)
            or not np.all(np.isfinite(obs.force_left))
            or not np.all(np.isfinite(obs.force_right))
        ):
            raise ValueError("Non-finite gripper_pos or force observation received.")
        f_left = (obs.force_left - self.force_bias_left).astype(np.float32)
        f_right = (obs.force_right - self.force_bias_right).astype(np.float32)
        f_12 = np.concatenate([f_left, f_right], axis=0)

        left_mag = float(np.linalg.norm(f_left[:3]))
        right_mag = float(np.linalg.norm(f_right[:3]))
        contact_force = max(left_mag, right_mag)

        tac_frame: np.ndarray | None = None
        if self.use_tactile:
            if obs.tactile_left is None or obs.tactile_right is None:
                raise ValueError(
                    "ObservationHistoryBuffer configured with use_tactile=True, "
                    "but observation has missing tactile images."
                )
            img_l = _resize_rgb_uint8(obs.tactile_left, self.image_size)
            img_r = _resize_rgb_uint8(obs.tactile_right, self.image_size)
            if self.use_tactile_diff:
                if self.ref_left is None or self.ref_right is None:
                    self.ref_left = img_l.copy()
                    self.ref_right = img_r.copy()
                img_l = (img_l - self.ref_left) / 255.0
                img_r = (img_r - self.ref_right) / 255.0
            else:
                img_l = img_l / 255.0
                img_r = img_r / 255.0
            # Match TactileGraspDataset channel layout: (6, h, w) float32
            tac_frame = np.transpose(np.concatenate([img_l, img_r], axis=-1), (2, 0, 1)).astype(
                np.float32
            )

        # Cold-start replication: fill history_len slots with the first frame (matches dataset)
        fill_count = self.history_len if len(self._pos_hist) == 0 else 1
        for _ in range(fill_count):
            self._pos_hist.append(obs.gripper_pos)
            self._force_hist.append(f_12)
            if tac_frame is not None:
                self._tac_hist.append(tac_frame)

        pos_arr = np.array(self._pos_hist, dtype=np.float32)[:, None]
        force_arr = np.stack(list(self._force_hist), axis=0).astype(np.float32)
        tac_arr = (
            np.stack(list(self._tac_hist), axis=0).astype(np.float32)
            if self.use_tactile
            else None
        )

        return ObservationWindow(
            gripper_pos=pos_arr,
            force=force_arr,
            tactile=tac_arr,
            contact_force=contact_force,
            left_force_mag=left_mag,
            right_force_mag=right_mag,
            latest_pos=obs.gripper_pos,
        )


@dataclass(frozen=True)
class ControlStepRecord:
    """Telemetry recorded at a single closed-loop control tick."""

    step: int
    timestamp: float
    state: ControllerState
    gripper_pos: float
    target_pos: float
    raw_delta_w: float
    applied_delta_w: float
    contact_force: float
    left_force_mag: float
    right_force_mag: float
    force_12d: np.ndarray
    safety_flags: tuple[str, ...]
    inference_ms: float
    raw_chunk: np.ndarray | None = None
    loop_ms: float = 0.0
    is_stale: bool = False


@dataclass
class ControlTrace:
    """Full trajectory log of a closed-loop grasping run."""

    policy_name: str
    records: list[ControlStepRecord] = field(default_factory=list)
    final_state: ControllerState = "IDLE"
    settled_step: int | None = None

    def __len__(self) -> int:
        return len(self.records)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Convert step records into contiguous numpy arrays for plotting or saving."""
        if not self.records:
            return {
                "step": np.zeros(0, dtype=np.int32),
                "timestamp": np.zeros(0, dtype=np.float64),
                "gripper_pos": np.zeros(0, dtype=np.float32),
                "target_pos": np.zeros(0, dtype=np.float32),
                "raw_delta_w": np.zeros(0, dtype=np.float32),
                "applied_delta_w": np.zeros(0, dtype=np.float32),
                "contact_force": np.zeros(0, dtype=np.float32),
                "left_force_mag": np.zeros(0, dtype=np.float32),
                "right_force_mag": np.zeros(0, dtype=np.float32),
                "force_12d": np.zeros((0, 12), dtype=np.float32),
                "inference_ms": np.zeros(0, dtype=np.float32),
                "loop_ms": np.zeros(0, dtype=np.float32),
            }
        return {
            "step": np.array([r.step for r in self.records], dtype=np.int32),
            "timestamp": np.array([r.timestamp for r in self.records], dtype=np.float64),
            "gripper_pos": np.array([r.gripper_pos for r in self.records], dtype=np.float32),
            "target_pos": np.array([r.target_pos for r in self.records], dtype=np.float32),
            "raw_delta_w": np.array([r.raw_delta_w for r in self.records], dtype=np.float32),
            "applied_delta_w": np.array([r.applied_delta_w for r in self.records], dtype=np.float32),
            "contact_force": np.array([r.contact_force for r in self.records], dtype=np.float32),
            "left_force_mag": np.array([r.left_force_mag for r in self.records], dtype=np.float32),
            "right_force_mag": np.array([r.right_force_mag for r in self.records], dtype=np.float32),
            "force_12d": np.stack([r.force_12d for r in self.records], axis=0).astype(np.float32),
            "inference_ms": np.array([r.inference_ms for r in self.records], dtype=np.float32),
            "loop_ms": np.array([r.loop_ms for r in self.records], dtype=np.float32),
        }

    def save_npz(self, path: str | Path) -> Path:
        """Persist numeric trajectory arrays to an ``.npz`` archive."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **self.to_arrays())
        return out_path


class ClosedLoopGraspController:
    """Backend-agnostic 30 Hz closed-loop adaptive grasping controller.

    Orchestrates idle zero-bias calibration, sliding observation history, policy
    inference, optional Temporal Ensembling, multi-layer safety filtering, settle
    detection, and full telemetry logging.
    """

    def __init__(
        self,
        backend: GripperBackend,
        policy: BaseGraspPolicy,
        config: ControlConfig | None = None,
    ) -> None:
        self.backend = backend
        self.policy = policy
        self.config = config or ControlConfig()
        self.config.validate()

        self.history = ObservationHistoryBuffer(
            history_len=policy.history_len,
            use_tactile=policy.uses_tactile_images,
            image_size=self.config.image_size,
            use_tactile_diff=self.config.use_tactile_diff,
        )
        self.aggregator = ActionAggregator(
            mode=self.config.action_mode,
            ensemble_decay=self.config.ensemble_decay,
        )
        self.safety = SafetyGuard(self.config.safety)

        self.state: ControllerState = "IDLE"
        self.step_count: int = 0
        self.last_target_pos: float | None = None
        self.last_observation: GripperObservation | None = None
        self._has_contacted: bool = False
        self._settled_streak: int = 0
        self._trace = ControlTrace(policy_name=self.policy.name)

    @property
    def trace(self) -> ControlTrace:
        return self._trace

    @property
    def is_settled(self) -> bool:
        return self.state == "HOLDING"

    def reset(self) -> None:
        """Reset controller state machine, buffers, policy, and trace."""
        self.policy.reset()
        self.history.reset(keep_calibration=False)
        self.aggregator.reset()
        self.state = "IDLE"
        self.step_count = 0
        self.last_target_pos = None
        self.last_observation = None
        self._has_contacted = False
        self._settled_streak = 0
        self._trace = ControlTrace(policy_name=self.policy.name)

    def calibrate(self) -> None:
        """Collect idle samples to estimate unloaded force bias and tactile reference frames."""
        self.state = "CALIBRATING"
        n_frames = self.config.calibration_frames
        if n_frames <= 0:
            obs = self.backend.get_observation()
            self.last_target_pos = obs.gripper_pos
            self.state = "APPROACHING"
            return

        samples: list[GripperObservation] = []
        period = 1.0 / self.config.control_hz
        for i in range(n_frames):
            t0 = time.monotonic()
            obs = self.backend.get_observation()
            samples.append(obs)
            self.backend.send_target(obs.gripper_pos)
            self.backend.step()
            if self.config.realtime and i + 1 < n_frames:
                rem = period - (time.monotonic() - t0)
                if rem > 0.0:
                    time.sleep(rem)

        self.history.calibrate(samples)
        self.last_target_pos = samples[-1].gripper_pos
        self.state = "APPROACHING"

    def step_once(self) -> ControlStepRecord:
        """Execute a single closed-loop control step and advance the backend once."""
        if self.state in ("IDLE", "CALIBRATING"):
            self.calibrate()

        t_tick_start = time.perf_counter()
        obs = self.backend.get_observation()
        self.last_observation = obs
        window = self.history.push(obs)

        if self.last_target_pos is None:
            self.last_target_pos = obs.gripper_pos

        if not obs.is_stale and window.contact_force >= self.config.approach_contact_threshold:
            self._has_contacted = True

        use_assist = (
            self.config.approach_mode == "pre_contact_assist" and not self._has_contacted
        )

        t0 = time.perf_counter()
        if obs.is_stale:
            raw_chunk = np.zeros(self.policy.horizon, dtype=np.float32)
        elif use_assist:
            raw_chunk = -self.config.approach_close_step * np.arange(
                1, self.policy.horizon + 1, dtype=np.float32
            )
            self.state = "APPROACHING"
        else:
            raw_chunk = self.policy.predict_chunk(window)
            if self.state == "APPROACHING":
                self.state = "GRASPING"
        infer_ms = (time.perf_counter() - t0) * 1000.0

        anchor_pos = (
            obs.gripper_pos
            if self.config.safety.anchor_mode == "measured"
            else self.last_target_pos
        )
        agg_delta = (
            0.0
            if obs.is_stale
            else self.aggregator.update(self.step_count, anchor_pos, raw_chunk)
        )
        cmd: GripperCommand = self.safety.apply(
            w_measured=obs.gripper_pos,
            w_cmd_prev=self.last_target_pos,
            raw_delta_w=agg_delta,
            contact_force=window.contact_force,
            is_stale=obs.is_stale,
        )

        self.backend.send_target(cmd.target_pos)
        self.backend.step()
        self.last_target_pos = cmd.target_pos
        loop_ms = (time.perf_counter() - t_tick_start) * 1000.0

        # Track grasp convergence -> HOLDING state (never settle on stale frames)
        if (
            not obs.is_stale
            and window.contact_force >= self.config.settle_force_min
            and abs(cmd.applied_delta_w) <= self.config.settle_delta_eps
        ):
            self._settled_streak += 1
        else:
            self._settled_streak = 0

        if self._settled_streak >= self.config.settle_hold_frames:
            if self._trace.settled_step is None:
                self._trace.settled_step = self.step_count
            self.state = "HOLDING"
        elif not use_assist and self._has_contacted and self.state != "HOLDING":
            self.state = "GRASPING"

        record = ControlStepRecord(
            step=self.step_count,
            timestamp=obs.timestamp,
            state=self.state,
            gripper_pos=obs.gripper_pos,
            target_pos=cmd.target_pos,
            raw_delta_w=cmd.raw_delta_w,
            applied_delta_w=cmd.applied_delta_w,
            contact_force=window.contact_force,
            left_force_mag=window.left_force_mag,
            right_force_mag=window.right_force_mag,
            force_12d=window.force[-1].copy(),
            safety_flags=cmd.safety_flags,
            inference_ms=infer_ms,
            raw_chunk=np.asarray(raw_chunk, dtype=np.float32).copy(),
            loop_ms=loop_ms,
            is_stale=obs.is_stale,
        )
        self._trace.records.append(record)
        self.step_count += 1
        return record

    def run(
        self,
        max_steps: int | None = None,
        stop_when_settled: bool | None = None,
    ) -> ControlTrace:
        """Run the closed-loop controller for up to ``max_steps`` ticks."""
        limit = self.config.max_steps if max_steps is None else int(max_steps)
        early_stop = (
            self.config.stop_when_settled
            if stop_when_settled is None
            else bool(stop_when_settled)
        )
        period = 1.0 / self.config.control_hz

        if self.state == "IDLE":
            self.calibrate()

        loop_start = time.monotonic()
        try:
            for tick in range(limit):
                self.step_once()
                if early_stop and self.is_settled:
                    break
                if self.config.realtime:
                    next_deadline = loop_start + (tick + 1) * period
                    rem = next_deadline - time.monotonic()
                    if rem > 0.0:
                        time.sleep(rem)
            self._trace.final_state = self.state if self.is_settled else "COMPLETED"
        except Exception:
            self.state = "ABORTED"
            self._trace.final_state = "ABORTED"
            raise

        return self._trace
