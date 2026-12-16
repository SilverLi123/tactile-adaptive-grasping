"""Unified observation, command, backend, and policy interfaces for closed-loop grasping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class GripperObservation:
    """Single-step synchronized observation from a simulated or real gripper backend.

    Conventions strictly match TacVerse / XTac-UMI G1:
    - ``gripper_pos`` is normalized in ``[0.0, 1.0]`` (``0.0`` = closed, ``1.0`` = open).
    - ``force_left`` and ``force_right`` are 6D resultant wrenches ``[fx, fy, fz, tx, ty, tz]``.
    - ``tactile_left`` and ``tactile_right`` are optional RGB ``uint8`` images ``(H, W, 3)``.
    """

    timestamp: float
    gripper_pos: float
    force_left: np.ndarray
    force_right: np.ndarray
    tactile_left: np.ndarray | None = None
    tactile_right: np.ndarray | None = None
    is_stale: bool = False

    def __post_init__(self) -> None:
        fl = np.asarray(self.force_left, dtype=np.float32)
        fr = np.asarray(self.force_right, dtype=np.float32)
        if fl.shape != (6,) or fr.shape != (6,):
            raise ValueError(
                f"Expected force_left/force_right shape (6,), got {fl.shape} and {fr.shape}"
            )
        object.__setattr__(self, "force_left", fl)
        object.__setattr__(self, "force_right", fr)
        object.__setattr__(self, "gripper_pos", float(self.gripper_pos))
        object.__setattr__(self, "timestamp", float(self.timestamp))

    @property
    def force_12d(self) -> np.ndarray:
        """Concatenated bilateral 12D force vector ``[left_6d, right_6d]``."""
        return np.concatenate([self.force_left, self.force_right], axis=0).astype(np.float32)

    @property
    def left_force_mag(self) -> float:
        """Euclidean norm of left fingertip 3D force ``||[fx, fy, fz]||``."""
        return float(np.linalg.norm(self.force_left[:3]))

    @property
    def right_force_mag(self) -> float:
        """Euclidean norm of right fingertip 3D force ``||[fx, fy, fz]||``."""
        return float(np.linalg.norm(self.force_right[:3]))

    @property
    def contact_force_mag(self) -> float:
        """Max bilateral fingertip 3D force magnitude (matches Module 2 convention)."""
        return max(self.left_force_mag, self.right_force_mag)


@dataclass(frozen=True)
class ObservationWindow:
    """Calibrated sliding history window ready for closed-loop policy inference."""

    gripper_pos: np.ndarray          # (H, 1) float32
    force: np.ndarray                # (H, 12) float32 zero-bias calibrated
    tactile: np.ndarray | None       # (H, 6, h, w) float32 or None
    contact_force: float             # latest calibrated max(||f_l[:3]||, ||f_r[:3]||)
    left_force_mag: float            # latest calibrated left 3D force magnitude
    right_force_mag: float           # latest calibrated right 3D force magnitude
    latest_pos: float                # latest measured normalized gripper_pos


@dataclass(frozen=True)
class GripperCommand:
    """Action command produced by the closed-loop controller after safety filtering."""

    target_pos: float
    raw_delta_w: float
    applied_delta_w: float
    safety_flags: tuple[str, ...] = ()


@runtime_checkable
class GripperBackend(Protocol):
    """Minimal hardware/simulator backend protocol shared by MuJoCo and Xense SDK."""

    def get_observation(self) -> GripperObservation:
        """Read the latest synchronized gripper aperture, forces, and optional tactile images."""
        ...

    def send_target(self, target_pos: float) -> None:
        """Command a normalized target gripper aperture in ``[0.0, 1.0]``."""
        ...

    def step(self) -> None:
        """Advance simulation by one control interval (no-op on real hardware backends)."""
        ...

    def close(self) -> None:
        """Safely release simulator or hardware resources."""
        ...


@runtime_checkable
class BaseGraspPolicy(Protocol):
    """Common interface for learned checkpoints and rule-based closed-loop grasping policies."""

    @property
    def name(self) -> str:
        """Human-readable identifier used in reports and traces."""
        ...

    @property
    def history_len(self) -> int:
        """Required number of history frames ``H``."""
        ...

    @property
    def horizon(self) -> int:
        """Number of future relative increments predicted per step."""
        ...

    @property
    def uses_tactile_images(self) -> bool:
        """Whether this policy consumes 2D visuotactile image windows."""
        ...

    def reset(self) -> None:
        """Reset any internal policy state before a new grasp episode."""
        ...

    def predict_chunk(self, window: ObservationWindow) -> np.ndarray:
        """Predict physical-scale cumulative increments ``w[t+k+1] - w[t]`` of shape ``(horizon,)``."""
        ...
