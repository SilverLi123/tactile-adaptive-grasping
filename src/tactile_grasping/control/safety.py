"""Action aggregation (Temporal Ensembling) and multi-layer safety guards for closed-loop control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from tactile_grasping.control.interfaces import GripperCommand

AnchorMode = Literal["measured", "commanded"]
ActionMode = Literal["first_step", "temporal_ensemble"]


@dataclass(frozen=True)
class SafetyConfig:
    """Safety envelopes and command-anchoring settings for closed-loop gripper control."""

    pos_min: float = 0.0
    pos_max: float = 1.0
    max_close_step: float = 0.02
    max_open_step: float = 0.02
    anchor_mode: AnchorMode = "commanded"
    max_tracking_lag: float = 0.30
    enable_force_guard: bool = True
    soft_force_limit: float = 4.0
    hard_force_limit: float = 6.0
    emergency_relief_step: float = 0.005

    def validate(self) -> None:
        if not (0.0 <= self.pos_min < self.pos_max <= 1.0):
            raise ValueError(
                f"Expected 0.0 <= pos_min < pos_max <= 1.0, got [{self.pos_min}, {self.pos_max}]"
            )
        if self.max_close_step <= 0.0 or self.max_open_step <= 0.0:
            raise ValueError("max_close_step and max_open_step must be positive.")
        if self.anchor_mode not in ("measured", "commanded"):
            raise ValueError(f"Unsupported anchor_mode '{self.anchor_mode}'.")
        if self.max_tracking_lag <= 0.0:
            raise ValueError("max_tracking_lag must be positive.")
        if self.soft_force_limit <= 0.0 or self.hard_force_limit < self.soft_force_limit:
            raise ValueError(
                "Expected 0 < soft_force_limit <= hard_force_limit, got "
                f"{self.soft_force_limit} and {self.hard_force_limit}"
            )
        if self.emergency_relief_step < 0.0:
            raise ValueError("emergency_relief_step must be >= 0.0.")


class SafetyGuard:
    """Applies step clamping, optional over-force protection, windup limiting, and position limits."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()
        self.config.validate()

    def apply(
        self,
        w_measured: float,
        w_cmd_prev: float,
        raw_delta_w: float,
        contact_force: float,
        *,
        is_stale: bool = False,
    ) -> GripperCommand:
        """Transform a raw delta_w into a bounded, safe ``GripperCommand``."""
        cfg = self.config
        flags: list[str] = []

        # L0: Guard against NaN / Inf in state or contact force (IEEE-754 NaN >= limit is False!)
        if not (
            np.isfinite(w_measured)
            and np.isfinite(w_cmd_prev)
            and np.isfinite(contact_force)
        ):
            fallback = (
                w_cmd_prev
                if np.isfinite(w_cmd_prev)
                else (w_measured if np.isfinite(w_measured) else cfg.pos_max)
            )
            safe_target = float(np.clip(fallback, cfg.pos_min, cfg.pos_max))
            safe_raw = float(raw_delta_w) if np.isfinite(raw_delta_w) else 0.0
            return GripperCommand(
                target_pos=safe_target,
                raw_delta_w=safe_raw,
                applied_delta_w=0.0,
                safety_flags=("non_finite_state_hold",),
            )

        if not np.isfinite(raw_delta_w):
            raw_delta_w = 0.0
            flags.append("non_finite_zeroed")

        # L0b: Never continue closing on a stale/dropped sensor frame — hold current target
        if is_stale:
            delta = 0.0
            flags.append("stale_obs_hold")
        else:
            # L1: Per-step velocity / increment clamp
            delta = float(np.clip(raw_delta_w, -cfg.max_close_step, cfg.max_open_step))
            if abs(delta - raw_delta_w) > 1e-12:
                flags.append("clamped_step")

        # L2: Over-force protection (can be disabled for pure policy benchmarking)
        if cfg.enable_force_guard:
            if contact_force >= cfg.hard_force_limit:
                if delta < cfg.emergency_relief_step:
                    delta = cfg.emergency_relief_step
                flags.append("emergency_relief")
            elif contact_force >= cfg.soft_force_limit and delta < 0.0:
                delta = 0.0
                flags.append("overforce_block")

        # Anchor relative delta_w to measured position (default) or previous command
        if cfg.anchor_mode == "measured":
            target = w_measured + delta
        else:
            target = w_cmd_prev + delta
            # Prevent integrator windup when physically blocked by a rigid object
            min_allowed = w_measured - cfg.max_tracking_lag
            if target < min_allowed:
                target = min_allowed
                flags.append("anti_windup")

        # L3: Hard mechanical aperture limits
        clipped_target = float(np.clip(target, cfg.pos_min, cfg.pos_max))
        if abs(clipped_target - target) > 1e-12:
            flags.append("pos_limit")

        anchor_ref = w_measured if cfg.anchor_mode == "measured" else w_cmd_prev
        applied_delta = float(clipped_target - anchor_ref)

        return GripperCommand(
            target_pos=clipped_target,
            raw_delta_w=float(raw_delta_w),
            applied_delta_w=applied_delta,
            safety_flags=tuple(flags),
        )


class ActionAggregator:
    """Converts multi-step cumulative delta chunks into a single-step increment.

    Model chunks follow the dataset convention ``chunk[k] = w[t + k + 1] - w[t]``.
    - ``first_step``: directly returns ``chunk[0]``.
    - ``temporal_ensemble``: converts each ``chunk[k]`` into an absolute target for
      step ``t + k + 1``, averages all overlapping predictions for step ``t + 1``
      with exponential decay ``exp(-decay * age)``, and returns ``w_smooth - anchor``.
    """

    def __init__(self, mode: ActionMode = "first_step", ensemble_decay: float = 0.5) -> None:
        if mode not in ("first_step", "temporal_ensemble"):
            raise ValueError(f"Unsupported action mode '{mode}'.")
        if ensemble_decay < 0.0:
            raise ValueError("ensemble_decay must be >= 0.0.")
        self.mode = mode
        self.ensemble_decay = float(ensemble_decay)
        self._buffer: dict[int, list[tuple[int, float]]] = {}

    def reset(self) -> None:
        """Clear stored future target predictions."""
        self._buffer.clear()

    def update(self, step_idx: int, anchor_pos: float, chunk: np.ndarray) -> float:
        """Register ``chunk`` predicted at ``step_idx`` and return the next-step delta_w."""
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            raise ValueError("Predicted action chunk must be non-empty.")

        if self.mode == "first_step":
            return float(arr[0])

        for offset, delta in enumerate(arr):
            target_step = step_idx + 1 + offset
            pred_abs = float(anchor_pos + float(delta))
            self._buffer.setdefault(target_step, []).append((step_idx, pred_abs))

        next_step = step_idx + 1
        candidates = self._buffer.pop(next_step, [])
        # Drop any stale keys if caller skipped steps
        for stale_key in [k for k in self._buffer if k <= next_step]:
            del self._buffer[stale_key]

        weights = np.array(
            [np.exp(-self.ensemble_decay * (step_idx - src_step)) for src_step, _ in candidates],
            dtype=np.float64,
        )
        preds = np.array([pred_pos for _, pred_pos in candidates], dtype=np.float64)
        smooth_target = float(np.sum(weights * preds) / np.sum(weights))
        return float(smooth_target - anchor_pos)
