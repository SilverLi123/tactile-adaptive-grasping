"""Closed-loop policy adapters for learned checkpoints and rule-based baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tactile_grasping.control.interfaces import ObservationWindow
from tactile_grasping.models import TactileGraspPolicy
from tactile_grasping.train.trainer import load_checkpoint, resolve_device


class LearnedPolicyAdapter:
    """Wraps a trained ``TactileGraspPolicy`` checkpoint for closed-loop execution.

    Works seamlessly with ``no_tactile``, ``force_gru``, ``cnn_mlp``, and ``cnn_gru``
    without modifying any training or model code.
    """

    def __init__(
        self,
        policy: TactileGraspPolicy,
        device: str | torch.device = "auto",
        name: str | None = None,
        force_scale: float = 1.0,
    ) -> None:
        self.device = resolve_device(device) if isinstance(device, str) else device
        self.policy = policy.to(self.device)
        self.policy.eval()
        self._name = name or self.policy.config.arch
        self.force_scale = float(force_scale)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str = "auto",
        name: str | None = None,
        force_scale: float = 1.0,
    ) -> LearnedPolicyAdapter:
        """Load a saved ``best.pt`` / ``last.pt`` checkpoint directly into a closed-loop adapter."""
        resolved_device = resolve_device(device)
        policy, _ = load_checkpoint(Path(checkpoint_path), device=resolved_device)
        resolved_name = name or f"{policy.config.arch}({Path(checkpoint_path).parent.name})"
        return cls(
            policy=policy,
            device=resolved_device,
            name=resolved_name,
            force_scale=force_scale,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def history_len(self) -> int:
        return self.policy.config.history_len

    @property
    def horizon(self) -> int:
        return self.policy.config.horizon

    @property
    def uses_tactile_images(self) -> bool:
        return self.policy.config.uses_tactile_images

    def reset(self) -> None:
        """Stateless per-window forward pass; nothing to clear."""

    @torch.inference_mode()
    def predict_chunk(self, window: ObservationWindow) -> np.ndarray:
        gripper_t = torch.from_numpy(window.gripper_pos[None, ...]).to(
            device=self.device, dtype=torch.float32
        )

        tactile_t: torch.Tensor | None = None
        if self.uses_tactile_images:
            if window.tactile is None:
                raise ValueError(
                    f"Policy '{self.name}' requires tactile images, but backend returned None."
                )
            tactile_t = torch.from_numpy(window.tactile[None, ...]).to(
                device=self.device, dtype=torch.float32
            )

        force_t: torch.Tensor | None = None
        if self.policy.config.uses_force:
            scaled_force = window.force * self.force_scale
            force_t = torch.from_numpy(scaled_force[None, ...]).to(
                device=self.device, dtype=torch.float32
            )

        pred = self.policy.predict_delta(tactile_t, gripper_t, force=force_t)
        return pred.squeeze(0).detach().cpu().numpy().astype(np.float32)


class ForceThresholdPolicy:
    """Classical tactile force-feedback baseline: close -> gentle ramp -> deadband hold -> relief.

    Useful both as a physics-grounded benchmark baseline and for validating simulator
    contact dynamics before evaluating learned policies.
    """

    def __init__(
        self,
        close_step: float = 0.012,
        contact_on: float = 0.25,
        target_force_low: float = 1.0,
        target_force_high: float = 1.8,
        ramp_scale: float = 0.30,
        relief_gain: float = 0.0025,
        max_relief_step: float = 0.008,
        horizon: int = 1,
        name: str = "force_threshold",
    ) -> None:
        if not (0.0 < contact_on <= target_force_low <= target_force_high):
            raise ValueError(
                "Expected 0 < contact_on <= target_force_low <= target_force_high."
            )
        if close_step <= 0.0:
            raise ValueError("close_step must be positive.")
        self.close_step = float(close_step)
        self.contact_on = float(contact_on)
        self.target_force_low = float(target_force_low)
        self.target_force_high = float(target_force_high)
        self.ramp_scale = float(ramp_scale)
        self.relief_gain = float(relief_gain)
        self.max_relief_step = float(max_relief_step)
        self._horizon = int(horizon)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def history_len(self) -> int:
        return 1

    @property
    def horizon(self) -> int:
        return self._horizon

    @property
    def uses_tactile_images(self) -> bool:
        return False

    def reset(self) -> None:
        """Stateless reactive controller."""

    def predict_chunk(self, window: ObservationWindow) -> np.ndarray:
        f = window.contact_force
        if f < self.contact_on:
            delta = -self.close_step
        elif f < self.target_force_low:
            span = max(self.target_force_low - self.contact_on, 1e-6)
            frac = (self.target_force_low - f) / span
            delta = -self.close_step * self.ramp_scale * (0.25 + 0.75 * frac)
        elif f <= self.target_force_high:
            delta = 0.0
        else:
            delta = min(self.relief_gain * (f - self.target_force_high), self.max_relief_step)

        steps = np.arange(1, self._horizon + 1, dtype=np.float32)
        return (delta * steps).astype(np.float32)


class OpenLoopClosePolicy:
    """Blind position-only baseline that closes toward a fixed target aperture."""

    def __init__(
        self,
        target_pos: float = 0.25,
        close_step: float = 0.01,
        horizon: int = 1,
        name: str = "open_loop_blind",
    ) -> None:
        if not (0.0 <= target_pos <= 1.0):
            raise ValueError(f"target_pos must be in [0, 1], got {target_pos}")
        if close_step <= 0.0:
            raise ValueError("close_step must be positive.")
        self.target_pos = float(target_pos)
        self.close_step = float(close_step)
        self._horizon = int(horizon)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def history_len(self) -> int:
        return 1

    @property
    def horizon(self) -> int:
        return self._horizon

    @property
    def uses_tactile_images(self) -> bool:
        return False

    def reset(self) -> None:
        """Stateless blind baseline."""

    def predict_chunk(self, window: ObservationWindow) -> np.ndarray:
        err = self.target_pos - window.latest_pos
        step_delta = float(np.clip(err, -self.close_step, self.close_step))
        chunk = np.zeros(self._horizon, dtype=np.float32)
        for k in range(self._horizon):
            chunk[k] = float(np.clip(err, -(k + 1) * self.close_step, (k + 1) * self.close_step))
        chunk[0] = step_delta
        return chunk
