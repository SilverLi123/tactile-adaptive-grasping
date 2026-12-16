"""Behavior-cloning grasping policies: no_tactile MLP, force+GRU, CNN+MLP, and CNN+GRU."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import nn

PolicyArch = Literal["no_tactile", "force_gru", "cnn_mlp", "cnn_gru"]


@dataclass(frozen=True)
class PolicyConfig:
    """Configuration for tactile-guided adaptive grasping policies."""

    arch: PolicyArch = "cnn_mlp"
    history_len: int = 4
    horizon: int = 4
    tactile_channels: int = 6
    tactile_embed_dim: int = 128
    force_dim: int = 12
    force_embed_dim: int = 64
    state_dim: int = 1
    state_embed_dim: int = 32
    hidden_dim: int = 128
    gru_hidden_dim: int = 128
    dropout: float = 0.1

    @property
    def uses_tactile_images(self) -> bool:
        """Whether this architecture consumes 2D visuotactile image streams."""
        return self.arch in ("cnn_mlp", "cnn_gru")

    @property
    def uses_force(self) -> bool:
        """Whether this architecture consumes calibrated bilateral 6D resultant force."""
        return self.arch == "force_gru"

    def validate(self) -> None:
        if self.arch not in ("no_tactile", "force_gru", "cnn_mlp", "cnn_gru"):
            raise ValueError(
                f"Unsupported arch '{self.arch}'. "
                "Expected 'no_tactile', 'force_gru', 'cnn_mlp', or 'cnn_gru'."
            )
        for field_name in (
            "history_len",
            "horizon",
            "tactile_channels",
            "tactile_embed_dim",
            "force_dim",
            "force_embed_dim",
            "state_dim",
            "state_embed_dim",
            "hidden_dim",
            "gru_hidden_dim",
        ):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be >= 1")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0)")


class TactileEncoder(nn.Module):
    """Lightweight 4-layer 2D CNN encoding bilateral tactile images into a compact vector."""

    def __init__(self, in_channels: int = 6, embed_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TactileGraspPolicy(nn.Module):
    """Unified grasping policy supporting no_tactile, cnn_mlp, and cnn_gru architectures.

    ``forward()`` predicts normalized gripper aperture increments ``delta_w_norm`` of shape
    ``(B, horizon)``. Built-in ``action_mean`` and ``action_std`` buffers persist with the
    model ``state_dict`` so ``predict_delta()`` directly outputs physical-scale increments.
    """

    def __init__(self, config: PolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config or PolicyConfig()
        self.config.validate()

        # Persisted action normalization buffers (initialized to identity: mean=0, std=1)
        self.register_buffer("action_mean", torch.zeros(self.config.horizon, dtype=torch.float32))
        self.register_buffer("action_std", torch.ones(self.config.horizon, dtype=torch.float32))

        self.tactile_encoder: TactileEncoder | None = None
        self.force_encoder: nn.Module | None = None
        self.state_encoder: nn.Module | None = None
        self.gru: nn.GRU | None = None

        if self.config.arch == "no_tactile":
            head_in_dim = self.config.history_len * self.config.state_dim
        elif self.config.arch == "force_gru":
            # Register force normalization buffers only on force-based architectures
            # so legacy v1 checkpoints (no_tactile/cnn_mlp/cnn_gru) keep identical state_dict keys.
            self.register_buffer(
                "force_mean", torch.zeros(self.config.force_dim, dtype=torch.float32)
            )
            self.register_buffer(
                "force_std", torch.ones(self.config.force_dim, dtype=torch.float32)
            )
            self.force_encoder = nn.Sequential(
                nn.Linear(self.config.force_dim, self.config.force_embed_dim),
                nn.LayerNorm(self.config.force_embed_dim),
                nn.ReLU(inplace=True),
            )
            self.state_encoder = nn.Sequential(
                nn.Linear(self.config.state_dim, self.config.state_embed_dim),
                nn.ReLU(inplace=True),
            )
            fused_dim = self.config.force_embed_dim + self.config.state_embed_dim
            self.gru = nn.GRU(
                input_size=fused_dim,
                hidden_size=self.config.gru_hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            head_in_dim = self.config.gru_hidden_dim
        else:
            self.tactile_encoder = TactileEncoder(
                in_channels=self.config.tactile_channels,
                embed_dim=self.config.tactile_embed_dim,
            )
            self.state_encoder = nn.Sequential(
                nn.Linear(self.config.state_dim, self.config.state_embed_dim),
                nn.ReLU(inplace=True),
            )
            fused_dim = self.config.tactile_embed_dim + self.config.state_embed_dim
            if self.config.arch == "cnn_mlp":
                head_in_dim = self.config.history_len * fused_dim
            else:
                self.gru = nn.GRU(
                    input_size=fused_dim,
                    hidden_size=self.config.gru_hidden_dim,
                    num_layers=1,
                    batch_first=True,
                )
                head_in_dim = self.config.gru_hidden_dim

        self.head = nn.Sequential(
            nn.Linear(head_in_dim, self.config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.config.hidden_dim, self.config.horizon),
        )

    def set_action_stats(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
        min_std: float = 1e-6,
    ) -> None:
        """Store training-split action mean/std in model buffers for normalization."""
        mean_t = torch.as_tensor(mean, dtype=self.action_mean.dtype, device=self.action_mean.device)
        std_t = torch.as_tensor(std, dtype=self.action_std.dtype, device=self.action_std.device)
        expected = (self.config.horizon,)
        if tuple(mean_t.shape) != expected or tuple(std_t.shape) != expected:
            raise ValueError(
                f"Expected mean/std shape {expected}, got {tuple(mean_t.shape)} and {tuple(std_t.shape)}"
            )
        self.action_mean.copy_(mean_t)
        self.action_std.copy_(torch.clamp(std_t, min=min_std))

    def normalize_action(self, delta: torch.Tensor) -> torch.Tensor:
        """Convert physical-scale delta_w to normalized targets using stored stats."""
        return (delta - self.action_mean) / self.action_std

    def denormalize_action(self, norm_delta: torch.Tensor) -> torch.Tensor:
        """Convert normalized model predictions back to physical-scale delta_w."""
        return norm_delta * self.action_std + self.action_mean

    def set_force_stats(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
        min_std: float = 1e-6,
    ) -> None:
        """Store training-split force mean/std in model buffers for normalization."""
        if not self.config.uses_force:
            raise ValueError(f"Architecture '{self.config.arch}' does not use force stats.")
        mean_t = torch.as_tensor(mean, dtype=self.force_mean.dtype, device=self.force_mean.device)
        std_t = torch.as_tensor(std, dtype=self.force_std.dtype, device=self.force_std.device)
        expected = (self.config.force_dim,)
        if tuple(mean_t.shape) != expected or tuple(std_t.shape) != expected:
            raise ValueError(
                f"Expected force mean/std shape {expected}, got {tuple(mean_t.shape)} and {tuple(std_t.shape)}"
            )
        self.force_mean.copy_(mean_t)
        self.force_std.copy_(torch.clamp(std_t, min=min_std))

    def normalize_force(self, force: torch.Tensor) -> torch.Tensor:
        """Standardize bilateral 6D force vectors using training-split statistics."""
        return (force - self.force_mean) / self.force_std

    def count_parameters(self) -> int:
        """Return the number of trainable parameters in this policy."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        tactile: torch.Tensor | None,
        gripper_pos: torch.Tensor,
        force: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict normalized action increments of shape (B, horizon)."""
        if gripper_pos.ndim != 3:
            raise ValueError(
                f"Expected gripper_pos shape (B, H, {self.config.state_dim}), got {tuple(gripper_pos.shape)}"
            )
        batch_size, hist_len, state_dim = gripper_pos.shape
        if state_dim != self.config.state_dim:
            raise ValueError(f"Expected state_dim={self.config.state_dim}, got {state_dim}")

        if self.config.arch == "no_tactile":
            if hist_len != self.config.history_len:
                raise ValueError(
                    f"no_tactile expects history_len={self.config.history_len}, got {hist_len}"
                )
            flat_state = gripper_pos.flatten(start_dim=1)
            return self.head(flat_state)

        if self.config.arch == "force_gru":
            if force is None:
                raise ValueError("Architecture 'force_gru' requires force input tensor.")
            if force.ndim != 3:
                raise ValueError(
                    f"Expected force shape (B, H, {self.config.force_dim}), got {tuple(force.shape)}"
                )
            if force.shape[0] != batch_size or force.shape[1] != hist_len:
                raise ValueError(
                    f"Mismatched force {tuple(force.shape[:2])} vs gripper_pos {(batch_size, hist_len)}"
                )
            if force.shape[2] != self.config.force_dim:
                raise ValueError(f"Expected force_dim={self.config.force_dim}, got {force.shape[2]}")

            assert self.force_encoder is not None
            assert self.state_encoder is not None
            assert self.gru is not None

            force_norm = self.normalize_force(force)
            force_feats = self.force_encoder(force_norm)
            state_feats = self.state_encoder(gripper_pos)
            fused = torch.cat([force_feats, state_feats], dim=-1)
            _, h_last = self.gru(fused)
            return self.head(h_last[-1])

        if tactile is None:
            raise ValueError(f"Architecture '{self.config.arch}' requires tactile input tensor.")
        if tactile.ndim != 5:
            raise ValueError(
                f"Expected tactile shape (B, H, {self.config.tactile_channels}, h, w), got {tuple(tactile.shape)}"
            )
        if tactile.shape[0] != batch_size or tactile.shape[1] != hist_len:
            raise ValueError(
                f"Mismatched tactile {tuple(tactile.shape[:2])} vs gripper_pos {(batch_size, hist_len)}"
            )
        if tactile.shape[2] != self.config.tactile_channels:
            raise ValueError(
                f"Expected tactile_channels={self.config.tactile_channels}, got {tactile.shape[2]}"
            )

        assert self.tactile_encoder is not None
        assert self.state_encoder is not None

        # Share the 2D CNN across all history frames: (B, H, C, h, w) -> (B*H, C, h, w) -> (B, H, D)
        flat_imgs = tactile.reshape(batch_size * hist_len, *tactile.shape[2:])
        tac_feats = self.tactile_encoder(flat_imgs).reshape(batch_size, hist_len, -1)
        state_feats = self.state_encoder(gripper_pos)
        fused = torch.cat([tac_feats, state_feats], dim=-1)

        if self.config.arch == "cnn_mlp":
            if hist_len != self.config.history_len:
                raise ValueError(
                    f"cnn_mlp expects history_len={self.config.history_len}, got {hist_len}"
                )
            return self.head(fused.flatten(start_dim=1))

        assert self.gru is not None
        _, h_last = self.gru(fused)
        return self.head(h_last[-1])

    def predict_delta(
        self,
        tactile: torch.Tensor | None,
        gripper_pos: torch.Tensor,
        force: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict physical-scale gripper aperture increments of shape (B, horizon)."""
        return self.denormalize_action(self.forward(tactile, gripper_pos, force=force))
