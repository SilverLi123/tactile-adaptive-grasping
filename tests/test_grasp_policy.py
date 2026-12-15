"""Unit tests for tactile-guided grasping policy architectures."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tactile_grasping.models import PolicyConfig, TactileEncoder, TactileGraspPolicy


@pytest.mark.parametrize("arch", ["no_tactile", "cnn_mlp", "cnn_gru"])
def test_policy_forward_shapes_and_gradients(arch: str) -> None:
    cfg = PolicyConfig(arch=arch, history_len=4, horizon=4)  # type: ignore[arg-type]
    policy = TactileGraspPolicy(cfg)
    policy.train()

    tactile = torch.randn(2, 4, 6, 128, 224)
    gripper_pos = torch.rand(2, 4, 1)

    pred_norm = policy(tactile, gripper_pos)
    assert pred_norm.shape == (2, 4)
    assert pred_norm.dtype == torch.float32
    assert torch.isfinite(pred_norm).all()

    loss = pred_norm.pow(2).mean()
    loss.backward()

    # Verify gradients reach every trainable parameter
    for name, param in policy.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_no_tactile_completely_ignores_tactile_input() -> None:
    policy = TactileGraspPolicy(PolicyConfig(arch="no_tactile", history_len=4, horizon=4, dropout=0.0))
    policy.eval()

    gripper_pos = torch.rand(3, 4, 1)
    tactile_zeros = torch.zeros(3, 4, 6, 32, 56)
    tactile_noise = torch.randn(3, 4, 6, 32, 56) * 50.0

    with torch.no_grad():
        out_none = policy(None, gripper_pos)
        out_zeros = policy(tactile_zeros, gripper_pos)
        out_noise = policy(tactile_noise, gripper_pos)

    assert torch.allclose(out_none, out_zeros)
    assert torch.allclose(out_none, out_noise)


def test_action_normalization_buffers_and_state_dict_persistence() -> None:
    cfg = PolicyConfig(arch="cnn_mlp", history_len=4, horizon=4, dropout=0.0)
    policy = TactileGraspPolicy(cfg)
    policy.eval()

    mean = np.array([-0.00037, -0.00071, -0.00101, -0.00129], dtype=np.float32)
    std = np.array([0.00251, 0.00467, 0.00657, 0.00828], dtype=np.float32)
    policy.set_action_stats(mean, std)

    raw_delta = torch.tensor([[0.001, -0.002, 0.0, -0.005]], dtype=torch.float32)
    norm_delta = policy.normalize_action(raw_delta)
    restored = policy.denormalize_action(norm_delta)
    assert torch.allclose(raw_delta, restored, atol=1e-6)

    # Verify action_mean/std persist cleanly across state_dict save/load
    reloaded = TactileGraspPolicy(cfg)
    reloaded.load_state_dict(policy.state_dict())
    reloaded.eval()

    tactile = torch.randn(2, 4, 6, 32, 56)
    gripper_pos = torch.rand(2, 4, 1)
    with torch.no_grad():
        pred1 = policy.predict_delta(tactile, gripper_pos)
        pred2 = reloaded.predict_delta(tactile, gripper_pos)
    assert torch.allclose(pred1, pred2, atol=1e-6)


def test_tactile_encoder_handles_arbitrary_resolution() -> None:
    encoder = TactileEncoder(in_channels=6, embed_dim=64)
    for h, w in [(64, 112), (128, 224), (96, 96)]:
        out = encoder(torch.randn(2, 6, h, w))
        assert out.shape == (2, 64)


def test_cnn_gru_accepts_variable_sequence_length() -> None:
    policy = TactileGraspPolicy(PolicyConfig(arch="cnn_gru", history_len=4, horizon=2))
    policy.eval()
    with torch.no_grad():
        out = policy(torch.randn(1, 6, 6, 32, 56), torch.rand(1, 6, 1))
    assert out.shape == (1, 2)


def test_policy_config_and_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unsupported arch"):
        PolicyConfig(arch="transformer").validate()  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="dropout"):
        PolicyConfig(dropout=1.0).validate()

    policy = TactileGraspPolicy(PolicyConfig(arch="cnn_mlp", history_len=4, horizon=4))
    with pytest.raises(ValueError, match="requires tactile"):
        policy(None, torch.rand(2, 4, 1))

    with pytest.raises(ValueError, match="Expected mean/std shape"):
        policy.set_action_stats(np.zeros(2), np.ones(2))
