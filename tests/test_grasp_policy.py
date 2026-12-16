"""Unit tests for tactile-guided grasping policy architectures."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tactile_grasping.models import (
    CompactTactileEncoder,
    PolicyConfig,
    TactileEncoder,
    TactileGraspPolicy,
)


@pytest.mark.parametrize(
    "arch",
    [
        "no_tactile",
        "force_gru",
        "res_force_gru",
        "cnn_mlp",
        "cnn_gru",
        "res_cnn_gru",
        "res_multimodal_gru",
    ],
)
def test_policy_forward_shapes_and_gradients(arch: str) -> None:
    cfg = PolicyConfig(arch=arch, history_len=4, horizon=4)  # type: ignore[arg-type]
    policy = TactileGraspPolicy(cfg)
    policy.train()

    tactile = torch.randn(2, 4, 6, 128, 224)
    gripper_pos = torch.rand(2, 4, 1)
    force = torch.randn(2, 4, 12)

    pred_norm = policy(tactile, gripper_pos, force=force)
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

    force_policy = TactileGraspPolicy(PolicyConfig(arch="force_gru", history_len=4, horizon=4))
    with pytest.raises(ValueError, match="requires force"):
        force_policy(None, torch.rand(2, 4, 1), force=None)


def test_force_gru_ignores_images_and_preserves_legacy_state_dict() -> None:
    # Legacy architectures must not carry force_mean/std keys so old v1 checkpoints load strictly
    for legacy_arch in ("no_tactile", "cnn_mlp", "cnn_gru"):
        legacy = TactileGraspPolicy(PolicyConfig(arch=legacy_arch))  # type: ignore[arg-type]
        assert "force_mean" not in legacy.state_dict()
        assert "force_std" not in legacy.state_dict()

    cfg = PolicyConfig(arch="force_gru", history_len=4, horizon=4, dropout=0.0)
    policy = TactileGraspPolicy(cfg)
    policy.eval()

    mean = np.linspace(-1.0, 1.0, 12, dtype=np.float32)
    std = np.linspace(0.5, 2.0, 12, dtype=np.float32)
    policy.set_force_stats(mean, std)

    gripper_pos = torch.rand(2, 4, 1)
    force = torch.randn(2, 4, 12)
    with torch.no_grad():
        out_none = policy.predict_delta(None, gripper_pos, force=force)
        out_noise = policy.predict_delta(torch.randn(2, 4, 6, 32, 56), gripper_pos, force=force)
    assert torch.allclose(out_none, out_noise)

    reloaded = TactileGraspPolicy(cfg)
    reloaded.load_state_dict(policy.state_dict())
    reloaded.eval()
    with torch.no_grad():
        out_reloaded = reloaded.predict_delta(None, gripper_pos, force=force)
    assert torch.allclose(out_none, out_reloaded, atol=1e-6)


def test_res_force_gru_zero_init_log_compression_and_gradient_wakeup() -> None:
    cfg = PolicyConfig(arch="res_force_gru", history_len=4, horizon=4, hidden_dim=32, dropout=0.0)
    policy = TactileGraspPolicy(cfg)
    policy.eval()

    # 1) Signed log1p compression bounds extreme forces symmetrically while preserving small signals
    raw_force = torch.tensor([[[-10.0, -0.05, 0.0, 0.05, 10.0] + [0.0] * 7]], dtype=torch.float32)
    compressed = policy.normalize_force(raw_force)
    assert torch.isclose(compressed[0, 0, 0], -compressed[0, 0, 4], atol=1e-6)
    assert abs(float(compressed[0, 0, 4])) < 2.5  # log1p(10) ~ 2.398

    # 2) At init, zero-initialized residual branch outputs exact 0 regardless of force input
    gripper_pos = torch.rand(3, 4, 1)
    with torch.no_grad():
        out_zero_f = policy(None, gripper_pos, force=torch.zeros(3, 4, 12))
        out_huge_f = policy(None, gripper_pos, force=torch.randn(3, 4, 12) * 50.0)
        assert policy.base_head is not None
        out_base = policy.base_head(gripper_pos.flatten(start_dim=1))
    assert torch.allclose(out_zero_f, out_base, atol=1e-6)
    assert torch.allclose(out_huge_f, out_base, atol=1e-6)

    # 3) After 2 AdamW steps, the residual branch wakes up and responds to force input
    policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-2)
    target = torch.ones(3, 4)
    force = torch.randn(3, 4, 12)
    assert policy.force_encoder is not None
    before_w = policy.force_encoder[0].weight.detach().clone()
    for _ in range(3):
        opt.zero_grad()
        loss = (policy(None, gripper_pos, force=force) - target).pow(2).mean()
        loss.backward()
        opt.step()
    assert not torch.allclose(policy.force_encoder[0].weight.detach(), before_w)


def test_compact_encoder_and_res_multimodal_gru_zero_init_and_reload() -> None:
    enc = CompactTactileEncoder(in_channels=6, embed_dim=64, dropout=0.2)
    enc.eval()
    for h, w in [(64, 112), (128, 224)]:
        assert enc(torch.randn(2, 6, h, w)).shape == (2, 64)

    cfg = PolicyConfig(
        arch="res_multimodal_gru",
        history_len=4,
        horizon=4,
        tactile_embed_dim=64,
        hidden_dim=32,
        gru_hidden_dim=32,
        dropout=0.0,
    )
    policy = TactileGraspPolicy(cfg)
    policy.eval()

    gripper_pos = torch.rand(2, 4, 1)
    tactile = torch.randn(2, 4, 6, 32, 56)
    force = torch.randn(2, 4, 12)
    with torch.no_grad():
        assert policy.base_head is not None
        out_base = policy.base_head(gripper_pos.flatten(start_dim=1))
        out_init = policy(tactile, gripper_pos, force=force)
    assert torch.allclose(out_init, out_base, atol=1e-6)

    # Missing either modality raises a clear error
    with pytest.raises(ValueError, match="requires tactile"):
        policy(None, gripper_pos, force=force)
    with pytest.raises(ValueError, match="requires force"):
        policy(tactile, gripper_pos, force=None)

    # Verify strict state_dict reload preserves force & action buffers
    policy.set_force_stats(np.zeros(12, dtype=np.float32), np.full(12, 2.0, dtype=np.float32))
    reloaded = TactileGraspPolicy(cfg)
    reloaded.load_state_dict(policy.state_dict())
    reloaded.eval()
    with torch.no_grad():
        assert torch.allclose(
            policy.predict_delta(tactile, gripper_pos, force=force),
            reloaded.predict_delta(tactile, gripper_pos, force=force),
            atol=1e-6,
        )


@pytest.mark.parametrize(
    "arch",
    ["no_tactile", "force_gru", "res_force_gru", "res_cnn_gru", "res_multimodal_gru"],
)
def test_current_state_only_masks_past_positions_but_keeps_tactile_history(arch: str) -> None:
    cfg = PolicyConfig(
        arch=arch,  # type: ignore[arg-type]
        history_len=4,
        horizon=4,
        tactile_embed_dim=32,
        hidden_dim=32,
        gru_hidden_dim=32,
        dropout=0.0,
        current_state_only=True,
    )
    policy = TactileGraspPolicy(cfg)
    # Give residual output layer non-zero weights so tactile sensitivity is observable
    if cfg.is_residual:
        torch.nn.init.normal_(policy.head[-1].weight, std=0.2)
    policy.eval()

    g1 = torch.rand(2, 4, 1)
    g2 = g1.clone()
    g2[:, :-1, :] = torch.randn(2, 3, 1) * 50.0  # drastically alter past gripper positions

    tactile = torch.randn(2, 4, 6, 32, 56)
    force = torch.randn(2, 4, 12)

    with torch.no_grad():
        out1 = policy(tactile, g1, force=force)
        out2 = policy(tactile, g2, force=force)
    assert torch.allclose(out1, out2, atol=1e-6)

    # Confirm past tactile/force history STILL influences GRU output
    if cfg.uses_force:
        f_alt = force.clone()
        f_alt[:, :-1, :] += 5.0
        with torch.no_grad():
            out_f_alt = policy(tactile, g1, force=f_alt)
        assert not torch.allclose(out1, out_f_alt)
    elif cfg.uses_tactile_images:
        t_alt = tactile.clone()
        t_alt[:, :-1, ...] += 2.0
        with torch.no_grad():
            out_t_alt = policy(t_alt, g1, force=force)
        assert not torch.allclose(out1, out_t_alt)
