"""Offline unit tests for the behavior-cloning trainer and evaluation utilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from torch.utils.data import DataLoader

from tactile_grasping.data import TactileGraspDataset
from tactile_grasping.models import PolicyConfig
from tactile_grasping.train import (
    EvalMetrics,
    TrainConfig,
    augment_tactile_batch,
    evaluate_policy,
    evaluate_zero_baseline,
    load_checkpoint,
    prepare_tactile_batch,
    train_policy,
)


def _create_tiny_processed_dataset(root: Path, image_size: tuple[int, int] = (16, 28)) -> Path:
    """Create a small learnable processed dataset on disk without video encoding."""
    h, w = image_size
    seg_dir = root / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    segments_meta = []
    for seg_id, split in [(0, "train"), (1, "train"), (2, "val")]:
        n = 30
        # First 12 frames: closing steadily (delta_w = -0.02/frame), dark tactile (no contact yet)
        # Last 18 frames: holding steady (delta_w = 0.0), bright tactile deformation
        pos = np.concatenate(
            [
                np.linspace(0.52, 0.28, 12, dtype=np.float32),
                np.full(18, 0.28, dtype=np.float32),
            ]
        )
        ref = np.full((h, w, 3), 20, dtype=np.uint8)
        tac_l = np.full((n, h, w, 3), 20, dtype=np.uint8)
        tac_r = np.full((n, h, w, 3), 20, dtype=np.uint8)
        tac_l[12:] = 200
        tac_r[12:] = 200

        force_l = np.zeros((n, 6), dtype=np.float32)
        force_r = np.zeros((n, 6), dtype=np.float32)
        force_l[12:, 2] = 3.0
        force_r[12:, 2] = 3.0

        rel_file = f"segments/seg_{seg_id:05d}.npz"
        np.savez(
            root / rel_file,
            tactile_left=tac_l,
            tactile_right=tac_r,
            ref_left=ref,
            ref_right=ref,
            gripper_pos=pos,
            force_left=force_l,
            force_right=force_r,
            timestamps=np.arange(n, dtype=np.float32) / 30.0,
        )
        segments_meta.append(
            {
                "segment_id": seg_id,
                "file": rel_file,
                "task_name": "synthetic_egg",
                "episode_index": seg_id,
                "side": "right",
                "split": split,
                "start_frame": 0,
                "contact_start": 12,
                "contact_end": 30,
                "end_frame": 30,
                "num_frames": n,
                "peak_force": 3.0,
                "peak_left_force": 3.0,
                "peak_right_force": 3.0,
                "max_bilateral_run": 18,
                "min_gripper_pos": 0.28,
                "segment_type": "object_grasp",
                "reference_frame_left": 0,
                "reference_frame_right": 0,
                "reference_source_left": "segment_start",
                "reference_source_right": "segment_start",
            }
        )

    manifest = {
        "format_version": 1,
        "image_size": [h, w],
        "val_ratio": 0.33,
        "sides": ["right"],
        "segments": segments_meta,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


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
def test_train_policy_end_to_end_and_checkpoint_reload(tmp_path: Path, arch: str) -> None:
    proc_dir = _create_tiny_processed_dataset(tmp_path / "processed")
    train_ds = TactileGraspDataset(proc_dir, split="train", history_len=4, horizon=4, cache_in_memory=True)
    val_ds = TactileGraspDataset(proc_dir, split="val", history_len=4, horizon=4, cache_in_memory=True)

    out_dir = tmp_path / f"run_{arch}"
    policy_cfg = PolicyConfig(arch=arch, history_len=4, horizon=4, hidden_dim=32, tactile_embed_dim=32, gru_hidden_dim=32)  # type: ignore[arg-type]
    train_cfg = TrainConfig(
        epochs=4,
        batch_size=8,
        lr=5e-3,
        use_weighted_sampler=True,
        active_weight=3.0,
        device="cpu",
        seed=7,
    )

    result = train_policy(
        train_dataset=train_ds,
        val_dataset=val_ds,
        policy_config=policy_cfg,
        train_config=train_cfg,
        output_dir=out_dir,
        verbose=False,
    )

    assert result.best_checkpoint.exists()
    assert (out_dir / "history.json").exists()
    assert len(result.history) == 4
    assert 1 <= result.best_epoch <= 4
    assert result.best_val_metrics.num_samples == len(val_ds)
    assert result.best_val_metrics.num_active_samples > 0

    # Loss should drop cleanly on this learnable synthetic pattern
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]

    # Reload checkpoint and verify predictions & metrics reproduce identically
    reloaded, payload = load_checkpoint(result.best_checkpoint, device="cpu")
    assert payload["policy_config"]["arch"] == arch
    re_eval = evaluate_policy(
        reloaded,
        val_ds,
        device=torch.device("cpu"),
        return_predictions=True,
    )
    assert isinstance(re_eval, tuple)
    re_metrics, preds, targets = re_eval
    assert isinstance(re_metrics, EvalMetrics)
    assert preds.shape == (len(val_ds), 4)
    assert targets.shape == (len(val_ds), 4)
    assert np.isclose(re_metrics.loss, result.best_val_metrics.loss, atol=1e-5)
    assert np.isclose(re_metrics.active_mae, result.best_val_metrics.active_mae, atol=1e-5)


def test_zero_baseline_metrics_exact(tmp_path: Path) -> None:
    proc_dir = _create_tiny_processed_dataset(tmp_path / "processed")
    val_ds = TactileGraspDataset(proc_dir, split="val", history_len=4, horizon=4)

    z = evaluate_zero_baseline(val_ds, active_threshold=0.001)
    assert z.num_samples == len(val_ds)
    assert z.num_active_samples > 0
    assert z.mae_all > 0.0
    assert z.active_mae > z.mae_all
    assert z.active_sign_acc == 0.0


def test_train_config_validation() -> None:
    with pytest.raises(ValueError, match="epochs"):
        TrainConfig(epochs=0).validate()
    with pytest.raises(ValueError, match="loss_type"):
        TrainConfig(loss_type="l1").validate()  # type: ignore[arg-type]


@pytest.mark.parametrize("use_diff", [True, False])
def test_raw_uint8_batch_preprocessing_matches_cpu_path(tmp_path: Path, use_diff: bool) -> None:
    proc_dir = _create_tiny_processed_dataset(tmp_path / "processed")
    cpu_ds = TactileGraspDataset(
        proc_dir, split="val", history_len=4, horizon=4, use_diff=use_diff, return_raw_uint8=False
    )
    raw_ds = TactileGraspDataset(
        proc_dir, split="val", history_len=4, horizon=4, use_diff=use_diff, return_raw_uint8=True
    )

    cpu_batch = next(iter(DataLoader(cpu_ds, batch_size=6, shuffle=False)))
    raw_batch = next(iter(DataLoader(raw_ds, batch_size=6, shuffle=False)))

    assert raw_batch["tactile_left"].dtype == torch.uint8
    prepared = prepare_tactile_batch(raw_batch, device=torch.device("cpu"), use_diff=use_diff)
    assert prepared.shape == cpu_batch["tactile"].shape
    assert prepared.dtype == torch.float32
    assert torch.allclose(prepared, cpu_batch["tactile"], atol=1e-6)


def test_load_tactile_false_and_raw_uint8_training(tmp_path: Path) -> None:
    proc_dir = _create_tiny_processed_dataset(tmp_path / "processed")

    # 1) no_tactile with load_tactile=False skips all image keys
    tr_no_tac = TactileGraspDataset(proc_dir, split="train", load_tactile=False, cache_in_memory=True)
    va_no_tac = TactileGraspDataset(proc_dir, split="val", load_tactile=False, cache_in_memory=True)
    assert "tactile" not in tr_no_tac[0]
    assert "tactile_left" not in tr_no_tac[0]

    res1 = train_policy(
        tr_no_tac,
        va_no_tac,
        PolicyConfig(arch="no_tactile", history_len=4, horizon=4, hidden_dim=16),
        TrainConfig(epochs=2, batch_size=8, device="cpu", seed=3),
        tmp_path / "run_no_tac_fast",
        verbose=False,
    )
    assert res1.best_checkpoint.exists()

    # 1b) force_gru also trains cleanly with load_tactile=False (zero image I/O) and current_state_only=True
    res_force = train_policy(
        tr_no_tac,
        va_no_tac,
        PolicyConfig(
            arch="res_force_gru",
            history_len=4,
            horizon=4,
            hidden_dim=16,
            force_embed_dim=16,
            gru_hidden_dim=16,
            current_state_only=True,
        ),
        TrainConfig(epochs=2, batch_size=8, device="cpu", seed=3),
        tmp_path / "run_force_fast",
        verbose=False,
    )
    assert res_force.best_checkpoint.exists()
    reloaded_force, payload_force = load_checkpoint(res_force.best_checkpoint, device="cpu")
    assert payload_force["policy_config"]["current_state_only"] is True
    assert reloaded_force.config.current_state_only is True

    # 2) cnn_gru with return_raw_uint8=True trains cleanly end to end
    tr_raw = TactileGraspDataset(proc_dir, split="train", return_raw_uint8=True, cache_in_memory=True)
    va_raw = TactileGraspDataset(proc_dir, split="val", return_raw_uint8=True, cache_in_memory=True)
    res2 = train_policy(
        tr_raw,
        va_raw,
        PolicyConfig(arch="cnn_gru", history_len=4, horizon=4, hidden_dim=16, tactile_embed_dim=16, gru_hidden_dim=16),
        TrainConfig(epochs=2, batch_size=8, device="cpu", seed=3, use_tactile_aug=True),
        tmp_path / "run_gru_fast",
        verbose=False,
    )
    assert res2.best_checkpoint.exists()


def test_augment_tactile_batch_preserves_shape_and_bounds() -> None:
    torch.manual_seed(0)
    x_diff = torch.zeros(4, 4, 6, 32, 56, dtype=torch.float32)
    aug_diff = augment_tactile_batch(x_diff, use_diff=True)
    assert aug_diff.shape == x_diff.shape
    assert float(aug_diff.min()) >= -1.0 and float(aug_diff.max()) <= 1.0
    assert not torch.allclose(aug_diff, x_diff)

    x_raw = torch.full((4, 4, 6, 32, 56), 0.5, dtype=torch.float32)
    aug_raw = augment_tactile_batch(x_raw, use_diff=False)
    assert float(aug_raw.min()) >= 0.0 and float(aug_raw.max()) <= 1.0
