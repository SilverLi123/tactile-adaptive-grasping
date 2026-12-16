"""Offline unit tests for multi-model and cross-object evaluation utilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tactile_grasping.data import TactileGraspDataset
from tactile_grasping.models import PolicyConfig
from tactile_grasping.train import (
    TrainConfig,
    compare_checkpoints,
    format_markdown_table,
    report_to_json_dict,
    train_policy,
)


def _create_multi_task_processed_dataset(root: Path, image_size: tuple[int, int] = (16, 28)) -> Path:
    """Create a synthetic processed dataset containing two distinct tasks (task_soft, task_rigid)."""
    h, w = image_size
    seg_dir = root / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        (0, "task_soft", 0, "train", 0.35),
        (1, "task_soft", 1, "val", 0.35),
        (2, "task_rigid", 0, "train", 0.15),
        (3, "task_rigid", 1, "val", 0.15),
    ]
    segments_meta = []
    for seg_id, task_name, ep_idx, split, hold_pos in specs:
        n = 28
        pos = np.concatenate(
            [
                np.linspace(0.55, hold_pos, 10, dtype=np.float32),
                np.full(18, hold_pos, dtype=np.float32),
            ]
        )
        ref = np.full((h, w, 3), 25, dtype=np.uint8)
        tac_l = np.full((n, h, w, 3), 25, dtype=np.uint8)
        tac_r = np.full((n, h, w, 3), 25, dtype=np.uint8)
        tac_l[10:] = 190 if task_name == "task_soft" else 230
        tac_r[10:] = 190 if task_name == "task_soft" else 230

        force_l = np.zeros((n, 6), dtype=np.float32)
        force_r = np.zeros((n, 6), dtype=np.float32)
        force_l[10:, 2] = 2.5
        force_r[10:, 2] = 2.5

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
                "task_name": task_name,
                "episode_index": ep_idx,
                "side": "right",
                "split": split,
                "start_frame": 0,
                "contact_start": 10,
                "contact_end": 28,
                "end_frame": 28,
                "num_frames": n,
                "peak_force": 2.5,
                "peak_left_force": 2.5,
                "peak_right_force": 2.5,
                "max_bilateral_run": 18,
                "min_gripper_pos": hold_pos,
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
        "val_ratio": 0.5,
        "sides": ["right"],
        "segments": segments_meta,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_compare_checkpoints_overall_and_by_task(tmp_path: Path) -> None:
    proc_dir = _create_multi_task_processed_dataset(tmp_path / "processed")
    train_ds = TactileGraspDataset(proc_dir, split="train", history_len=4, horizon=4, cache_in_memory=True)
    val_ds = TactileGraspDataset(proc_dir, split="val", history_len=4, horizon=4, cache_in_memory=True)

    train_cfg = TrainConfig(epochs=2, batch_size=8, lr=3e-3, device="cpu", seed=11)
    res_no_tac = train_policy(
        train_ds,
        val_ds,
        PolicyConfig(arch="no_tactile", history_len=4, horizon=4, hidden_dim=32),
        train_cfg,
        tmp_path / "run_no_tactile",
        verbose=False,
    )
    res_force = train_policy(
        train_ds,
        val_ds,
        PolicyConfig(arch="force_gru", history_len=4, horizon=4, hidden_dim=32, force_embed_dim=16, gru_hidden_dim=32),
        train_cfg,
        tmp_path / "run_force_gru",
        verbose=False,
    )
    res_gru = train_policy(
        train_ds,
        val_ds,
        PolicyConfig(arch="cnn_gru", history_len=4, horizon=4, hidden_dim=32, tactile_embed_dim=32, gru_hidden_dim=32),
        train_cfg,
        tmp_path / "run_cnn_gru",
        verbose=False,
    )

    report = compare_checkpoints(
        checkpoints={
            "no_tactile": res_no_tac.best_checkpoint,
            "force_gru": res_force.best_checkpoint,
            "cnn_gru": res_gru.best_checkpoint,
        },
        processed_dir=proc_dir,
        split="val",
        device="cpu",
    )

    assert report.tasks == ["task_rigid", "task_soft"]
    assert [m.name for m in report.models] == ["zero_baseline", "no_tactile", "force_gru", "cnn_gru"]
    assert len(report.segment_traces) == 2

    for m in report.models:
        assert m.overall.num_samples == len(val_ds)
        assert set(m.by_task.keys()) == {"task_rigid", "task_soft"}
        assert sum(tm.num_samples for tm in m.by_task.values()) == m.overall.num_samples
        assert m.contact_onset.num_contact_samples > 0
        assert m.contact_onset.num_post_contact_samples > 0
        assert m.contact_onset.post_contact_overclose >= 0.0
        assert set(m.contact_onset_by_task.keys()) == {"task_rigid", "task_soft"}

    # Zero baseline never squeezes harder than steady-hold post-contact targets (target=0, pred=0 -> overclose=0)
    assert report.models[0].contact_onset.post_contact_overclose == 0.0

    md = format_markdown_table(report)
    assert "## Overall Metrics" in md
    assert "## Contact-Onset Braking Window" in md
    assert "## Per-Task Breakdown" in md
    assert "### `task_soft`" in md
    assert "### `task_rigid`" in md
    assert "cnn_gru" in md

    json_dict = report_to_json_dict(report)
    # Zero baseline NaN loss is serialized cleanly as None (valid strict JSON)
    assert json_dict["models"][0]["overall"]["loss"] is None
    assert "contact_onset" in json_dict["models"][0]
    json.dumps(json_dict, allow_nan=False)

    # Evaluating split="all" simulates an unseen-object test set where all segments are evaluated
    unseen_report = compare_checkpoints(
        checkpoints={"cnn_gru": res_gru.best_checkpoint},
        processed_dir=proc_dir,
        split="all",
        device="cpu",
    )
    assert unseen_report.models[1].overall.num_samples == len(train_ds) + len(val_ds)


def test_compare_checkpoints_rejects_mismatched_horizon(tmp_path: Path) -> None:
    proc_dir = _create_multi_task_processed_dataset(tmp_path / "processed")
    train_h2 = TactileGraspDataset(proc_dir, split="train", history_len=4, horizon=2, cache_in_memory=True)
    val_h2 = TactileGraspDataset(proc_dir, split="val", history_len=4, horizon=2, cache_in_memory=True)
    train_h4 = TactileGraspDataset(proc_dir, split="train", history_len=4, horizon=4, cache_in_memory=True)
    val_h4 = TactileGraspDataset(proc_dir, split="val", history_len=4, horizon=4, cache_in_memory=True)

    cfg = TrainConfig(epochs=1, batch_size=8, device="cpu", seed=1)
    r2 = train_policy(
        train_h2, val_h2, PolicyConfig(arch="no_tactile", history_len=4, horizon=2, hidden_dim=16), cfg, tmp_path / "r2", verbose=False
    )
    r4 = train_policy(
        train_h4, val_h4, PolicyConfig(arch="no_tactile", history_len=4, horizon=4, hidden_dim=16), cfg, tmp_path / "r4", verbose=False
    )

    with pytest.raises(ValueError, match="horizon"):
        compare_checkpoints({"h2": r2.best_checkpoint, "h4": r4.best_checkpoint}, proc_dir, split="val", device="cpu")
