"""Unit tests for offline tactile preprocessing and TactileGraspDataset."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader

from tactile_grasping.data import (
    DatasetBuildConfig,
    SegmentationConfig,
    TactileGraspDataset,
    assign_episode_splits,
    build_processed_dataset,
    compute_action_stats,
    compute_sample_weights,
)


def _write_mp4(path: Path, frames: np.ndarray, fps: int = 30) -> None:
    """Encode an RGB uint8 array (T, H, W, 3) into an MP4 file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames.shape
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.cctx.width = w
        stream.cctx.height = h
        stream.cctx.pix_fmt = "yuv420p"
        for img in frames:
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _create_synthetic_lerobot_v3_dataset(root: Path, fps: int = 10) -> Path:
    """Create a minimal 2-episode LeRobot v3 TacVerse-like dataset with videos and metadata."""
    meta_dir = root / "meta"
    ep_meta_dir = meta_dir / "episodes" / "chunk-000"
    data_dir = root / "data" / "chunk-000"
    ep_meta_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    video_keys = [
        "observation.images.left_tactile_left",
        "observation.images.left_tactile_right",
        "observation.images.right_tactile_left",
        "observation.images.right_tactile_right",
    ]

    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "total_episodes": 2,
        "total_frames": 120,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [29]},
            "action": {"dtype": "float32", "shape": [29]},
            **{k: {"dtype": "video", "shape": [24, 42, 3]} for k in video_keys},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    # Episode 0 (60 frames): right hand object_grasp [20, 45) with bilateral contact,
    # plus right hand lid_pinch? No, put lid_pinch in left hand [20, 40) with single-finger poke.
    # Episode 1 (60 frames): right hand object_grasp [20, 45) whose seg_start (frame 15) has
    # residual force 0.10 (> max_reference_force=0.05) to trigger metadata fallback to frame 0!
    ep_len = 60
    all_rows: dict[str, list] = {
        "episode_index": [],
        "frame_index": [],
        "timestamp": [],
        "observation.state": [],
        "action": [],
        "observation.tactile.left_tactile_left.force_resultant": [],
        "observation.tactile.left_tactile_right.force_resultant": [],
        "observation.tactile.right_tactile_left.force_resultant": [],
        "observation.tactile.right_tactile_right.force_resultant": [],
    }

    video_buffers: dict[str, list[np.ndarray]] = {k: [] for k in video_keys}

    for ep_idx in (0, 1):
        state = np.zeros((ep_len, 29), dtype=np.float32)
        state[:, 9] = 0.95
        state[:, 19] = 0.95

        f_ll = np.zeros((ep_len, 6), dtype=np.float32)
        f_lr = np.zeros((ep_len, 6), dtype=np.float32)
        f_rl = np.zeros((ep_len, 6), dtype=np.float32)
        f_rr = np.zeros((ep_len, 6), dtype=np.float32)

        # Smooth closing ramp frames 15..25 then steady hold 25..45 on right hand
        ramp = np.linspace(0.50, 0.28, 10, dtype=np.float32)
        state[15:25, 19] = ramp
        state[25:45, 19] = 0.28
        f_rl[20:45, 2] = 2.0
        f_rr[20:45, 2] = 1.8

        if ep_idx == 0:
            # Left hand thin lid pinch (single-finger only, min_pos=0.03)
            state[20:40, 9] = 0.03
            f_ll[20:40, 2] = 1.2
        else:
            # Episode 1: contaminate frame 15 on right_tactile_left with residual force 0.10
            # so reference frame validation must fall back to official metadata frame 0!
            f_rl[15, 2] = 0.10

        action = state.copy()
        action[:-1] = state[1:]

        for t in range(ep_len):
            all_rows["episode_index"].append(ep_idx)
            all_rows["frame_index"].append(t)
            all_rows["timestamp"].append(float(t) / float(fps))
            all_rows["observation.state"].append(state[t].tolist())
            all_rows["action"].append(action[t].tolist())
            all_rows["observation.tactile.left_tactile_left.force_resultant"].append(f_ll[t].tolist())
            all_rows["observation.tactile.left_tactile_right.force_resultant"].append(f_lr[t].tolist())
            all_rows["observation.tactile.right_tactile_left.force_resultant"].append(f_rl[t].tolist())
            all_rows["observation.tactile.right_tactile_right.force_resultant"].append(f_rr[t].tolist())

        # Create distinguishable synthetic videos:
        # frame 0 (meta_ref) = dark (~20), frame 15 (contaminated in ep1) = mid (~120),
        # contact frames 20..44 = bright (~210)
        for vk in video_keys:
            imgs = np.full((ep_len, 24, 42, 3), 20, dtype=np.uint8)
            if ep_idx == 1 and vk == "observation.images.right_tactile_left":
                imgs[15] = 120
            imgs[20:45] = 210
            video_buffers[vk].append(imgs)

    pq.write_table(pa.table(all_rows), data_dir / "file-000.parquet")

    for vk in video_keys:
        full_video = np.concatenate(video_buffers[vk], axis=0)
        _write_mp4(root / "videos" / vk / "chunk-000" / "file-000.mp4", full_video, fps=fps)

    # LeRobot v3 episode metadata with video timestamps and official reference_frame_index=0
    ep_meta_cols: dict[str, list] = {
        "episode_index": [0, 1],
        "length": [ep_len, ep_len],
        "tactile/left_tactile_left/reference_frame_index": [0, 0],
        "tactile/left_tactile_right/reference_frame_index": [0, 0],
        "tactile/right_tactile_left/reference_frame_index": [0, 0],
        "tactile/right_tactile_right/reference_frame_index": [0, 0],
    }
    for vk in video_keys:
        ep_meta_cols[f"videos/{vk}/chunk_index"] = [0, 0]
        ep_meta_cols[f"videos/{vk}/file_index"] = [0, 0]
        ep_meta_cols[f"videos/{vk}/from_timestamp"] = [0.0, float(ep_len) / float(fps)]
        ep_meta_cols[f"videos/{vk}/to_timestamp"] = [float(ep_len) / float(fps), 2.0 * float(ep_len) / float(fps)]

    pq.write_table(pa.table(ep_meta_cols), ep_meta_dir / "file-000.parquet")
    return root


def test_assign_episode_splits_per_task_no_leakage() -> None:
    keys = [("egg", i) for i in range(10)] + [("bread", i) for i in range(5)]
    splits = assign_episode_splits(keys, val_ratio=0.2)

    egg_train = [i for i in range(10) if splits[("egg", i)] == "train"]
    egg_val = [i for i in range(10) if splits[("egg", i)] == "val"]
    bread_train = [i for i in range(5) if splits[("bread", i)] == "train"]
    bread_val = [i for i in range(5) if splits[("bread", i)] == "val"]

    assert egg_train == list(range(8))
    assert egg_val == [8, 9]
    assert bread_train == [0, 1, 2, 3]
    assert bread_val == [4]
    assert set(egg_train).isdisjoint(set(egg_val))

    # Single-episode task stays in train
    single = assign_episode_splits([("parts", 0)], val_ratio=0.2)
    assert single == {("parts", 0): "train"}


def test_build_and_load_tactile_grasp_dataset_end_to_end(tmp_path: Path) -> None:
    raw_dir = _create_synthetic_lerobot_v3_dataset(tmp_path / "raw_task")
    out_dir = tmp_path / "processed"

    cfg = DatasetBuildConfig(
        image_size=(16, 28),
        val_ratio=0.5,  # ep0 -> train, ep1 -> val
        segmentation=SegmentationConfig(
            smooth_window=1,
            pre_contact_frames=5,
            post_contact_frames=0,
            min_contact_frames=15,
            max_reference_force=0.05,
        ),
    )
    summary = build_processed_dataset(raw_dir, out_dir, config=cfg)

    assert summary.num_episodes_processed == 2
    assert summary.num_segments == 3  # ep0: left lid_pinch + right object_grasp; ep1: right object_grasp
    assert summary.num_train_segments == 2
    assert summary.num_val_segments == 1
    assert summary.segment_type_counts == {"lid_pinch": 1, "object_grasp": 2}
    assert summary.reference_source_counts["metadata"] == 1  # ep1 right_tactile_left fell back to frame 0

    # Verify ep1 contaminated start_frame used dark metadata reference frame (~20), NOT mid frame (~120)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    val_meta = [m for m in manifest["segments"] if m["split"] == "val"][0]
    assert val_meta["reference_frame_left"] == 0
    assert val_meta["reference_source_left"] == "metadata"
    assert val_meta["reference_source_right"] == "segment_start"
    with np.load(out_dir / val_meta["file"]) as npz:
        assert npz["ref_left"].shape == (16, 28, 3)
        assert float(npz["ref_left"].mean()) < 40.0

    # Test PyTorch Dataset on train split (diff mode, in-memory cache)
    train_ds = TactileGraspDataset(
        out_dir,
        split="train",
        history_len=4,
        horizon=3,
        use_diff=True,
        cache_in_memory=True,
    )
    val_ds = TactileGraspDataset(
        out_dir,
        split="val",
        history_len=4,
        horizon=3,
        use_diff=True,
        cache_in_memory=False,
    )
    assert len(train_ds) > 0
    assert len(val_ds) > 0

    # Verify no episode leakage between train and val splits
    train_eps = {m["episode_index"] for m in train_ds.segments}
    val_eps = {m["episode_index"] for m in val_ds.segments}
    assert train_eps == {0}
    assert val_eps == {1}

    sample = train_ds[0]
    assert sample["tactile"].shape == (4, 6, 16, 28)
    assert sample["gripper_pos"].shape == (4, 1)
    assert sample["force"].shape == (4, 12)
    assert sample["target_delta"].shape == (3,)
    assert float(sample["tactile"].min()) >= -1.0
    assert float(sample["tactile"].max()) <= 1.0

    # Raw image mode (use_diff=False) lies in [0, 1]
    raw_ds = TactileGraspDataset(out_dir, split="val", history_len=2, horizon=2, use_diff=False)
    raw_sample = raw_ds[0]
    assert float(raw_sample["tactile"].min()) >= 0.0
    assert float(raw_sample["tactile"].max()) <= 1.0

    # Online filtering by segment_type and min_bilateral_run without rebuilding
    obj_only = TactileGraspDataset(
        out_dir, split="train", history_len=4, horizon=3, allowed_segment_types=("object_grasp",)
    )
    assert len(obj_only.segments) == 1
    assert obj_only.segments[0]["segment_type"] == "object_grasp"

    bilat_only = TactileGraspDataset(
        out_dir, split="train", history_len=4, horizon=3, min_bilateral_run=10
    )
    assert len(bilat_only.segments) == 1
    assert bilat_only.segments[0]["side"] == "right"

    # Trim end frames reduces sample count cleanly
    trimmed = TactileGraspDataset(
        out_dir, split="val", history_len=4, horizon=3, trim_end_frames=4
    )
    assert len(trimmed) == len(val_ds) - 4

    # Action stats and active sample weights match actual delta_w values
    stats = compute_action_stats(obj_only)
    assert stats.num_samples == len(obj_only)
    assert stats.mean.shape == (3,)
    assert stats.std.shape == (3,)
    assert 0.0 <= stats.stationary_fraction <= 1.0

    weights = compute_sample_weights(obj_only, active_threshold=0.001, active_weight=5.0)
    assert weights.shape == (len(obj_only),)
    assert weights.dtype == torch.float64
    assert float(weights.max()) == 5.0
    assert float(weights.min()) == 1.0

    # Verify DataLoader batching works smoothly
    loader = DataLoader(train_ds, batch_size=8, shuffle=False)
    batch = next(iter(loader))
    assert batch["tactile"].shape == (8, 4, 6, 16, 28)
    assert batch["target_delta"].shape == (8, 3)


def test_dataset_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        TactileGraspDataset(tmp_path / "missing")
    with pytest.raises(ValueError, match="val_ratio"):
        DatasetBuildConfig(val_ratio=1.0).validate()
