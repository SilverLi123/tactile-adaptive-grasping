"""Unit tests for the TacVerse LeRobot dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tactile_grasping.data import (
    find_video_files,
    is_tactile_key,
    load_dataset_summary,
    load_episode_records,
    read_video_frames,
    select_sample_files,
)


def _write_synthetic_mp4(path: Path, num_frames: int = 8, width: int = 32, height: int = 24) -> None:
    """Create a small valid H.264 MP4 file for deterministic video decoding tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.cctx.width = width
        stream.cctx.height = height
        stream.cctx.pix_fmt = "yuv420p"
        for i in range(num_frames):
            img = np.full((height, width, 3), fill_value=min(255, i * 30), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_is_tactile_key() -> None:
    assert is_tactile_key("observation.images.left_tactile_0")
    assert is_tactile_key("observation.images.xense_right_1")
    assert not is_tactile_key("observation.images.left_wrist_rgb")
    assert not is_tactile_key("observation.images.head_rgb")


def test_select_sample_files_v2_layout() -> None:
    repo_files = [
        "README.md",
        "meta/info.json",
        "meta/episodes.jsonl",
        "data/chunk-000/episode_000000.parquet",
        "data/chunk-000/episode_000001.parquet",
        "data/chunk-000/episode_000002.parquet",
        "videos/chunk-000/observation.images.left_tactile_0/episode_000000.mp4",
        "videos/chunk-000/observation.images.left_tactile_0/episode_000001.mp4",
        "videos/chunk-000/observation.images.left_tactile_0/episode_000002.mp4",
        "videos/chunk-000/observation.images.left_wrist_rgb/episode_000000.mp4",
        "videos/chunk-000/observation.images.left_wrist_rgb/episode_000001.mp4",
    ]

    tactile_only = select_sample_files(repo_files, num_episodes=2, include_rgb=False)
    assert "meta/info.json" in tactile_only
    assert "meta/episodes.jsonl" in tactile_only
    assert "data/chunk-000/episode_000000.parquet" in tactile_only
    assert "data/chunk-000/episode_000001.parquet" in tactile_only
    assert "data/chunk-000/episode_000002.parquet" not in tactile_only
    assert "videos/chunk-000/observation.images.left_tactile_0/episode_000000.mp4" in tactile_only
    assert "videos/chunk-000/observation.images.left_tactile_0/episode_000001.mp4" in tactile_only
    assert "videos/chunk-000/observation.images.left_tactile_0/episode_000002.mp4" not in tactile_only
    assert "videos/chunk-000/observation.images.left_wrist_rgb/episode_000000.mp4" not in tactile_only

    with_rgb = select_sample_files(repo_files, num_episodes=1, include_rgb=True)
    assert "videos/chunk-000/observation.images.left_wrist_rgb/episode_000000.mp4" in with_rgb
    assert "videos/chunk-000/observation.images.left_wrist_rgb/episode_000001.mp4" not in with_rgb


def test_select_sample_files_v3_layout() -> None:
    repo_files = [
        "meta/info.json",
        "meta/episodes/chunk-000/file-000.parquet",
        "data/chunk-000/file-000.parquet",
        "data/chunk-000/file-001.parquet",
        "videos/observation.images.left_tactile_0/chunk-000/file-000.mp4",
        "videos/observation.images.left_tactile_0/chunk-000/file-001.mp4",
        "videos/observation.images.right_wrist_rgb/chunk-000/file-000.mp4",
    ]

    selected = select_sample_files(repo_files, num_episodes=2, include_rgb=False)
    assert selected == [
        "meta/episodes/chunk-000/file-000.parquet",
        "meta/info.json",
        "data/chunk-000/file-000.parquet",
        "videos/observation.images.left_tactile_0/chunk-000/file-000.mp4",
    ]


def test_select_sample_files_invalid_num_episodes() -> None:
    with pytest.raises(ValueError, match="num_episodes"):
        select_sample_files(["meta/info.json"], num_episodes=0)


def test_load_dataset_summary_and_records(tmp_path: Path) -> None:
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_episodes": 2,
        "total_frames": 5,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [2], "names": ["left_width", "right_width"]},
            "action": {"dtype": "float32", "shape": [2], "names": ["left_width", "right_width"]},
            "observation.images.left_tactile_0": {"dtype": "video", "shape": [24, 32, 3]},
            "observation.images.left_wrist": {"dtype": "video", "shape": [24, 32, 3]},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    data_dir = tmp_path / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    table = pa.table(
        {
            "episode_index": [0, 0, 0, 1, 1],
            "frame_index": [0, 1, 2, 0, 1],
            "timestamp": [0.0, 0.033, 0.066, 0.0, 0.033],
            "observation.state": [
                [0.8, 0.9],
                [0.6, 0.9],
                [0.4, 0.9],
                [0.7, 0.5],
                [0.5, 0.5],
            ],
            "action": [
                [0.7, 0.9],
                [0.5, 0.9],
                [0.4, 0.9],
                [0.6, 0.5],
                [0.4, 0.5],
            ],
        }
    )
    pq.write_table(table, data_dir / "file-000.parquet")

    summary = load_dataset_summary(tmp_path)
    assert summary.codebase_version == "v3.0"
    assert summary.fps == 30.0
    assert summary.total_episodes == 2
    assert summary.tactile_video_keys == ["observation.images.left_tactile_0"]
    assert summary.rgb_video_keys == ["observation.images.left_wrist"]
    assert summary.state_keys == ["observation.state"]
    assert summary.action_keys == ["action"]

    ep0 = load_episode_records(tmp_path, episode_index=0)
    assert ep0["observation.state"].shape == (3, 2)
    assert np.allclose(ep0["observation.state"][0], [0.8, 0.9])

    ep1 = load_episode_records(tmp_path, episode_index=1)
    assert ep1["observation.state"].shape == (2, 2)

    with pytest.raises(ValueError, match="Episode 99"):
        load_episode_records(tmp_path, episode_index=99)


def test_load_dataset_summary_missing_meta(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset_summary(tmp_path)


def test_find_and_read_video_frames(tmp_path: Path) -> None:
    video_key = "observation.images.left_tactile_0"
    video_path = tmp_path / "videos" / video_key / "chunk-000" / "file-000.mp4"
    _write_synthetic_mp4(video_path, num_frames=6, width=32, height=24)

    found = find_video_files(tmp_path, video_key)
    assert found == [video_path]

    frames = read_video_frames(video_path, start_frame=1, max_frames=3)
    assert frames.shape == (3, 24, 32, 3)
    assert frames.dtype == np.uint8

    with pytest.raises(FileNotFoundError):
        read_video_frames(tmp_path / "does_not_exist.mp4")

    with pytest.raises(ValueError, match="start_frame"):
        read_video_frames(video_path, start_frame=-1)
