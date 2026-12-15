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
    get_data_root,
    get_datasets_dir,
    get_hf_cache_dir,
    is_tactile_key,
    load_dataset_summary,
    load_episode_records,
    load_episode_reference_frames,
    read_episode_video_frames,
    read_video_frames,
    resolve_episode_video_slice,
    select_sample_files,
)


def _write_synthetic_mp4(
    path: Path,
    num_frames: int = 8,
    width: int = 32,
    height: int = 24,
    fps: int = 30,
    intensities: list[int] | None = None,
) -> None:
    """Create a small valid MP4 file for deterministic video decoding tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.cctx.width = width
        stream.cctx.height = height
        stream.cctx.pix_fmt = "yuv420p"
        for i in range(num_frames):
            val = intensities[i] if intensities is not None else min(255, i * 30)
            img = np.full((height, width, 3), fill_value=val, dtype=np.uint8)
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


def test_configurable_data_and_cache_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in ("TACTILE_DATA_ROOT", "TACTILE_DATASETS_DIR", "TACTILE_HF_CACHE_DIR", "HF_HOME"):
        monkeypatch.delenv(var, raising=False)

    assert get_data_root() == Path("data")
    assert get_datasets_dir() == Path("data") / "datasets"
    assert get_hf_cache_dir() == Path("data") / "hf_cache"

    custom_root = tmp_path / "custom_root"
    monkeypatch.setenv("TACTILE_DATA_ROOT", str(custom_root))
    assert get_data_root() == custom_root
    assert get_datasets_dir() == custom_root / "datasets"
    assert get_hf_cache_dir() == custom_root / "hf_cache"

    hf_home = tmp_path / "hf_home"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    assert get_hf_cache_dir() == hf_home

    override_ds = tmp_path / "ds_override"
    override_hf = tmp_path / "hf_override"
    monkeypatch.setenv("TACTILE_DATASETS_DIR", str(override_ds))
    monkeypatch.setenv("TACTILE_HF_CACHE_DIR", str(override_hf))
    assert get_datasets_dir() == override_ds
    assert get_hf_cache_dir() == override_hf


def test_v3_episode_video_alignment(tmp_path: Path) -> None:
    video_key = "observation.images.right_tactile_left"
    fps = 10
    meta_dir = tmp_path / "meta"
    ep_meta_dir = meta_dir / "episodes" / "chunk-000"
    ep_meta_dir.mkdir(parents=True)

    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "total_episodes": 2,
        "total_frames": 10,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            video_key: {"dtype": "video", "shape": [24, 32, 3]},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    # Episode 0: frames 0..4 (dark ~20); Episode 1: frames 5..9 (bright ~220)
    video_path = tmp_path / "videos" / video_key / "chunk-000" / "file-000.mp4"
    _write_synthetic_mp4(
        video_path,
        num_frames=10,
        width=32,
        height=24,
        fps=fps,
        intensities=[20, 20, 20, 20, 20, 220, 220, 220, 220, 220],
    )

    ep_meta = pa.table(
        {
            "episode_index": [0, 1],
            "length": [5, 5],
            f"videos/{video_key}/chunk_index": [0, 0],
            f"videos/{video_key}/file_index": [0, 0],
            f"videos/{video_key}/from_timestamp": [0.0, 0.5],
            f"videos/{video_key}/to_timestamp": [0.5, 1.0],
        }
    )
    pq.write_table(ep_meta, ep_meta_dir / "file-000.parquet")

    slice0, frames0 = read_episode_video_frames(tmp_path, video_key, episode_index=0)
    assert slice0.video_path == video_path
    assert slice0.start_frame == 0
    assert slice0.num_frames == 5
    assert frames0.shape == (5, 24, 32, 3)
    assert float(frames0.mean()) < 45.0

    slice1, frames1 = read_episode_video_frames(tmp_path, video_key, episode_index=1)
    assert slice1.video_path == video_path
    assert slice1.start_frame == 5
    assert slice1.num_frames == 5
    assert frames1.shape == (5, 24, 32, 3)
    assert float(frames1.mean()) > 195.0

    _, sub_frames1 = read_episode_video_frames(
        tmp_path, video_key, episode_index=1, start_frame=2, max_frames=2
    )
    assert sub_frames1.shape == (2, 24, 32, 3)
    assert float(sub_frames1.mean()) > 195.0

    with pytest.raises(ValueError, match="Episode 99"):
        resolve_episode_video_slice(tmp_path, video_key, episode_index=99)


def test_v2_episode_video_fallback(tmp_path: Path) -> None:
    video_key = "observation.images.left_tactile_0"
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "fps": 30,
        "total_episodes": 2,
        "total_frames": 8,
        "features": {video_key: {"dtype": "video", "shape": [24, 32, 3]}},
    }
    (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    ep0_path = tmp_path / "videos" / "chunk-000" / video_key / "episode_000000.mp4"
    ep1_path = tmp_path / "videos" / "chunk-000" / video_key / "episode_000001.mp4"
    _write_synthetic_mp4(ep0_path, num_frames=4, intensities=[15] * 4)
    _write_synthetic_mp4(ep1_path, num_frames=4, intensities=[230] * 4)

    slice1, frames1 = read_episode_video_frames(tmp_path, video_key, episode_index=1)
    assert slice1.video_path == ep1_path
    assert frames1.shape == (4, 24, 32, 3)
    assert float(frames1.mean()) > 200.0
    assert load_episode_reference_frames(tmp_path, episode_index=0) == {}


def test_load_episode_reference_frames_v3(tmp_path: Path) -> None:
    ep_meta_dir = tmp_path / "meta" / "episodes" / "chunk-000"
    ep_meta_dir.mkdir(parents=True)
    tbl = pa.table(
        {
            "episode_index": [0, 1],
            "tactile/left_tactile_left/reference_frame_index": [0, 2],
            "tactile/left_tactile_right/reference_frame_index": [0, 3],
            "tactile/right_tactile_left/reference_frame_index": [1, 0],
            "tactile/right_tactile_right/reference_frame_index": [1, 0],
        }
    )
    pq.write_table(tbl, ep_meta_dir / "file-000.parquet")

    assert load_episode_reference_frames(tmp_path, episode_index=0) == {
        "left_tactile_left": 0,
        "left_tactile_right": 0,
        "right_tactile_left": 1,
        "right_tactile_right": 1,
    }
    assert load_episode_reference_frames(tmp_path, episode_index=1)["left_tactile_right"] == 3
