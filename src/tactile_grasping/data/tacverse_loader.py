"""Selective downloader, metadata inspector, and loader for TacVerse (LeRobot format)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

TACTILE_KEYWORDS = ("tactile", "tac", "xense", "gelsight")
_EPISODE_FILE_RE = re.compile(r"episode_(\d+)\.(parquet|mp4)$")
_DEFAULT_V3_VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def get_data_root() -> Path:
    """Return the configurable base directory for local data and caches."""
    env_root = os.environ.get("TACTILE_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser()
    return Path("data")


def get_datasets_dir() -> Path:
    """Return the configurable directory where datasets are stored."""
    env_datasets = os.environ.get("TACTILE_DATASETS_DIR", "").strip()
    if env_datasets:
        return Path(env_datasets).expanduser()
    return get_data_root() / "datasets"


def get_hf_cache_dir() -> Path:
    """Return the configurable Hugging Face cache directory."""
    env_cache = os.environ.get("TACTILE_HF_CACHE_DIR", "").strip()
    if env_cache:
        return Path(env_cache).expanduser()
    env_hf_home = os.environ.get("HF_HOME", "").strip()
    if env_hf_home:
        return Path(env_hf_home).expanduser()
    return get_data_root() / "hf_cache"


@dataclass(frozen=True)
class DatasetSummary:
    """Structured summary parsed from a LeRobot dataset's meta/info.json."""

    dataset_dir: Path
    codebase_version: str
    fps: float
    total_episodes: int
    total_frames: int
    features: dict[str, dict[str, Any]]
    tactile_video_keys: list[str]
    rgb_video_keys: list[str]
    state_keys: list[str]
    action_keys: list[str]


@dataclass(frozen=True)
class EpisodeVideoSlice:
    """Location and timestamp/frame span of one episode inside a video stream."""

    video_path: Path
    episode_index: int
    video_key: str
    fps: float
    from_timestamp: float
    to_timestamp: float | None
    start_frame: int
    num_frames: int | None


def is_tactile_key(name: str) -> bool:
    """Return True if a feature key or video path refers to a tactile stream."""
    lower = name.lower()
    return any(keyword in lower for keyword in TACTILE_KEYWORDS)


def _extract_video_key_from_path(rel_path: str) -> str:
    """Extract the video feature key from either LeRobot v2 or v3 video paths."""
    parts = Path(rel_path).parts
    if len(parts) < 3 or parts[0] != "videos":
        return rel_path
    # v2 layout: videos/chunk-000/<video_key>/episode_000000.mp4
    if parts[1].startswith("chunk-"):
        return parts[2]
    # v3 layout: videos/<video_key>/chunk-000/file-000.mp4
    return parts[1]


def select_sample_files(
    repo_files: list[str],
    num_episodes: int = 2,
    include_rgb: bool = False,
) -> list[str]:
    """Select minimal metadata, parquet, and video files for a sample download.

    Supports both LeRobot v2 (one file per episode: ``episode_000000.*``) and
    LeRobot v3 (sharded files: ``file-000.*`` containing multiple episodes).
    """
    if num_episodes < 1:
        raise ValueError("num_episodes must be >= 1")

    selected: list[str] = []

    # 1. Always include metadata files (info.json, episodes, tasks, stats)
    meta_files = sorted(f for f in repo_files if f.startswith("meta/"))
    selected.extend(meta_files)

    # 2. Select data parquet files
    parquet_files = sorted(
        f for f in repo_files if f.startswith("data/") and f.endswith(".parquet")
    )
    is_v2_layout = any(_EPISODE_FILE_RE.search(f) for f in parquet_files)
    max_files = num_episodes if is_v2_layout else 1
    selected.extend(parquet_files[:max_files])

    # 3. Group video files by feature key and select matching sample files
    video_files = sorted(
        f for f in repo_files if f.startswith("videos/") and f.endswith(".mp4")
    )
    videos_by_key: dict[str, list[str]] = {}
    for vf in video_files:
        key = _extract_video_key_from_path(vf)
        videos_by_key.setdefault(key, []).append(vf)

    tactile_keys = [k for k in videos_by_key if is_tactile_key(k)]
    if include_rgb or not tactile_keys:
        chosen_keys = sorted(videos_by_key.keys())
    else:
        chosen_keys = sorted(tactile_keys)

    for key in chosen_keys:
        key_files = sorted(videos_by_key[key])
        key_is_v2 = any(_EPISODE_FILE_RE.search(f) for f in key_files)
        limit = num_episodes if key_is_v2 else 1
        selected.extend(key_files[:limit])

    return selected


def download_tacverse_sample(
    repo_id: str,
    local_dir: str | Path,
    num_episodes: int = 2,
    include_rgb: bool = False,
    cache_dir: str | Path | None = None,
) -> Path:
    """Download a small sample of a TacVerse LeRobot dataset from Hugging Face."""
    local_path = Path(local_dir)
    local_path.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    allow_patterns = select_sample_files(
        repo_files=repo_files,
        num_episodes=num_episodes,
        include_rgb=include_rgb,
    )
    if not allow_patterns:
        raise RuntimeError(f"No matching LeRobot files found in {repo_id}")

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_path),
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        allow_patterns=allow_patterns,
    )
    return local_path


def _read_info_json(dataset_dir: str | Path) -> dict[str, Any]:
    root = Path(dataset_dir)
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing dataset metadata file: {info_path}")
    with info_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_dataset_summary(dataset_dir: str | Path) -> DatasetSummary:
    """Load and summarize a LeRobot dataset's meta/info.json."""
    root = Path(dataset_dir)
    info = _read_info_json(root)

    features: dict[str, dict[str, Any]] = info.get("features", {})
    video_keys = sorted(
        k for k, spec in features.items() if spec.get("dtype") in {"video", "image"}
    )
    tactile_video_keys = [k for k in video_keys if is_tactile_key(k)]
    rgb_video_keys = [k for k in video_keys if k not in tactile_video_keys]
    state_keys = sorted(
        k
        for k, spec in features.items()
        if k.startswith("observation.") and spec.get("dtype") not in {"video", "image"}
    )
    action_keys = sorted(k for k in features if k == "action" or k.startswith("action."))

    return DatasetSummary(
        dataset_dir=root,
        codebase_version=str(info.get("codebase_version", "unknown")),
        fps=float(info.get("fps", 0.0)),
        total_episodes=int(info.get("total_episodes", 0)),
        total_frames=int(info.get("total_frames", 0)),
        features=features,
        tactile_video_keys=tactile_video_keys,
        rgb_video_keys=rgb_video_keys,
        state_keys=state_keys,
        action_keys=action_keys,
    )


def find_parquet_files(dataset_dir: str | Path) -> list[Path]:
    """Return sorted data Parquet files present under dataset_dir/data."""
    data_dir = Path(dataset_dir) / "data"
    if not data_dir.exists():
        return []
    return sorted(data_dir.rglob("*.parquet"))


def load_episode_records(
    dataset_dir: str | Path,
    episode_index: int = 0,
) -> dict[str, np.ndarray]:
    """Load all columns for a single episode as NumPy arrays."""
    parquet_files = find_parquet_files(dataset_dir)
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {Path(dataset_dir) / 'data'}")

    for parquet_path in parquet_files:
        table = pq.read_table(parquet_path)
        if "episode_index" in table.column_names:
            mask = pc.equal(table["episode_index"], episode_index)
            filtered = table.filter(mask)
            if filtered.num_rows == 0:
                continue
        elif episode_index == 0:
            filtered = table
        else:
            continue

        result: dict[str, np.ndarray] = {}
        for col in filtered.column_names:
            values = filtered[col].to_pylist()
            result[col] = np.asarray(values)
        return result

    raise ValueError(f"Episode {episode_index} not found in local parquet files under {dataset_dir}")


def find_video_files(dataset_dir: str | Path, video_key: str) -> list[Path]:
    """Locate downloaded MP4 files belonging to a specific video feature key."""
    videos_dir = Path(dataset_dir) / "videos"
    if not videos_dir.exists():
        return []
    matches = [
        p
        for p in sorted(videos_dir.rglob("*.mp4"))
        if _extract_video_key_from_path(str(p.relative_to(dataset_dir))) == video_key
    ]
    return matches


def _load_v3_episode_meta_row(dataset_dir: Path, episode_index: int) -> dict[str, Any] | None:
    """Return the LeRobot v3 meta/episodes row for episode_index, or None if not v3."""
    episodes_meta_dir = dataset_dir / "meta" / "episodes"
    if not episodes_meta_dir.exists():
        return None
    meta_parquets = sorted(episodes_meta_dir.rglob("*.parquet"))
    if not meta_parquets:
        return None

    for meta_path in meta_parquets:
        table = pq.read_table(meta_path)
        if "episode_index" not in table.column_names:
            continue
        filtered = table.filter(pc.equal(table["episode_index"], episode_index))
        if filtered.num_rows == 0:
            continue
        return {col: filtered[col][0].as_py() for col in filtered.column_names}

    raise ValueError(
        f"Episode {episode_index} not found in LeRobot v3 metadata under {episodes_meta_dir}"
    )


def load_episode_reference_frames(
    dataset_dir: str | Path,
    episode_index: int = 0,
) -> dict[str, int]:
    """Load official per-sensor unloaded reference frame indices from LeRobot v3 metadata.

    Returns a mapping ``{sensor_name: reference_frame_index}`` (e.g.
    ``{"right_tactile_left": 0, ...}``), or an empty dict if unavailable.
    """
    if episode_index < 0:
        raise ValueError("episode_index must be >= 0")

    root = Path(dataset_dir)
    row = _load_v3_episode_meta_row(root, episode_index)
    if row is None:
        return {}

    refs: dict[str, int] = {}
    prefix = "tactile/"
    suffix = "/reference_frame_index"
    for col, val in row.items():
        if col.startswith(prefix) and col.endswith(suffix) and val is not None:
            sensor_name = col[len(prefix) : -len(suffix)]
            refs[sensor_name] = int(val)
    return refs


def resolve_episode_video_slice(
    dataset_dir: str | Path,
    video_key: str,
    episode_index: int = 0,
) -> EpisodeVideoSlice:
    """Resolve the video file and exact timestamp/frame bounds for a given episode.

    Uses LeRobot v3 ``meta/episodes/**/*.parquet`` video chunk/file indices and
    ``from_timestamp``/``to_timestamp`` when present, and falls back to LeRobot v2
    per-episode video files otherwise.
    """
    if episode_index < 0:
        raise ValueError("episode_index must be >= 0")

    root = Path(dataset_dir)
    info = _read_info_json(root)
    fps = float(info.get("fps", 30.0)) or 30.0
    video_template = str(info.get("video_path", _DEFAULT_V3_VIDEO_PATH))

    row = _load_v3_episode_meta_row(root, episode_index)
    if row is not None:
        prefix = f"videos/{video_key}"
        chunk_col = f"{prefix}/chunk_index"
        file_col = f"{prefix}/file_index"
        from_col = f"{prefix}/from_timestamp"
        to_col = f"{prefix}/to_timestamp"
        required_cols = (chunk_col, file_col, from_col, to_col)
        if all(col in row for col in required_cols):
            chunk_idx = int(row[chunk_col])
            file_idx = int(row[file_col])
            from_ts = float(row[from_col])
            to_ts = float(row[to_col])
            rel_video = video_template.format(
                video_key=video_key,
                chunk_index=chunk_idx,
                file_index=file_idx,
                episode_index=episode_index,
            )
            length_val = row.get("length")
            num_frames = (
                int(length_val)
                if length_val is not None
                else max(0, int(round((to_ts - from_ts) * fps)))
            )
            return EpisodeVideoSlice(
                video_path=root / rel_video,
                episode_index=episode_index,
                video_key=video_key,
                fps=fps,
                from_timestamp=from_ts,
                to_timestamp=to_ts,
                start_frame=int(round(from_ts * fps)),
                num_frames=num_frames,
            )

    # LeRobot v2 fallback: one video file per episode
    video_files = find_video_files(root, video_key)
    target_name = f"episode_{episode_index:06d}.mp4"
    for vf in video_files:
        if vf.name == target_name:
            return EpisodeVideoSlice(
                video_path=vf,
                episode_index=episode_index,
                video_key=video_key,
                fps=fps,
                from_timestamp=0.0,
                to_timestamp=None,
                start_frame=0,
                num_frames=None,
            )

    if episode_index == 0 and video_files:
        return EpisodeVideoSlice(
            video_path=video_files[0],
            episode_index=0,
            video_key=video_key,
            fps=fps,
            from_timestamp=0.0,
            to_timestamp=None,
            start_frame=0,
            num_frames=None,
        )

    raise FileNotFoundError(
        f"Could not locate video for key '{video_key}', episode {episode_index} under {root}"
    )


def read_video_frames(
    video_path: str | Path,
    start_frame: int = 0,
    max_frames: int | None = None,
    from_timestamp: float | None = None,
    to_timestamp: float | None = None,
    fps: float | None = None,
) -> np.ndarray:
    """Decode RGB frames from a video file into a uint8 array of shape (T, H, W, 3).

    When ``from_timestamp`` is provided, seeks directly near the target timestamp
    and aligns frames using stream presentation timestamps (used for sharded
    LeRobot v3 multi-episode videos).
    """
    if start_frame < 0:
        raise ValueError("start_frame must be >= 0")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be >= 1 when specified")

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    frames: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if from_timestamp is not None:
            effective_fps = (
                float(fps)
                if fps and fps > 0
                else (float(stream.average_rate) if stream.average_rate else 30.0)
            )
            target_start = float(from_timestamp) + (start_frame / effective_fps)
            tol = 0.5 / effective_fps

            if target_start > 0.0 and stream.time_base is not None:
                seek_sec = max(0.0, target_start - 0.1)
                seek_pts = int(seek_sec / float(stream.time_base))
                container.seek(seek_pts, stream=stream, backward=True)

            for frame in container.decode(stream):
                frame_time = frame.time
                if frame_time is None:
                    continue
                if frame_time < target_start - tol:
                    continue
                if to_timestamp is not None and frame_time >= float(to_timestamp) - tol:
                    break
                frames.append(frame.to_ndarray(format="rgb24"))
                if max_frames is not None and len(frames) >= max_frames:
                    break
        else:
            for idx, frame in enumerate(container.decode(stream)):
                if idx < start_frame:
                    continue
                frames.append(frame.to_ndarray(format="rgb24"))
                if max_frames is not None and len(frames) >= max_frames:
                    break

    if not frames:
        raise ValueError(
            f"No frames decoded from {path} (start_frame={start_frame}, from_timestamp={from_timestamp})"
        )
    return np.stack(frames, axis=0)


def read_episode_video_frames(
    dataset_dir: str | Path,
    video_key: str,
    episode_index: int = 0,
    start_frame: int = 0,
    max_frames: int | None = None,
) -> tuple[EpisodeVideoSlice, np.ndarray]:
    """Decode video frames aligned to a specific episode using dataset metadata."""
    video_slice = resolve_episode_video_slice(
        dataset_dir=dataset_dir,
        video_key=video_key,
        episode_index=episode_index,
    )
    effective_max = max_frames
    if video_slice.num_frames is not None:
        remaining = max(0, video_slice.num_frames - start_frame)
        if remaining == 0:
            raise ValueError(
                f"start_frame={start_frame} exceeds episode length {video_slice.num_frames}"
            )
        effective_max = remaining if effective_max is None else min(effective_max, remaining)

    frames = read_video_frames(
        video_path=video_slice.video_path,
        start_frame=start_frame,
        max_frames=effective_max,
        from_timestamp=video_slice.from_timestamp if video_slice.to_timestamp is not None else None,
        to_timestamp=video_slice.to_timestamp,
        fps=video_slice.fps,
    )
    return video_slice, frames
