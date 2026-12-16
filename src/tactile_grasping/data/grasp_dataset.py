"""Offline tactile preprocessing, dataset packing, and PyTorch Dataset for adaptive grasping."""

from __future__ import annotations

import json
from collections import Counter, OrderedDict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from tactile_grasping.data.grasp_segmentation import (
    HandSide,
    SegmentationConfig,
    compute_contact_force,
    extract_hand_trajectory,
    segment_grasp_episodes,
)
from tactile_grasping.data.tacverse_loader import (
    find_parquet_files,
    load_episode_records,
    load_episode_reference_frames,
    read_episode_video_frames,
    resolve_episode_video_slice,
)

SplitName = Literal["train", "val"]
DatasetSplit = Literal["train", "val", "all"]


@dataclass(frozen=True)
class DatasetBuildConfig:
    """Configuration for offline grasp segment extraction and tactile image packing."""

    image_size: tuple[int, int] = (128, 224)
    val_ratio: float = 0.2
    sides: tuple[HandSide, ...] = ("left", "right")
    max_episodes: int | None = None
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)

    def validate(self) -> None:
        h, w = self.image_size
        if h < 8 or w < 8:
            raise ValueError("image_size dimensions must be >= 8")
        if not (0.0 <= self.val_ratio < 1.0):
            raise ValueError("val_ratio must be in [0.0, 1.0)")
        if not self.sides:
            raise ValueError("sides must not be empty")
        if self.max_episodes is not None and self.max_episodes < 1:
            raise ValueError("max_episodes must be >= 1 when specified")
        self.segmentation.validate()


@dataclass(frozen=True)
class ProcessedDatasetSummary:
    """Summary returned after building a processed tactile grasp dataset."""

    output_dir: Path
    num_episodes_processed: int
    num_segments: int
    num_train_segments: int
    num_val_segments: int
    total_frames: int
    segment_type_counts: dict[str, int]
    reference_source_counts: dict[str, int]


@dataclass(frozen=True)
class ActionStats:
    """Summary statistics for action-delta targets on a dataset split."""

    mean: np.ndarray
    std: np.ndarray
    min: np.ndarray
    max: np.ndarray
    q01: np.ndarray
    q99: np.ndarray
    num_samples: int
    stationary_fraction: float


def list_local_episodes(dataset_dir: str | Path) -> list[int]:
    """Return sorted unique episode indices available in local Parquet shards."""
    ep_ids: set[int] = set()
    for parquet_path in find_parquet_files(dataset_dir):
        table = pq.read_table(parquet_path, columns=["episode_index"])
        ep_ids.update(int(x) for x in table["episode_index"].to_pylist())
    return sorted(ep_ids)


def assign_episode_splits(
    episode_keys: Sequence[tuple[str, int]],
    val_ratio: float = 0.2,
) -> dict[tuple[str, int], SplitName]:
    """Deterministically assign whole episodes to train/val per task to prevent leakage.

    Within each task (sorted by ``episode_index``), the trailing ``val_ratio`` fraction
    of episodes is assigned to ``"val"``, always keeping at least one episode in ``"train"``.
    """
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError("val_ratio must be in [0.0, 1.0)")

    by_task: dict[str, list[int]] = {}
    for task_name, ep_idx in episode_keys:
        by_task.setdefault(task_name, []).append(int(ep_idx))

    splits: dict[tuple[str, int], SplitName] = {}
    for task_name, ep_list in by_task.items():
        unique_eps = sorted(set(ep_list))
        n = len(unique_eps)
        if n <= 1 or val_ratio == 0.0:
            n_val = 0
        else:
            n_val = max(1, min(n - 1, int(round(n * val_ratio))))
        n_train = n - n_val
        for i, ep_idx in enumerate(unique_eps):
            splits[(task_name, ep_idx)] = "train" if i < n_train else "val"

    return splits


def _resize_frames(frames: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Resize RGB uint8 frames of shape (T, H, W, 3) to (T, target_h, target_w, 3)."""
    target_h, target_w = image_size
    if frames.shape[1] == target_h and frames.shape[2] == target_w:
        return np.ascontiguousarray(frames, dtype=np.uint8)

    resized = [
        np.asarray(
            Image.fromarray(frame).resize((target_w, target_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        for frame in frames
    ]
    return np.stack(resized, axis=0)


def _load_single_resized_reference(
    dataset_dir: Path,
    video_key: str,
    episode_index: int,
    seg_start: int,
    seg_frames_resized: np.ndarray,
    ref_frame_idx: int,
    image_size: tuple[int, int],
) -> np.ndarray:
    """Return a resized (H, W, 3) uint8 unloaded reference frame for one finger."""
    if ref_frame_idx == seg_start:
        return seg_frames_resized[0].copy()

    _, raw_ref = read_episode_video_frames(
        dataset_dir=dataset_dir,
        video_key=video_key,
        episode_index=episode_index,
        start_frame=ref_frame_idx,
        max_frames=1,
    )
    return _resize_frames(raw_ref, image_size)[0]


def build_processed_dataset(
    dataset_dirs: str | Path | Sequence[str | Path],
    output_dir: str | Path,
    config: DatasetBuildConfig | None = None,
    show_progress: bool = False,
) -> ProcessedDatasetSummary:
    """Extract, align, resize, and pack grasp segments from one or more TacVerse datasets."""
    cfg = config or DatasetBuildConfig()
    cfg.validate()

    if isinstance(dataset_dirs, (str, Path)):
        dir_list = [Path(dataset_dirs)]
    else:
        dir_list = [Path(d) for d in dataset_dirs]
    if not dir_list:
        raise ValueError("dataset_dirs must not be empty")

    for d in dir_list:
        if not d.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {d}")

    out_path = Path(output_dir)
    segments_dir = out_path / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover episodes across all tasks and assign deterministic episode-level splits
    episode_plan: list[tuple[Path, str, int]] = []
    for d in dir_list:
        ep_ids = list_local_episodes(d)
        if cfg.max_episodes is not None:
            ep_ids = ep_ids[: cfg.max_episodes]
        for ep_idx in ep_ids:
            episode_plan.append((d, d.name, ep_idx))

    splits = assign_episode_splits(
        [(task_name, ep_idx) for _, task_name, ep_idx in episode_plan],
        val_ratio=cfg.val_ratio,
    )

    manifest_segments: list[dict[str, Any]] = []
    type_counts: Counter[str] = Counter()
    ref_source_counts: Counter[str] = Counter()
    total_frames = 0
    seg_counter = 0

    # 2. Extract segments, decode aligned tactile videos, resize, and save .npz shards
    episode_iter = (
        tqdm(episode_plan, desc="Packing episodes", unit="ep", dynamic_ncols=True)
        if show_progress
        else episode_plan
    )
    for dataset_dir, task_name, ep_idx in episode_iter:
        split = splits[(task_name, ep_idx)]
        episode = load_episode_records(dataset_dir, episode_index=ep_idx)
        meta_refs = load_episode_reference_frames(dataset_dir, episode_index=ep_idx)

        for side in cfg.sides:
            traj = extract_hand_trajectory(episode, side=side, metadata_ref_frames=meta_refs)
            profile = compute_contact_force(traj, cfg.segmentation)
            segments = segment_grasp_episodes(traj, cfg.segmentation, force_profile=profile)
            if not segments:
                continue

            left_key, right_key = traj.tactile_video_keys
            try:
                left_slice = resolve_episode_video_slice(dataset_dir, left_key, episode_index=ep_idx)
                right_slice = resolve_episode_video_slice(dataset_dir, right_key, episode_index=ep_idx)
            except (FileNotFoundError, ValueError):
                continue
            if not (left_slice.video_path.exists() and right_slice.video_path.exists()):
                continue

            for seg in segments:
                _, left_raw = read_episode_video_frames(
                    dataset_dir=dataset_dir,
                    video_key=left_key,
                    episode_index=ep_idx,
                    start_frame=seg.start_frame,
                    max_frames=seg.num_frames,
                )
                _, right_raw = read_episode_video_frames(
                    dataset_dir=dataset_dir,
                    video_key=right_key,
                    episode_index=ep_idx,
                    start_frame=seg.start_frame,
                    max_frames=seg.num_frames,
                )

                n = min(seg.num_frames, len(left_raw), len(right_raw))
                if n < 2:
                    continue

                left_resized = _resize_frames(left_raw[:n], cfg.image_size)
                right_resized = _resize_frames(right_raw[:n], cfg.image_size)

                ref_left = _load_single_resized_reference(
                    dataset_dir=dataset_dir,
                    video_key=left_key,
                    episode_index=ep_idx,
                    seg_start=seg.start_frame,
                    seg_frames_resized=left_resized,
                    ref_frame_idx=seg.reference_frame_left,
                    image_size=cfg.image_size,
                )
                ref_right = _load_single_resized_reference(
                    dataset_dir=dataset_dir,
                    video_key=right_key,
                    episode_index=ep_idx,
                    seg_start=seg.start_frame,
                    seg_frames_resized=right_resized,
                    ref_frame_idx=seg.reference_frame_right,
                    image_size=cfg.image_size,
                )

                end_idx = seg.start_frame + n
                seg_filename = f"segments/seg_{seg_counter:05d}.npz"
                np.savez(
                    out_path / seg_filename,
                    tactile_left=left_resized,
                    tactile_right=right_resized,
                    ref_left=ref_left,
                    ref_right=ref_right,
                    gripper_pos=traj.gripper_pos[seg.start_frame : end_idx].astype(np.float32),
                    force_left=traj.force_left[seg.start_frame : end_idx].astype(np.float32),
                    force_right=traj.force_right[seg.start_frame : end_idx].astype(np.float32),
                    timestamps=traj.timestamps[seg.start_frame : end_idx].astype(np.float32),
                )

                manifest_segments.append(
                    {
                        "segment_id": seg_counter,
                        "file": seg_filename,
                        "task_name": task_name,
                        "episode_index": ep_idx,
                        "side": side,
                        "split": split,
                        "start_frame": seg.start_frame,
                        "contact_start": seg.contact_start,
                        "contact_end": seg.contact_end,
                        "end_frame": end_idx,
                        "num_frames": n,
                        "peak_force": seg.peak_force,
                        "peak_left_force": seg.peak_left_force,
                        "peak_right_force": seg.peak_right_force,
                        "max_bilateral_run": seg.max_bilateral_run,
                        "min_gripper_pos": seg.min_gripper_pos,
                        "segment_type": seg.segment_type,
                        "reference_frame_left": seg.reference_frame_left,
                        "reference_frame_right": seg.reference_frame_right,
                        "reference_source_left": seg.reference_source_left,
                        "reference_source_right": seg.reference_source_right,
                    }
                )

                type_counts[str(seg.segment_type)] += 1
                ref_source_counts[seg.reference_source_left] += 1
                ref_source_counts[seg.reference_source_right] += 1
                total_frames += n
                seg_counter += 1

    manifest = {
        "format_version": 1,
        "image_size": list(cfg.image_size),
        "val_ratio": cfg.val_ratio,
        "sides": list(cfg.sides),
        "segmentation_config": asdict(cfg.segmentation),
        "segments": manifest_segments,
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    num_train = sum(1 for s in manifest_segments if s["split"] == "train")
    num_val = sum(1 for s in manifest_segments if s["split"] == "val")

    return ProcessedDatasetSummary(
        output_dir=out_path,
        num_episodes_processed=len(episode_plan),
        num_segments=len(manifest_segments),
        num_train_segments=num_train,
        num_val_segments=num_val,
        total_frames=total_frames,
        segment_type_counts=dict(type_counts),
        reference_source_counts=dict(ref_source_counts),
    )


class TactileGraspDataset(Dataset[dict[str, torch.Tensor]]):
    """PyTorch Dataset yielding sliding-window bilateral tactile observations and delta_w labels."""

    def __init__(
        self,
        processed_dir: str | Path,
        split: DatasetSplit = "train",
        history_len: int = 4,
        horizon: int = 4,
        use_diff: bool = True,
        trim_end_frames: int = 0,
        allowed_segment_types: Sequence[str] | None = None,
        min_bilateral_run: int = 0,
        cache_in_memory: bool = False,
        lru_cache_size: int = 8,
        show_progress: bool = False,
        load_tactile: bool = True,
        return_raw_uint8: bool = False,
    ) -> None:
        if split not in ("train", "val", "all"):
            raise ValueError("split must be 'train', 'val', or 'all'")
        if history_len < 1:
            raise ValueError("history_len must be >= 1")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if trim_end_frames < 0:
            raise ValueError("trim_end_frames must be >= 0")
        if min_bilateral_run < 0:
            raise ValueError("min_bilateral_run must be >= 0")
        if lru_cache_size < 1:
            raise ValueError("lru_cache_size must be >= 1")

        self.processed_dir = Path(processed_dir)
        manifest_path = self.processed_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing processed dataset manifest: {manifest_path}")

        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.split = split
        self.history_len = history_len
        self.horizon = horizon
        self.use_diff = use_diff
        self.trim_end_frames = trim_end_frames
        self.cache_in_memory = cache_in_memory
        self.lru_cache_size = lru_cache_size
        self.load_tactile = load_tactile
        self.return_raw_uint8 = return_raw_uint8 and load_tactile

        allowed_set = set(allowed_segment_types) if allowed_segment_types is not None else None

        self.segments: list[dict[str, Any]] = []
        self._index: list[tuple[int, int]] = []

        for meta in self.manifest.get("segments", []):
            if split != "all" and meta.get("split") != split:
                continue
            if allowed_set is not None and meta.get("segment_type") not in allowed_set:
                continue
            if int(meta.get("max_bilateral_run", 0)) < min_bilateral_run:
                continue

            usable_len = int(meta["num_frames"]) - trim_end_frames - horizon
            if usable_len <= 0:
                continue

            local_seg_idx = len(self.segments)
            self.segments.append(meta)
            for t in range(usable_len):
                self._index.append((local_seg_idx, t))

        self._mem_cache: dict[int, dict[str, np.ndarray]] = {}
        self._lru_cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()

        if self.cache_in_memory:
            seg_indices = range(len(self.segments))
            if show_progress and len(self.segments) > 0:
                seg_indices = tqdm(
                    seg_indices,
                    desc=f"Loading {split} segments to RAM",
                    unit="seg",
                    dynamic_ncols=True,
                )
            for seg_idx in seg_indices:
                self._mem_cache[seg_idx] = self._read_segment_npz(seg_idx)

    def _read_segment_npz(self, seg_idx: int) -> dict[str, np.ndarray]:
        npz_path = self.processed_dir / self.segments[seg_idx]["file"]
        keys_needed = (
            None
            if self.load_tactile
            else ("gripper_pos", "force_left", "force_right", "timestamps")
        )
        with np.load(npz_path) as data:
            if keys_needed is None:
                return {k: data[k] for k in data.files}
            return {k: data[k] for k in keys_needed if k in data.files}

    def _get_segment_arrays(self, seg_idx: int) -> dict[str, np.ndarray]:
        if self.cache_in_memory:
            return self._mem_cache[seg_idx]

        cached = self._lru_cache.get(seg_idx)
        if cached is not None:
            self._lru_cache.move_to_end(seg_idx)
            return cached

        loaded = self._read_segment_npz(seg_idx)
        self._lru_cache[seg_idx] = loaded
        if len(self._lru_cache) > self.lru_cache_size:
            self._lru_cache.popitem(last=False)
        return loaded

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seg_idx, t = self._index[idx]
        arrs = self._get_segment_arrays(seg_idx)

        hist_indices = [max(0, t - self.history_len + 1 + i) for i in range(self.history_len)]

        gripper_pos = arrs["gripper_pos"][hist_indices, None].astype(np.float32)
        force = np.concatenate(
            [arrs["force_left"][hist_indices], arrs["force_right"][hist_indices]],
            axis=-1,
        ).astype(np.float32)

        curr_w = arrs["gripper_pos"][t]
        future_w = arrs["gripper_pos"][t + 1 : t + 1 + self.horizon]
        target_delta = (future_w - curr_w).astype(np.float32)

        item: dict[str, torch.Tensor] = {
            "gripper_pos": torch.from_numpy(np.ascontiguousarray(gripper_pos)),
            "force": torch.from_numpy(np.ascontiguousarray(force)),
            "target_delta": torch.from_numpy(np.ascontiguousarray(target_delta)),
        }

        if not self.load_tactile:
            return item

        if self.return_raw_uint8:
            item["tactile_left"] = torch.from_numpy(arrs["tactile_left"][hist_indices])
            item["tactile_right"] = torch.from_numpy(arrs["tactile_right"][hist_indices])
            item["ref_left"] = torch.from_numpy(arrs["ref_left"])
            item["ref_right"] = torch.from_numpy(arrs["ref_right"])
            return item

        left_imgs = arrs["tactile_left"][hist_indices].astype(np.float32)
        right_imgs = arrs["tactile_right"][hist_indices].astype(np.float32)
        if self.use_diff:
            left_imgs = (left_imgs - arrs["ref_left"].astype(np.float32)[None, ...]) / 255.0
            right_imgs = (right_imgs - arrs["ref_right"].astype(np.float32)[None, ...]) / 255.0
        else:
            left_imgs = left_imgs / 255.0
            right_imgs = right_imgs / 255.0

        # Concatenate left+right RGB along channels and convert (H, h, w, 6) -> (H, 6, h, w)
        tactile = np.concatenate([left_imgs, right_imgs], axis=-1)
        tactile = np.transpose(tactile, (0, 3, 1, 2)).astype(np.float32, copy=False)
        item["tactile"] = torch.from_numpy(np.ascontiguousarray(tactile))
        return item

    def get_all_target_deltas(self) -> np.ndarray:
        """Compute all sample target_delta arrays (N, horizon) without loading image tensors."""
        if not self._index:
            return np.zeros((0, self.horizon), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for seg_idx, meta in enumerate(self.segments):
            if self.cache_in_memory:
                pos = self._mem_cache[seg_idx]["gripper_pos"].astype(np.float32)
            else:
                npz_path = self.processed_dir / meta["file"]
                with np.load(npz_path) as data:
                    pos = data["gripper_pos"].astype(np.float32)

            usable_len = len(pos) - self.trim_end_frames - self.horizon
            if usable_len <= 0:
                continue
            t_idx = np.arange(usable_len)[:, None]
            offsets = np.arange(1, self.horizon + 1)[None, :]
            deltas = pos[t_idx + offsets] - pos[:usable_len, None]
            chunks.append(deltas.astype(np.float32))

        if not chunks:
            return np.zeros((0, self.horizon), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def get_all_forces(self) -> np.ndarray:
        """Load all usable bilateral 12-D force vectors (N, 12) without loading image tensors."""
        if not self._index:
            return np.zeros((0, 12), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for seg_idx, meta in enumerate(self.segments):
            if self.cache_in_memory:
                f_l = self._mem_cache[seg_idx]["force_left"].astype(np.float32)
                f_r = self._mem_cache[seg_idx]["force_right"].astype(np.float32)
            else:
                npz_path = self.processed_dir / meta["file"]
                with np.load(npz_path) as data:
                    f_l = data["force_left"].astype(np.float32)
                    f_r = data["force_right"].astype(np.float32)

            usable_len = len(f_l) - self.trim_end_frames - self.horizon
            if usable_len <= 0:
                continue
            chunks.append(np.concatenate([f_l[:usable_len], f_r[:usable_len]], axis=-1))

        if not chunks:
            return np.zeros((0, 12), dtype=np.float32)
        return np.concatenate(chunks, axis=0)


def compute_force_stats(
    dataset: TactileGraspDataset,
    log_compress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel (mean, std) of 12-D bilateral force without loading tactile images."""
    forces = dataset.get_all_forces()
    if len(forces) == 0:
        raise ValueError("Cannot compute force stats on an empty dataset.")
    if log_compress:
        forces = np.sign(forces) * np.log1p(np.abs(forces))
    mean = np.mean(forces, axis=0).astype(np.float32)
    std = np.std(forces, axis=0).astype(np.float32)
    return mean, std


def compute_action_stats(
    dataset: TactileGraspDataset,
    stationary_threshold: float = 0.001,
) -> ActionStats:
    """Compute target_delta normalization statistics without loading tactile images."""
    deltas = dataset.get_all_target_deltas()
    if len(deltas) == 0:
        raise ValueError("Cannot compute action stats on an empty dataset.")

    max_abs = np.max(np.abs(deltas), axis=1)
    stationary_frac = float(np.mean(max_abs < stationary_threshold))
    return ActionStats(
        mean=np.mean(deltas, axis=0).astype(np.float32),
        std=np.std(deltas, axis=0).astype(np.float32),
        min=np.min(deltas, axis=0).astype(np.float32),
        max=np.max(deltas, axis=0).astype(np.float32),
        q01=np.quantile(deltas, 0.01, axis=0).astype(np.float32),
        q99=np.quantile(deltas, 0.99, axis=0).astype(np.float32),
        num_samples=int(len(deltas)),
        stationary_fraction=stationary_frac,
    )


def compute_sample_weights(
    dataset: TactileGraspDataset,
    active_threshold: float = 0.001,
    active_weight: float = 5.0,
) -> torch.Tensor:
    """Assign higher sampling weights to active closing/adjusting frames for WeightedRandomSampler."""
    if active_threshold < 0.0:
        raise ValueError("active_threshold must be >= 0.0")
    if active_weight <= 0.0:
        raise ValueError("active_weight must be > 0.0")

    deltas = dataset.get_all_target_deltas()
    if len(deltas) == 0:
        return torch.zeros(0, dtype=torch.float64)

    is_active = np.max(np.abs(deltas), axis=1) >= active_threshold
    weights = np.where(is_active, active_weight, 1.0).astype(np.float64)
    return torch.from_numpy(weights)
