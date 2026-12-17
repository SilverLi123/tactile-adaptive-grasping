# Module 1: TacVerse Exploration and Data Layout Decisions

## 1. Environment and Storage Layout

Python 3.12 dependencies and `.venv` are managed through `pyproject.toml` and `uv`. Source code and `.venv` live inside the repository root so Git operations, imports, and small file reads stay fast.

Datasets and caches default to the relative `data/` directory (ignored via `/data/` in `.gitignore`) and can be redirected to external disks via `TACTILE_DATA_ROOT`, `TACTILE_DATASETS_DIR`, `TACTILE_HF_CACHE_DIR`, `HF_HOME`, or CLI flags. On WSL2, large datasets live under `/mnt/d/tactile_robotics_data/`.

## 2. Sensing Modalities (Tactile-First v1, RGB Extensible)

The initial v1 baseline uses bilateral visuotactile observations and gripper proprioception as policy inputs, omitting wrist/head RGB cameras for two reasons:

1. Avoiding visual shortcuts: imitation learning policies with RGB input often memorize lighting, background, or object appearance rather than contact deformation.
2. Better data efficiency on unseen objects: local gel deformation and slip patterns are largely appearance-invariant.

The data loader keeps RGB optional via `include_rgb` in `tacverse_loader.py` (default `False` to cut download volume), so vision-only or visuotactile-RGB comparisons can reuse the same interface later.

## 3. Reading TacVerse Datasets

`select_sample_files()` handles both LeRobot v2 (`episode_xxxxxx.parquet`, one file per episode) and LeRobot v3 (`file-xxx.parquet`, sharded multi-episode files). It downloads only `meta/` and the minimal requested shards rather than pulling the full repository. Tactile video keys are matched by keywords (`tactile`, `tac`, `xense`, `gelsight`).

Video frames are decoded with `PyAV` (`av`) into RGB `uint8` arrays of shape `(T, H, W, 3)`. Because LeRobot v3 concatenates multiple episodes into shared `.mp4` shards, `resolve_episode_video_slice()` and `read_episode_video_frames()` read `chunk_index`, `file_index`, `from_timestamp`, and `to_timestamp` from `meta/episodes/**/*.parquet` to extract exact per-episode frame slices.

## 4. Inspected Dataset Schema (`TacVerse/xtac-umi-g1-place-egg-into-tray`)

Verified directly with `scripts/explore_tacverse.py` on 2026-12-15:

- Metadata: `codebase_version = v3.0`, `fps = 30.0`, `total_episodes = 10`, `total_frames = 25418` (Episode 0 has 2,404 frames, ~80.1 s).
- State and action space (29-D `float32`, shared between `observation.state` and `action`):
  - Left hand TCP pose (indices `0–8`: `x, y, z, r1..r6`) and left gripper aperture (index `9`: `left_gripper.pos`).
  - Right hand TCP pose (indices `10–18`: `x, y, z, r1..r6`) and right gripper aperture (index `19`: `right_gripper.pos`).
  - Head 6-DoF pose (indices `20–28`).
  - Gripper aperture is normalized to `[0.0, 1.0]` (`1.0` open, `0.0` closed). Steady egg grasping in Episode 0 sits around `0.25–0.35`.
- Four visuotactile sensors (`left_tactile_left`, `left_tactile_right`, `right_tactile_left`, `right_tactile_right`), each providing four synchronized streams:
  1. Raw tri-color + dot-array video `observation.images.<sensor>`: `[400, 700, 3]`.
  2. 6-D resultant force/torque `observation.tactile.<sensor>.force_resultant`: `[6]` (`fx, fy, fz, tx, ty, tz`).
  3. 2-D marker coordinates `observation.tactile.<sensor>.marker2d`: `[1400]` (700 `(x, y)` points).
  4. Rendered marker displacement video `observation.tactile.<sensor>.marker_move`: `[400, 700, 3]` (visualization only; skipped during bulk downloads to halve storage).
- Synchronization check on Episode 0 (first 300 frames / 10 s):
  - Right gripper closes from `0.96` to `0.28` in the first 5 s while grasping an egg; `right_tactile_left/right` show clear marker displacement and frame-difference energy rising to `5.05 / 3.71`.
  - Left gripper stays open (`0.88–0.92`) with no noticeable tactile displacement (`diff_energy` at `2.09 / 2.00`).
  - State trajectories, 6-D resultant forces, and bilateral tactile videos are time-aligned, making `force_resultant` a reliable physical signal for grasp segmentation in Module 2.
