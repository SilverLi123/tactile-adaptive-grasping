# Module 3: Tactile Preprocessing, Offline Packing, and PyTorch Dataset

## 1. Why Offline Segment Packing (`.npz` + `manifest.json`)

Raw Xense tactile videos are `400×700×3` H.264 MP4 streams. Decoding H.264 on the CPU during training leaves the GPU idle waiting on video decoding and cross-disk I/O.

Instead, `scripts/build_dataset.py` packs each grasp segment into an uncompressed `uint8` file `segments/seg_XXXXX.npz` indexed by a human-readable `manifest.json`. Storing raw `uint8` keeps disk usage manageable while reading much faster than `float32`. `TactileGraspDataset` supports two memory modes: `cache_in_memory = True` for high-RAM servers, and `cache_in_memory = False` with a bounded per-process LRU cache (`lru_cache_size = 8`) for low-RAM machines.

## 2. Resolution and Reference-Frame Subtraction

Frames are resized to `128×224`, preserving the exact `400:700 = 4:7` aspect ratio without distortion while keeping marker displacement textures legible.

During packing, left and right unloaded reference frames are extracted from the verified `reference_frame_left/right` indices produced by Module 2 (falling back to LeRobot v3 metadata frame `0` whenever `seg.start_frame` force exceeds `0.05`), and the reference source is logged in `manifest.json`. Disk shards store raw `uint8` frames plus reference frames; at load time, `use_diff = True/False` computes `(frame - ref) / 255.0 ∈ [-1, 1]` or `frame / 255.0 ∈ [0, 1]` on the fly (or on GPU via `return_raw_uint8 = True`), allowing raw-vs-difference ablations without repacking.

## 3. Leakage Prevention and Online Filtering

`assign_episode_splits()` splits whole episodes per `(task_name, episode_index)` by placing the trailing `val_ratio` (default 20%) of episodes into `val`, preventing adjacent frames from the same trajectory from leaking across train and validation.

`manifest.json` stores `segment_type` (`object_grasp`, `lid_pinch`, `wide_contact`) and `max_bilateral_run`. `TactileGraspDataset` filters online by `allowed_segment_types`, `min_bilateral_run`, and `trim_end_frames` without re-decoding source videos.

## 4. Sliding Windows, Action Targets, and Class Imbalance

Each dataset item provides:
- `tactile`: `(H, 6, 128, 224)` (history length `H`, left + right RGB stacked along channels, boundary-replicated at segment start; or raw uint8 tensors when `return_raw_uint8 = True`).
- `gripper_pos`: `(H, 1)`.
- `force`: `(H, 12)` (bilateral 6-D resultant forces).
- `target_delta`: `(horizon,)`, sampled strictly over `t ∈ [0, N - trim_end_frames - horizon - 1]` so every target is a real future delta $\Delta w_t = w_{t+k} - w_t$ with no zero-padding.

To handle the `84.2%` stationary-frame imbalance found in Module 2, `compute_action_stats()` computes per-horizon mean, std, and quantiles directly from `gripper_pos` without loading images, and `compute_sample_weights()` upweights active frames (`max(|target_delta|) >= active_threshold`) for PyTorch's `WeightedRandomSampler`.

## 5. Packing Verification (`TacVerse/xtac-umi-g1-place-egg-into-tray`, Episodes 0–9)

Measured output of `scripts/build_dataset.py` (`image_size = (128, 224)`, `val_ratio = 0.2`, `history_len = 4`, `horizon = 4`):

- Episodes processed: 10 (`ep 0–7` train, `ep 8–9` val).
- Segments: 79 total (`train = 65`, `val = 14`), 11,217 frames total.
- Segment types: `object_grasp = 65`, `lid_pinch = 14`.
- Reference sources: `segment_start = 150`, `metadata = 8` (158 finger channels total, matching Module 2).
- Disk footprint: `1854.06 MiB` (~1.81 GiB) uncompressed `uint8` `.npz`.
- Sliding-window samples (`H = 4, horizon = 4`): `Train = 8,864`, `Val = 2,037` (total `10,901 = 11,217 - 79 × 4`).
- Training `target_delta` statistics (4-step horizon):
  - `mean`: `[-0.00037, -0.00071, -0.00101, -0.00129]`
  - `std`: `[0.00251, 0.00467, 0.00657, 0.00828]`
  - `q01`: `[-0.00971, -0.01853, -0.02537, -0.03215]`
  - `q99`: `[+0.00167, +0.00335, +0.00476, +0.00636]`

With `horizon = 4`, active samples (`max|dw| >= 0.001`) rise from `15.8%` (1-step) to `39.1%`, reducing stationary samples to `60.9%`. Because step-4 `std` (`0.00828`) is 3.3× larger than step-1 `std` (`0.00251`), per-dimension z-score normalization `(y - mean) / std` is required in Module 4 so near-term and far-term steps receive balanced gradients.
