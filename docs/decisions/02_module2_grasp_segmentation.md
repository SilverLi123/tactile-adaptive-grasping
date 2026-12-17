# Module 2: Grasp Segmentation and Action Delta Labeling

## 1. Bimanual-to-Single-Hand Abstraction

Raw TacVerse recordings are bimanual (29-D state and four tactile sensors), while this stage targets single-gripper adaptive grasping. `extract_hand_trajectory(episode, side)` maps either hand into an identical `HandTrajectory` structure (index `9` for left gripper, index `19` for right gripper, paired with its two 6-D force streams and two tactile video streams). Every bimanual episode therefore yields two independent single-hand training trajectories.

## 2. Force-Based Zero-Bias Calibration and Hysteresis Segmentation

Gripper aperture alone cannot indicate contact across objects of different sizes, and human operators often move empty-handed with the gripper partially closed. The Xense sensor's calibrated 6-D `force_resultant` responds directly to physical contact and is unaffected by lighting drift.

Segmentation works in three steps:

1. Unloaded zero-bias estimation: take the median `[fx, fy, fz]` over open-gripper frames (top 15% aperture and `>= 0.70`), subtract per sensor, take `max(left_norm, right_norm)`, and smooth with a 5-frame (~0.17 s) moving average.
2. Hysteresis thresholding: require `force_on > force_off` (default `0.35 / 0.15`) so minor force ripples near the threshold do not fracture a single grasp. Gaps up to `merge_gap_frames = 10` are merged, and contacts shorter than `min_contact_frames = 15` are discarded.
3. Pre-contact approach window: retain `pre_contact_frames = 15` (~0.5 s) before `contact_start` so the policy observes approach, braking, and steady holding in each segment.

## 3. Relative Action Delta Labels

`compute_action_deltas(gripper_pos, horizon)` computes relative future aperture increments $\Delta w_t = w_{t+k} - w_t$ for $k = 1 \dots H$. This matches UMI's relative action formulation and extends directly to multi-step action chunking.

---

## 4. Full-Dataset Verification (`TacVerse/xtac-umi-g1-place-egg-into-tray`, Episodes 0–9)

All 10 episodes (20 single-hand trajectories, 50,836 single-hand frames at 30 fps) were segmented, plotted (`outputs/module2_segmentation/xtac-umi-g1-place-egg-into-tray_ep{0..9}_segments.png`), and quantitatively checked before refinement.

### 4.1 Baseline Counts (`force_on = 0.35, force_off = 0.15`)

- State-action alignment: `max|action[t] - state[t+1]| = 0.000000` across all 20 trajectories, confirming `action[t]` is the next-frame state target.
- Sensor zero-bias: estimated static force bias norm is `<= 0.001` on all 20 trajectories.
- Segments extracted: 79 total (10,036 contact frames = 19.7%; 11,612 padded frames = 22.8%):
  - 65 object/egg grasps (`min_gripper_pos` in `[0.22, 0.31]`, duration 3.3–7.3 s, peak force `2.6–12.8`), covering all 60 primary egg grasps (6 eggs per episode) plus a few regrasps and single-finger touches.
  - 14 thin lid-pinch segments (`min_gripper_pos` in `[0.01, 0.06]`, duration 0.5–2.7 s, peak force `0.54–3.55`) from closing the carton lid.
  - 0 wide-open false positives (`min_gripper_pos > 0.45`).

### 4.2 Threshold Sensitivity

| `(force_on, force_off)` | Segments | Contact Frames | Mean Start / End Shift vs Default (frames) | Trajectories Changed |
|---|---:|---:|---|---|
| `(0.15, 0.05)` | 92 | 10,780 | `-1.43 / +2.71` | 11 (adds low-force noise segments) |
| `(0.25, 0.10)` | 82 | 10,310 | `-0.65 / +1.26` | 5 (3–4 weak lid touches added) |
| **`(0.35, 0.15)` (default)** | **79** | **10,036** | **`0.00 / 0.00`** | **baseline** |
| `(0.50, 0.20)` | 78 | 9,870 | `+1.29 / -0.65` | 1 (`ep03 right` drops 1 weak lid pinch) |
| `(0.75, 0.30)` | 75 | 9,609 | `+2.48 / -1.68` | 3 (starts dropping real lid pinches) |
| `(1.00, 0.40)` | 71 | 9,355 | `+3.27 / -3.62` | 6 |
| `(1.50, 0.50)` | 67 | 9,008 | `+6.27 / -3.57` | 10 (~0.21 s onset delay) |

`(0.35, 0.15)` through `(0.50, 0.20)` forms a flat plateau. Lower thresholds pull in noise; thresholds at or above `0.75` delay contact detection and drop light touches.

### 4.3 False Contacts, Missed Grasps, and Operator Behavior

- Single-finger pokes: `ep03 right seg#0` (`t = 6.1..7.2 s`, `peakF = 1.16`) and `ep03 left seg#3` (`t = 73.0..76.5 s`, `peakF = 2.87`) show force on only one finger while the opposite finger reads near zero (grazing an egg before grasping, or pressing the lid down). Because `combined_force = max(left, right)` ignores bilaterality, these pass the base detector.
- Zero missed primary egg grasps: all 60 egg grasps across all 10 episodes are detected, including asymmetric episodes like `ep02` (5 left, 1 right). The 43 sub-threshold force blips outside segments (`>= 0.15` for `>= 3` frames) are 3–14 frame incidental lid brushes. Another 77 intervals show low aperture (`< 0.35`) with zero force (`peakF ≈ 0`); visual inspection confirms these are empty-handed pre-closed transit motions (`0.28–0.33`).

### 4.4 Approach Window, Release Tail, and Overlap Diagnostics

- Approach window (`pre_contact_frames = 15`): median `w[start_frame] - w[contact_start]` is only `0.0222`, and 37/79 segments (46.8%) close by less than `0.02` in the 0.5 s before contact because operators often pre-close to `~0.30` and lower the arm onto the egg. Single-step `delta_w` clusters tightly near zero (`mean = -0.000132`, `std = 0.003468`, `q01 = -0.01034`, `q99 = +0.00761`, with `82.3%` of frames satisfying `|delta_w| < 0.001`).
- Release tail (`post_contact_frames = 5`): across 74/79 segments with clear opening, gripper opening (`+0.03` above steady median) occurs at a median offset of `+5.0` frames after `contact_end` (IQR `[+2.0, +11.8]`, max `+26`). With `end_frame = contact_end + 5`, 36/79 segments (45.6%) end mid-release (`dw > 0.003/frame`). Training a tactile-only policy on arm-triggered release frames creates causal confusion.
- Segment overlap: 1 adjacent overlap occurred in `ep03 right` between `seg#5` (`[2114, 2151)`) and `seg#6` (`[2146, 2178)`). Two lid pinches were 11 frames apart (1 frame wider than `merge_gap_frames = 10`), and clamping `seg_start` against `prev_contact_end` (`2146`) instead of `prev_end_frame` (`2151`) caused a 5-frame overlap where `seg#6.start_frame` still carried `0.259` residual force.

### 4.5 Unloaded Reference Frame Verification

In `meta/episodes/**/*.parquet`, `tactile/{sensor}/reference_frame_index` is `0` for all 10 episodes and all 4 sensors, with aperture `0.873–1.000` and force `<= 0.005`. Using `seg.start_frame` directly passed on 78/79 segments, but failed on `ep03 right seg#6` (`force = 0.259`). Checking decoded RGB pixel MAD (0–255 scale) on `ep00 / ep01 / ep05 / ep09` showed `MAD(meta_ref, seg0_start) = 1.72–2.17` (compression and mild drift) and nearly identical peak-contact signal (`8.07 vs 7.94`, `6.70 vs 6.61`, `4.99 vs 5.02`). Both references are valid once unloaded force is checked (`F <= 0.05`), with fallback to official `metadata` frame `0` whenever `seg.start_frame` is loaded.

---

## 5. Refinements and Before/After Comparison

Keeping the base detector unchanged (`combined_force = max(left, right)`, `force_on = 0.35`, `force_off = 0.15`, `merge_gap_frames = 10`), we implemented five targeted fixes verified by 24 unit and regression tests:

1. Optional bilateral contact filter (`require_bilateral_contact = False` by default, `bilateral_force_threshold = 0.15`, `min_bilateral_frames = 10`), recording `max_bilateral_run` per segment.
2. Strict non-overlapping bounds: clamp `seg_start` against `prev_end_frame` and `seg_end` against `next_contact_start`.
3. Default `post_contact_frames = 0` to cut trailing release frames.
4. Unloaded reference verification (`load_episode_reference_frames()`): verify `finger_force[seg_start] <= max_reference_force (0.05)` per finger, falling back to `metadata` (or `trajectory_min_force` if metadata is absent), and record `reference_frame_left/right` and `reference_source_left/right`.
5. Segment type labeling (`annotate_segment_type = True`): tag each segment as `object_grasp`, `lid_pinch`, or `wide_contact` by `min_gripper_pos`.

### 5.1 Quantitative Comparison (Episodes 0–9, 20 Single-Hand Trajectories)

| Metric | Before (`post = 5`) | After Default (`post = 0, bilateral = False`) | After + Bilateral Filter (`bilateral = True`) |
|---|---:|---:|---:|
| Total segments | 79 (65 obj + 14 pinch) | 79 (65 `object_grasp` + 14 `lid_pinch`) | 68 (62 `object_grasp` + 6 `lid_pinch`) |
| Primary egg grasps detected | 60 / 60 (100%) | **60 / 60 (100%)** | **60 / 60 (100%)** |
| `object_grasp` per episode | `{6,6,6,8,7,8,6,6,6,6}` | `{6,6,6,8,7,8,6,6,6,6}` | `{6,6,6,6,6,8,6,6,6,6}` |
| Overlapping segment pairs | 1 (`ep03 right`, 5 frames) | **0** | **0** |
| Segments ending mid-release (`dw > 0.003`) | 36 / 79 (45.6%) | **23 / 79 (29.1%)** | **18 / 68 (26.5%)** |
| Reference sources (both fingers) | unchecked (7 > 0.05) | `segment_start`: 150, `metadata`: 8 | `segment_start`: 130, `metadata`: 6 |
| Max reference-frame contact force | `0.2591` (contaminated) | **`0.0401`** (100% `<= 0.05`) | **`0.0401`** (100% `<= 0.05`) |
| 1-step `delta_w` (`q01 / q99`) | `-0.01034 / +0.00761` | `-0.01033 / +0.00222` | `-0.00793 / +0.00201` |

Enabling `require_bilateral_contact = True` removes 11 non-bilateral touches, including all 3 single-finger pokes in the egg aperture band (`ep03 left [2191-2295]`, `ep03 right [184-216]`, `ep04 left [2357-2427]`) and 8 single-finger lid brushes, while keeping all 60 primary egg grasps (`ep05`'s 8 segments include 2 real bilateral regrasps) and 6 bilateral lid pinches. Metadata fallback triggered on 7 segments (8 finger channels), dropping `ep03 right seg#6` reference forces to `0.0002 / 0.0001`.

---

## 6. Remaining Limitations

1. Severe action imbalance: in the 11,217 refined frames, 1-step `delta_w` is `11.4%` closing (`<= -0.001`), `84.2%` near-stationary (`|dw| < 0.001`), and `4.4%` opening (`>= +0.001`) (`85.5%` stationary under bilateral filtering, `std = 0.002084`). Downstream training needs target normalization, multi-stiffness tasks with larger closing strokes, and active-frame oversampling to prevent policies from collapsing to constant zero.
2. Residual opening at segment end: even with `post_contact_frames = 0` (`q99` down from `+0.00761` to `+0.00222`), `29.1%` of segments (`26.5%` bilateral) begin opening slightly before `contact_end`. `TactileGraspDataset` exposes `trim_end_frames` to trim trailing release frames when needed.
3. Single-finger touches kept by default: `require_bilateral_contact = False` preserves all 14 lid pinches along with 3 single-finger touches; datasets can filter online via `segment_type` and `min_bilateral_run`.
4. Single-task validation scope: these diagnostics cover `place-egg-into-tray` only; thresholds and `lid_pinch_max_pos = 0.12` should be spot-checked when packing new stiffness domains.
