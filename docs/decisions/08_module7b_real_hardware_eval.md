# Module 7B: Real-Hardware Deployment and Generalization Guide (Xense XTac-UMI G1)

## 1. Scope and Module Isolation

Module 7B connects `ClosedLoopGraspController` (Module 7A) to the physical **Xense XTac-UMI G1 motorized follower gripper** and bilateral visuotactile sensors for unseen-object hardware experiments, with zero changes to `data/`, `models/`, or `train/`:

- Hardware backend (`src/tactile_grasping/control/xense_backend.py`): implements `GripperBackend` over `xense.taccap` (`scan_grippers`, `FollowerGripper`, `ImpedanceConfig.for_spec`, `ImpedanceController`, `snapshot`) and `xensesdk` (`Sensor.create`, `OutputType.Rectify`, `OutputType.ForceResultant`).
- Trial logging and aggregation (`src/tactile_grasping/control/real_eval.py`): writes per-trial raw `.npz` traces and dual-panel plots, appends crash-safe JSONL records to `real_eval_log.jsonl`, and updates grouped `real_eval_summary.md` / `.json` tables by policy and object.
- Architecture auto-detection: `LearnedPolicyAdapter` loads all seven architectures (`no_tactile`, `force_gru`, `res_force_gru`, `cnn_mlp`, `cnn_gru`, `res_cnn_gru`, `res_multimodal_gru`, with or without `current_state_only = True`) and skips `Rectify` image reads for non-image policies to protect 30 Hz loop timing.

---

## 2. Hardware Alignment and Safety Safeguards

### 2.1 Tactile Image Color and Orientation Alignment

`xensesdk` `OutputType.Rectify` returns `(700, 400, 3)` portrait BGR frames by default, while TacVerse training frames are `(400, 700, 3)` landscape RGB (resized to `128×224`).

`preprocess_xense_rectify()` enables `bgr_to_rgb = True` and `image_rotate = "auto_ccw90"` by default (rotating portrait `H > W` frames 90° counterclockwise to landscape). Running `--check-sensors` writes `sensor_check.png` for a quick visual check of left/right finger IDs and orientation before powering the motor (use `--swap-fingers` if left and right are inverted, or `--image-rotate auto_cw90` / `180` if rotated).

### 2.2 Five-Layer Safety Architecture

- **L0 Firmware limits**: stall protection, thermal cutoffs, and RS00/EL05 torque limits are enforced by `ImpedanceConfig.for_spec()` and the gripper MCU firmware. Auto-discovery rejects `Leader` devices and only binds to `Follower` / `Slave` units.
- **L1 Software guard and three-layer `NaN/Inf` checks (enabled by default on hardware)**:
  - `np.isfinite` is checked in the sensor layer, history buffer, and `SafetyGuard` so `NaN >= soft_force_limit` (which evaluates to `False` in IEEE-754) can never bypass over-force protection.
  - `extract_snapshot_position()` rejects raw readings clearly outside normalized `[0, 1]` (such as unconverted millimeters) instead of silently clipping to full open.
  - Default limits: `max_close_step = 0.015`, `pos_min = 0.02`, `pos_max = 0.98`, `soft_force_limit = 4.0`, `hard_force_limit = 6.0`, paired with `anchor_mode = "commanded"`.
- **L2 Stale-frame hold and disconnect abort**: any frame read failure or non-finite force marks the observation `is_stale = True`. `ClosedLoopGraspController` and `SafetyGuard` zero out the closing increment (`stale_obs_hold`) so the gripper never closes blind, and abort after `3` consecutive failures (`<= 100 ms`).
- **L3 Zero-motion emergency stop on exceptions**: `XenseHardwareBackend.__exit__` enters cleanup with `emergency = True` on any exception, executing `stop() -> motor.disable() -> close() -> release()` without sending an automatic open command. `run_real_grasp.py` catches `Ctrl-C` / exceptions, holds position while the operator supports the object, and waits for manual `o` input to open slowly.
- **L4 Preflight check and 30 Hz timing telemetry**: `check` runs a read-only `probe_xense_sdk_compatibility()` probe and verifies 6-D force and `[0, 1]` aperture ranges. `dry` and `run` print checkpoint `force_mean / force_std` alongside per-step loop latency `loop_ms (mean / p95 / max)` and 30 Hz overrun counts.

### 2.3 Hardware Presets and Synchronous Diagnostic Recording

- Presets (`src/tactile_grasping/control/presets.py`): stores fixed hardware parameters in `configs/real_hardware.yaml` (`--config` / `init` wizard), auto-discovers `outputs/runs/**/best.pt` metadata, and includes six stiffness object presets with recommended force guardrails.
- `DiagnosticRecorder` (enabled by default; toggle with `--record-data` / `--no-record-data`):
  1. `diagnostics/<trial_id>_diag.npz`: schema-compatible with Module 3, storing raw and bias-corrected bilateral 6-D forces, force bias, full multi-step predictions `raw_chunks (T, horizon)`, safety flags, and `128×224 uint8` bilateral tactile frames plus reference images for offline replay through any other policy.
  2. `diagnostics/<trial_id>_keyframes.png`: extracts four keyframes (start, contact onset, peak force, end/hold) showing left/right tactile frames, `|img - ref|` heatmaps, and action/force readouts.

---

## 3. Lab Operating Checklist

Run on an Ubuntu 22.04+ host connected to the physical XTac-UMI G1 with `xense.taccap` and `xensesdk` installed.

### Option A: Interactive Menu (Recommended)

```bash
.venv/bin/python scripts/run_real_grasp.py
```

Follow the menu in order:
1. `[6]` Create `configs/real_hardware.yaml` (auto-scans the gripper and saves left/right sensor serial numbers once).
2. `[2]` Read-only sensor check (motor unpowered; inspect `preflight/sensor_check.png` for orientation and live force readings).
3. `[3]` Dry-run inference test (motor unpowered; pinch the gel pads by hand and verify `raw_dw` braking and loop latency).
4. `[4]` Hardware generalization trials: pick any discovered checkpoint from `outputs/runs/**/best.pt` and object preset; switch models or objects between trials without reconnecting, then review auto-generated `real_eval_summary.md` and keyframe images.

### Option B: Direct Subcommands (Auto-Loads `configs/real_hardware.yaml`)

```bash
.venv/bin/python scripts/run_real_grasp.py init
.venv/bin/python scripts/run_real_grasp.py scan
.venv/bin/python scripts/run_real_grasp.py check
.venv/bin/python scripts/run_real_grasp.py dry -m ms_h1_force_gru
.venv/bin/python scripts/run_real_grasp.py run -m ms_h1_force_gru -p paper_cup -n 5 --record-data
.venv/bin/python scripts/run_real_grasp.py report
```

---

## 4. Offline Mock Verification

`tests/test_xense_backend.py` adds 12 pure-software mock tests (bringing the repository total to **90 passing tests, 0 warnings**) without touching physical hardware. The suite covers device scanning, BGR-to-RGB conversion and portrait-to-landscape rotation, `dry_run` motor lockout, `swap_fingers`, skipping image reads for force-only models, stale-frame holding and disconnect abort, end-to-end closed-loop execution for `res_force_gru`, `res_cnn_gru`, and `res_multimodal_gru` (including `current_state_only`), YAML presets and checkpoint discovery, `DiagnosticRecorder` outputs (`_diag.npz` and `_keyframes.png`), and summary report generation.
