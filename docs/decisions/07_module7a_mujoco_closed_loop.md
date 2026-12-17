# Module 7A: Closed-Loop Control Layer and MuJoCo Multi-Stiffness Simulation

## 1. Architecture and Isolation

Module 7A adds a Sim2Real-ready closed-loop controller and a MuJoCo physics testbed without modifying any data, model, or training code:

- Code isolation: `src/tactile_grasping/control/` and `src/tactile_grasping/sim/` call `TactileGraspPolicy.predict_delta()` read-only during inference.
- Dependency isolation: MuJoCo and the official gripper description package sit under `[project.optional-dependencies] sim` in `pyproject.toml`.
- Shared backend protocol (`GripperBackend`): a four-method interface (`get_observation`, `send_target`, `step`, `close`) shared by both `MuJoCoGraspEnv` and `XenseHardwareBackend` (Module 7B) so simulation and hardware run the same 30 Hz controller, history buffer, temporal ensembling, and safety guard.

---

## 2. Control Layer (`control/`)

### 2.1 Observation Contract

Gripper aperture uses normalized `gripper_pos ∈ [0.0, 1.0]` (`0 = closed`, `1 = open`) and bilateral 6-D forces are concatenated into `force_12d ∈ R^12`, matching TacVerse and `xense.taccap`. `ObservationHistoryBuffer` estimates static force zero-bias (median) and captures unloaded reference images at startup, boundary-replicates the first frame during cold start (matching `TactileGraspDataset`), and formats image differences as `(img - ref) / 255.0` in shape `(H, 6, h, w)`.

### 2.2 Command Anchor for Impedance-Controlled Grippers

Under position/impedance control, grasping force comes from virtual indentation: $F \approx k_p \cdot (q_{\text{meas}} - q_{\text{cmd}})$.

If the controller anchors each step to `measured` position (`anchor_mode = "measured"`), outputting a steady hold command `delta_w = 0` after contact resets `w_cmd = w_measured`, dropping virtual indentation and contact force to zero and causing the object to slip. We therefore default to `anchor_mode = "commanded"` with anti-windup (`max_tracking_lag = 0.30`):
- `delta_w < 0` increases virtual indentation and builds grip force;
- `delta_w = 0` maintains the current indentation and holds steady force;
- `delta_w > 0` reduces indentation to relieve force;
- `max_tracking_lag = 0.30` (~7.6 N cap) prevents runaway integral windup while still allowing over-closing policies to reveal crushing failures when `enable_force_guard` is off during evaluation.

### 2.3 Action Aggregation and Three-Level Safety Guard

- `ActionAggregator`: supports `first_step` (`chunk[0]`) and `temporal_ensemble` (converting cumulative chunk deltas `chunk[k] = w[t+k+1] - w[t]` into absolute targets and exponentially averaging overlapping predictions).
- `SafetyGuard`: applies L1 per-step clipping, L2 optional soft/hard over-force protection (`overforce_block` / `emergency_relief`, disabled during fair policy benchmarking and enabled by default on real hardware), anti-windup, and L3 mechanical joint limits.
- `LearnedPolicyAdapter`: loads any `best.pt` via `load_checkpoint()` with an explicit `force_scale` calibration factor.

---

## 3. MuJoCo Multi-Stiffness Environment (`sim/`)

- Official `XTac-UMI G1 RS00` MJCF (`--gripper-model xtac_umi_g1`, default): installed via the MIT-licensed `xtac-umi-description` package (locked in `uv.lock`, keeping large STL meshes out of Git). `mujoco.MjSpec.attach()` mounts `taccap_g1_slave_rs00_{left,right}.xml` inverted beneath a Z-axis `lift_joint` (`0–0.15 m`), preserving official RobStride RS00 actuator parameters (`kp = 40`, `kv = 2`, `forcerange = ±3.6 N·m`) and symmetric `0..0.5047 rad` finger coupling. `GripperBindings` linearly maps joint angles to `w ∈ [0.0, 1.0]`. A lightweight parallel gripper (`--gripper-model simple`) remains available as a fallback.
- Real gel-pad collision fix (`scene.py` / `mujoco_env.py`): MuJoCo wraps each concave full-finger collision mesh (`left_link_collision` / `right_link_collision`) in a convex hull, creating an invisible wall inside the finger that triggers early ghost contacts before the gel pads touch the object. During `MjSpec` assembly we disable the coarse full-finger collision meshes and enable the convex fingertip gel meshes (`left_link_visual_gel` / `right_link_visual_gel`) as active colliders. Regression test `test_xtac_umi_g1_contact_occurs_at_actual_gel_pad_no_ghost_hull` locks first-contact clearance error to `< 4 mm`.
- Substep contact sensing: every 1 ms physics substep (33 substeps per 30 Hz control step) queries `mujoco.mj_contactForce()` on object-to-gel contacts, rotates forces/torques into each gel pad's local frame (`[fx, fy, fz, tx, ty, tz] × 2`), and tracks peak substep normal force and object compression.
- Headless rendering: defaults `MUJOCO_GL = egl` on Linux/WSL2 if unset, hides debug site groups, and supports `--video-stride` (default `2`) with matched real-time MP4 playback FPS.
- Five-stage closed-loop protocol: unloaded calibration -> approach -> contact braking/force settling (switching to `HOLDING` upon bilateral contact and action convergence) -> 30 Hz closed-loop lift and hover -> automated `success / damaged / slipped` verdict.

---

## 4. Closed-Loop Benchmark Results (`xtac_umi_g1` Gel-Pad Collision)

All 73 unit and physics regression tests passed when Module 7A landed (later expanded to 90 tests with Module 7B).

Zero-shot Real-to-Sim benchmark (`scripts/run_sim_eval.py --gripper-model xtac_umi_g1 --trials 10 --record-video --video-stride 4 --approach-mode pre_contact_assist`, hard force guard disabled; 30 trials per policy across rigid block, fragile egg, and soft bread):

| Policy | Success Rate | Damage Rate | Slip Rate | Mean Peak Force (N) | `rigid_block` (S/D/Sl) | `fragile_egg` (S/D/Sl) | `soft_bread` (S/D/Sl) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `open_loop_blind` | `0.0%` | `93.3%` | `6.7%` | `14.46` | `0% / 80% / 20%` | `0% / 100% / 0%` | `0% / 100% / 0%` |
| `force_threshold` (rule-based) | `100.0%` | `0.0%` | `0.0%` | `1.26` | `100% / 0% / 0%` | `100% / 0% / 0%` | `100% / 0% / 0%` |
| `ms_h1_no_tactile` (blind, H=1) | `33.3%` | `66.7%` | `0.0%` | `8.26` | `50% / 50% / 0%` | `30% / 70% / 0%` | `20% / 80% / 0%` |
| **`ms_h1_force_gru` (force, H=1)** | **`90.0%`** | **`10.0%`** | **`0.0%`** | **`1.78`** | **`100% / 0% / 0%`** | **`100% / 0% / 0%`** | **`70% / 30% / 0%`** |
| `ms_force_gru` (force, H=4) | `50.0%` | `16.7%` | `33.3%` | `2.53` | `60% / 0% / 40%` | `70% / 0% / 30%` | `20% / 50% / 30%` |
| `ms_res_force_gru` (residual, H=4) | `26.7%` | `20.0%` | `56.7%` | `2.25` | `40% / 0% / 60%` | `40% / 0% / 60%` | `0% / 60% / 50%` |
| **`cso_force_gru` (4f force + 1f pos)** | **`90.0%`** | **`10.0%`** | **`0.0%`** | `2.47` | **`100% / 0% / 0%`** | **`100% / 0% / 0%`** | **`70% / 30% / 0%`** |
| `cso_res_force_gru` (residual + CSO) | `46.7%` | `53.3%` | **`0.0%`** | `4.78` | `100% / 0% / 0%` | `40% / 60% / 0%` | `0% / 100% / 0%` |

Main conclusions:
- Zero-shot Real-to-Sim tactile feedback works: at `H = 1`, `ms_h1_force_gru` raised success from `33.3%` (`ms_h1_no_tactile`) to `90.0%` and cut mean peak force by `78.5%` (`8.26 N -> 1.78 N`), lifting 100% of blocks and eggs and 70% of soft bread with zero slips.
- `--current-state-only` (CSO) eliminates `H = 4` causal confusion: masking the past 3 gripper positions while keeping 4 frames of force raised `cso_force_gru` success from `50.0%` to `90.0%` and dropped slip rate from `33.3%` to `0.0%` (and dropped `cso_res_force_gru` slip rate from `56.7%` to `0.0%`), holding steady at `1.0–1.4 N` while keeping `+13.8%` higher offline sign accuracy than `H = 1` (`82.6% vs 68.8%`).
- Residual `base_head(w)` causes slow closed-loop creep: even with zero slips, `cso_res_force_gru`'s blind proprioceptive bias accumulated over 60 steps at 30 Hz, ramping contact force from `1.2 N` to `5.0 N` and crushing soft bread (`100%`) and eggs (`60%`). Non-residual tactile-gated GRUs avoid this drift.
