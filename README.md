# tactile-adaptive-grasping

Behavior-cloning adaptive grasping policies for the **Xense XTac-UMI G1** two-finger gripper, trained on **TacVerse** human demonstrations and evaluated across offline cross-object generalization, MuJoCo closed-loop physics simulation, and real-hardware deployment.

---

## Requirements and Platform Support

- **Python**: `>= 3.12`, managed with [`uv`](https://docs.astral.sh/uv/).
- **Training, offline evaluation, and MuJoCo simulation**: Linux, WSL2, or macOS. An NVIDIA CUDA GPU is recommended for CNN training (`~1.75 h` for 20 epochs on an RTX 3050 8 GB); force-only models (`force_gru`) train in ~1 minute on CPU or GPU.
- **Real hardware (`XTac-UMI G1`)**: Native **Ubuntu 22.04+** host with official [`xense.taccap` (`TacCap-Gripper`)](https://github.com/XenseRobotics-AI/TacCap-Gripper) and `xensesdk` installed. Direct hardware control is not supported on macOS or WSL2 because `TacCap-Gripper` requires Linux serial device paths and V4L2.

---

## Installation

```bash
git clone https://github.com/SilverLi123/tactile-adaptive-grasping.git
cd tactile-adaptive-grasping

# Core training and offline evaluation dependencies
uv sync

# Optional: MuJoCo and official XTac-UMI G1 MJCF gripper assets
uv sync --extra sim

# Verify installation (90 unit, control, and physics regression tests)
.venv/bin/pytest -q
```

If your primary drive is tight on disk space, point datasets and Hugging Face caches to a larger partition before downloading data:

```bash
export TACTILE_DATA_ROOT=/path/to/large_disk/tactile_robotics_data
```

---

## Step-by-Step Workflow

### Step 1: Download and Inspect TacVerse Data

Each TacVerse task is fetched directly from Hugging Face. By default, `explore_tacverse.py` downloads tactile videos and parquet trajectories while skipping wrist/head RGB videos (`--include-rgb` adds them).

```bash
# Training tasks (3 stiffness regimes: rigid parts, soft bread, fragile eggs)
.venv/bin/python scripts/explore_tacverse.py --repo-id TacVerse/xtac-umi-g1-parts-sorting
.venv/bin/python scripts/explore_tacverse.py --repo-id TacVerse/xtac-umi-g1-pick-one-bread-item-of-each-type
.venv/bin/python scripts/explore_tacverse.py --repo-id TacVerse/xtac-umi-g1-place-egg-into-tray

# Held-out unseen object task for zero-shot cross-object testing
.venv/bin/python scripts/explore_tacverse.py --repo-id TacVerse/xtac-umi-g1-stack-three-blocks
```

Each run also saves an alignment inspection plot under `outputs/module1_exploration/`.

### Step 2: Pack Processed Grasp Segments

`build_dataset.py` detects bilateral grasp contacts via 6-D resultant force hysteresis, verifies unloaded reference frames (`F <= 0.05`, falling back to LeRobot v3 metadata frame 0), resizes tactile frames to `128x224`, and writes uncompressed `uint8` `.npz` segment shards plus `manifest.json`.

```bash
# 1) Multi-stiffness training/validation set (80/20 episode-level split per task)
.venv/bin/python scripts/build_dataset.py \
  --dataset-dir data/datasets/xtac-umi-g1-parts-sorting \
  --dataset-dir data/datasets/xtac-umi-g1-pick-one-bread-item-of-each-type \
  --dataset-dir data/datasets/xtac-umi-g1-place-egg-into-tray \
  --output-dir data/processed/multi_stiffness \
  --val-ratio 0.2

# 2) Held-out unseen blocks test set (all episodes kept in one test split)
.venv/bin/python scripts/build_dataset.py \
  --dataset-dir data/datasets/xtac-umi-g1-stack-three-blocks \
  --output-dir data/processed/unseen_blocks \
  --val-ratio 0.0
```

### Step 3: Train Policies

All models write `best.pt`, `history.json`, `loss_curves.png`, and `val_predictions.png` to `--output-dir`.

**Primary closed-loop-safe visuotactile policy (`ms_cso_cnn_gru`)** — recommended for real-hardware testing. Masks past gripper positions (`--current-state-only`) to prevent closed-loop causal-confusion slipping, trims trailing release frames (`--trim-end-frames 10`), omits the blind residual `base_head` to avoid 30 Hz cumulative squeeze creep, and applies GPU tactile augmentation (`--tactile-aug`):

```bash
.venv/bin/python scripts/train.py \
  --processed-dir data/processed/multi_stiffness \
  --output-dir outputs/runs/ms_cso_cnn_gru \
  --arch cnn_gru \
  --history-len 4 \
  --current-state-only \
  --tactile-aug \
  --trim-end-frames 10 \
  --dropout 0.3 \
  --weight-decay 1e-3 \
  --epochs 20 \
  --batch-size 64 \
  --num-workers 0
```

**Closed-loop-safe 12-D force baselines (fast to train, used in MuJoCo closed-loop & hardware ablations)**:

```bash
# 4-frame tactile force + current gripper position (CSO)
.venv/bin/python scripts/train.py \
  --processed-dir data/processed/multi_stiffness \
  --output-dir outputs/runs/ms_cso_force_gru \
  --arch force_gru \
  --history-len 4 \
  --current-state-only \
  --trim-end-frames 10 \
  --dropout 0.2 \
  --epochs 20 \
  --batch-size 64

# 1-frame tactile force baseline (H=1)
.venv/bin/python scripts/train.py \
  --processed-dir data/processed/multi_stiffness \
  --output-dir outputs/runs/ms_h1_force_gru \
  --arch force_gru \
  --history-len 1 \
  --trim-end-frames 10 \
  --dropout 0.2 \
  --epochs 20 \
  --batch-size 64
```

**Memory tips for CNN training**:
- On high-RAM machines (`>= 16 GB` RAM, e.g., Colab T4 or Linux workstation), add `--cache-in-memory --num-workers 2` to preload all `.npz` segments into RAM.
- On low-RAM WSL2 machines (`6–8 GB` RAM), omit `--cache-in-memory`, keep `--num-workers 0`, and place `multi_stiffness` on native Linux ext4 (not `/mnt/d`) so reads stay fast (~1.7 GiB RAM, zero OOM).

### Step 4: Offline Multi-Model Evaluation

`evaluate.py` compares any number of checkpoints on the same dataset split and writes four files to `--output-dir`: `report.md`, `report.json`, `metrics_comparison.png`, and `trajectory_comparison.png`.

```bash
# In-distribution validation (parts + bread + egg)
.venv/bin/python scripts/evaluate.py \
  --processed-dir data/processed/multi_stiffness \
  --split val \
  --output-dir outputs/eval/ms_comparison \
  --checkpoint cso_force_gru=outputs/runs/ms_cso_force_gru/best.pt \
  --checkpoint cso_cnn_gru=outputs/runs/ms_cso_cnn_gru/best.pt

# Zero-shot cross-object generalization on unseen blocks
.venv/bin/python scripts/evaluate.py \
  --processed-dir data/processed/unseen_blocks \
  --split all \
  --output-dir outputs/eval/unseen_comparison \
  --checkpoint cso_force_gru=outputs/runs/ms_cso_force_gru/best.pt \
  --checkpoint cso_cnn_gru=outputs/runs/ms_cso_cnn_gru/best.pt
```

### Step 5: MuJoCo Closed-Loop Simulation

Requires `uv sync --extra sim`. Evaluates trained force policies zero-shot on the official `XTac-UMI G1 RS00` gripper across three simulated stiffness classes (`rigid_block`, `fragile_egg`, `soft_bread`) with hard force guard disabled by default so raw policy over-closing is visible.

```bash
.venv/bin/python scripts/run_sim_eval.py \
  --gripper-model xtac_umi_g1 \
  --trials 10 \
  --approach-mode pre_contact_assist \
  --record-video \
  --output-dir outputs/sim_eval/cso_benchmark \
  --checkpoint h1_force_gru=outputs/runs/ms_h1_force_gru/best.pt \
  --checkpoint cso_force_gru=outputs/runs/ms_cso_force_gru/best.pt
```

Outputs `sim_report.md`, `sim_report.json`, `sim_comparison.png`, `sim_trajectories.png`, and representative `.mp4` videos under `outputs/sim_eval/cso_benchmark/`.

### Step 6: Real XTac-UMI G1 Hardware Deployment

Run on a native Ubuntu 22.04+ host connected to the physical follower gripper and bilateral Xense tactile sensors.

**Option A — Interactive menu (recommended on the lab bench)**:

```bash
.venv/bin/python scripts/run_real_grasp.py
```

Follow the numbered menu in order: `[6]` create `configs/real_hardware.yaml` -> `[2]` read-only sensor check (inspect `preflight/sensor_check.png` for left/right finger mapping and landscape orientation) -> `[3]` dry-run inference with motor unpowered -> `[4]` closed-loop grasping trials.

**Option B — Direct subcommands**:

```bash
.venv/bin/python scripts/run_real_grasp.py init
.venv/bin/python scripts/run_real_grasp.py scan
.venv/bin/python scripts/run_real_grasp.py check
.venv/bin/python scripts/run_real_grasp.py dry -m ms_cso_cnn_gru
.venv/bin/python scripts/run_real_grasp.py run -m ms_cso_cnn_gru -p paper_cup -n 5 --record-data
.venv/bin/python scripts/run_real_grasp.py report
```

Hardware safety notes:
- Software over-force protection is enabled by default in `run_real_grasp.py` (do not pass `--no-force-guard` when first testing a new object or checkpoint).
- Always inspect `preflight/sensor_check.png` before powering the motor. `xensesdk` `Rectify` returns portrait BGR frames by default; `xense_backend.py` converts to landscape RGB automatically (`bgr_to_rgb=True`, `image_rotate="auto_ccw90"`), and `--swap-fingers` / `--image-rotate` can fix inverted mounts.
- Pressing `Ctrl-C` holds position without releasing the object; support the object before typing `o` to open.

---

## Available Policy Architectures

| `--arch` | Input Modalities | Params | Notes |
|---|---|---:|---|
| `no_tactile` | Gripper aperture only | 17,668 | Blind baseline |
| `force_gru` | 12-D bilateral force + aperture | 121,348 | Closed-loop safe with `--current-state-only` or `--history-len 1` |
| `res_force_gru` | `log1p` 12-D force + residual `base_head` | 139,016 | Cuts unseen OOD force overclose offline; `base_head` creeps at 30 Hz |
| `cnn_mlp` | Bilateral tactile images + aperture | 344,260 | Non-recurrent visuotactile baseline |
| `cnn_gru` | Bilateral tactile images + aperture | 390,084 | Primary hardware backbone with `--current-state-only --tactile-aug` |
| `res_cnn_gru` | Bilateral tactile images + residual `base_head` | 276,808 | Strongest offline cross-object model (`10.0%` unseen overclose) |
| `res_multimodal_gru` | Tactile images + `log1p` force + residual | 302,344 | Multimodal fusion; strongest in-distribution egg loss (`0.0311`) |

---

## Main Benchmark Results

Trained on `multi_stiffness` (`24,209` train / `6,488` val frames across parts, bread, and eggs) and tested zero-shot on `unseen_blocks` (`3,106` frames) and in MuJoCo closed-loop physics (30 trials per policy across block, egg, and bread):

- **Offline unseen-object generalization (`unseen_blocks`)**:
  - `res_cnn_gru` lowered post-contact overclose rate from `28.4%` (`no_tactile`) to `10.0%` (`Active MAE 0.003177`, `Sign Acc 97.4%`).
  - Within the closed-loop-safe group (`--current-state-only --trim-end-frames 10`, no blind `base_head`), `ms_cso_cnn_gru` outperformed `ms_cso_force_gru` on every unseen-block metric: `Active MAE -24.1%` (`0.006925 -> 0.005253`), `Sign Acc +8.7%` (`81.4% -> 90.1%`), and `Post-Contact Overclose -42.9%` (`0.003957 -> 0.002258`), braking ~5 frames earlier on contact.
- **MuJoCo closed-loop simulation (`XTac-UMI G1`, hard force guard disabled)**:
  - Standard `H = 4` policies slipped heavily (`33.3%–56.7%` slip rate) due to closed-loop causal confusion on past gripper positions.
  - Adding `--current-state-only --trim-end-frames 10` reduced slip to `0.0%` and raised `cso_force_gru` success from `50.0%` to `90.0%` (`100%` block, `100%` egg, `70%` bread), matching `h1_force_gru` (`90.0%`, `1.78 N` mean peak force) vs `33.3%` for blind `h1_no_tactile`.

---

## Repository Layout

```text
tactile-adaptive-grasping/
├── src/tactile_grasping/
│   ├── data/        # TacVerse loader, force segmentation, PyTorch dataset
│   ├── models/      # 7 policy architectures + current_state_only switch
│   ├── train/       # AMP trainer, GPU tactile augmentation, multi-model evaluator
│   ├── control/     # 30 Hz closed-loop controller, safety guard, Xense hardware backend
│   └── sim/         # Official XTac-UMI G1 RS00 MuJoCo multi-stiffness testbed
├── scripts/         # CLI entrypoints for steps 1–6 above
├── tests/           # 90 unit, control, mock-hardware, and physics regression tests
└── docs/            # Experiment journey, issue log, per-module design docs, archived plots
```

## Documentation

- [Experiment Journey (8-round narrative with embedded plots)](docs/experiment_journey.md)
- [Engineering Issue & Scientific Iteration Log (E-01..07 / D-01..05 / S-01..09)](docs/issue_log.md)
- [Research Plan](docs/plan.md)
- Module design notes: [1. Exploration](docs/decisions/01_module1_tacverse_exploration.md) · [2. Segmentation](docs/decisions/02_module2_grasp_segmentation.md) · [3. Dataset](docs/decisions/03_module3_tactile_dataset.md) · [4. Policy](docs/decisions/04_module4_grasp_policy.md) · [5. Training](docs/decisions/05_module5_training_and_eval.md) · [6. Cross-Object Eval](docs/decisions/06_module6_cross_object_eval.md) · [7A. MuJoCo Closed-Loop](docs/decisions/07_module7a_mujoco_closed_loop.md) · [7B. Real Hardware](docs/decisions/08_module7b_real_hardware_eval.md)
