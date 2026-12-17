# tactile-adaptive-grasping

Behavior-cloning adaptive grasping policies for the **Xense XTac-UMI G1** two-finger gripper, trained on **TacVerse** human demonstrations and evaluated across offline cross-object generalization, MuJoCo closed-loop physics simulation, and real-hardware deployment.

## Overview

Grasping objects with different stiffness levels requires stopping quickly on fragile or soft contact without slipping on heavier rigid items. This repository implements the full software stack:

- **Data pipeline (`data/`)**: Reads LeRobot v3 / TacVerse parquet records and multi-episode MP4 videos with timestamp-aligned frame extraction, unloaded reference-frame verification, and automatic grasp-segment extraction.
- **Policy models (`models/`)**: Supports blind baseline (`no_tactile`), 12-D bilateral force GRU (`force_gru`, `res_force_gru`), visuotactile CNN policies (`cnn_mlp`, `cnn_gru`, `res_cnn_gru`), and multimodal fusion (`res_multimodal_gru`).
- **Training & evaluation (`train/`)**: CUDA AMP training with temporally consistent GPU tactile augmentation (`--tactile-aug`), decoupled history (`--current-state-only`) to prevent closed-loop causal confusion, contact-onset overclose metrics (`contact_start ± 10` frames), and multi-model trajectory plots.
- **Closed-loop control & MuJoCo sim (`control/`, `sim/`)**: Shared 30 Hz controller with action chunking / temporal ensembling, safety guardrails, an official `XTac-UMI G1 RS00` MuJoCo multi-stiffness testbed, and a real-hardware backend (`xense_backend.py`).

## Main Results

Models are trained on three stiffness-diverse TacVerse tasks (`parts-sorting`, `pick-one-bread-item-of-each-type`, `place-egg-into-tray`) and tested zero-shot on unseen rigid blocks (`stack-three-blocks`) as well as in MuJoCo closed-loop grasping:

- **Offline cross-object generalization (`unseen_blocks`, 3,106 samples)**:
  - `res_cnn_gru` reduces post-contact overclose rate from `28.4%` (`no_tactile`) down to `10.0%` (`Active MAE 0.003177`, `Sign Acc 97.4%`).
- **Closed-loop simulation (`XTac-UMI G1` MuJoCo, 30 zero-shot trials per policy across block / egg / bread)**:
  - Standard `H=4` policies suffer from closed-loop causal confusion (`33.3%–56.7%` slip rate).
  - Masking past gripper positions while keeping 4-frame tactile history (`--current-state-only` + `--trim-end-frames 10`) drops slip rate to `0.0%` and raises `cso_force_gru` success from `50.0%` to `90.0%` (`100%` block, `100%` egg, `70%` bread), matching `h1_force_gru` (`90.0%`, `1.78 N` mean peak force) vs `33.3%` for `h1_no_tactile`.
- **Closed-loop-safe visuotactile policy (`ms_cso_cnn_gru`)**:
  - Trained without the blind residual `base_head` (which caused slow cumulative squeeze creep at 30 Hz) and with `--current-state-only --tactile-aug --trim-end-frames 10`, `ms_cso_cnn_gru` outperforms `ms_cso_force_gru` across every metric on `unseen_blocks`: `Active MAE -24.1%` (`0.006925 → 0.005253`), `Sign Acc +8.7%` (`81.4% → 90.1%`), `Post-Contact Overclose -42.9%` (`0.003957 → 0.002258`), braking roughly 5 frames earlier on contact.

## Repository Layout

```text
tactile-adaptive-grasping/
├── src/tactile_grasping/
│   ├── data/        # TacVerse loader, grasp segmentation, PyTorch dataset
│   ├── models/      # Policy networks (no_tactile, force/CNN/multimodal GRU, CSO)
│   ├── train/       # Training loop, GPU tactile augmentation, offline evaluator
│   ├── control/     # 30 Hz closed-loop controller, safety guard, Xense backend
│   └── sim/         # Official XTac-UMI G1 RS00 MuJoCo multi-stiffness env
├── scripts/         # CLI entrypoints for packing, training, eval, sim, and hardware
├── tests/           # Unit and physics regression tests
└── docs/            # Experiment journey, issue log, per-module design docs, plots
```

## Quick Start

### 1. Install dependencies (Python >= 3.12)

```bash
# Core training and evaluation dependencies
uv sync

# Optional: MuJoCo and official XTac-UMI G1 URDF/MJCF assets
uv sync --extra sim

# Run test suite
.venv/bin/pytest -q
```

### 2. Build processed multi-stiffness dataset

```bash
.venv/bin/python scripts/build_dataset.py \
  --dataset-dir /path/to/xtac-umi-g1-parts-sorting \
  --dataset-dir /path/to/xtac-umi-g1-pick-one-bread-item-of-each-type \
  --dataset-dir /path/to/xtac-umi-g1-place-egg-into-tray \
  --output-dir data/multi_stiffness
```

### 3. Train the closed-loop-safe visuotactile policy (`ms_cso_cnn_gru`)

```bash
.venv/bin/python scripts/train.py \
  --processed-dir data/multi_stiffness \
  --output-dir outputs/runs/ms_cso_cnn_gru \
  --arch cnn_gru \
  --history-len 4 \
  --current-state-only \
  --tactile-aug \
  --trim-end-frames 10 \
  --dropout 0.3 \
  --weight-decay 1e-3 \
  --epochs 20 \
  --batch-size 64
```

### 4. Run offline cross-object evaluation

```bash
.venv/bin/python scripts/evaluate.py \
  --processed-dir data/unseen_blocks \
  --split all \
  --output-dir outputs/eval/unseen_comparison \
  --checkpoint cso_force_gru=outputs/runs/ms_cso_force_gru/best.pt \
  --checkpoint cso_cnn_gru=outputs/runs/ms_cso_cnn_gru/best.pt
```

### 5. Run MuJoCo closed-loop benchmark

```bash
.venv/bin/python scripts/run_sim_eval.py \
  --gripper-model xtac_umi_g1 \
  --trials 10 \
  --checkpoint cso_force_gru=outputs/runs/ms_cso_force_gru/best.pt
```

For real XTac-UMI G1 hardware deployment, see [scripts/run_real_grasp.py](scripts/run_real_grasp.py) and [docs/decisions/08_module7b_real_hardware_eval.md](docs/decisions/08_module7b_real_hardware_eval.md) (enable `--enable-force-guard` for initial tests).

## Documentation

- [Experiment Journey (8-round narrative with plots)](docs/experiment_journey.md)
- [Issue & Iteration Log (E-01..07 / D-01..05 / S-01..09)](docs/issue_log.md)
- [Research Plan](docs/plan.md)
- Module design decisions: [Exploration](docs/decisions/01_module1_tacverse_exploration.md) · [Segmentation](docs/decisions/02_module2_grasp_segmentation.md) · [Dataset](docs/decisions/03_module3_tactile_dataset.md) · [Policy](docs/decisions/04_module4_grasp_policy.md) · [Training](docs/decisions/05_module5_training_and_eval.md) · [Cross-Object Eval](docs/decisions/06_module6_cross_object_eval.md) · [MuJoCo Closed-Loop](docs/decisions/07_module7a_mujoco_closed_loop.md) · [Real Hardware](docs/decisions/08_module7b_real_hardware_eval.md)
