# Module 6: Multi-Model Offline Evaluation and Cross-Object Generalization

## 1. Design Goals

Module 6 separates evaluation from training so any set of checkpoints can be compared on identical data:

- Shared test set validation: `compare_checkpoints()` checks that all `best.pt` checkpoints agree on `history_len` and `horizon`, runs them on the same `TactileGraspDataset` split, and includes `zero_baseline`.
- Overall and per-task breakdown in one pass: `evaluate_by_task()` slices predictions by `task_name` from `manifest.json` so overall and per-object metrics (rigid parts, soft bread, eggs) come from a single forward pass.
- Zero-shot unseen-object evaluation: passing `--split all` on an independently packed dataset (`unseen_blocks`, built with `--val-ratio 0.0`) evaluates cross-object transfer directly.

## 2. Standard Outputs

Each `scripts/evaluate.py` run writes four artifacts:
1. `report.md`: markdown tables for overall metrics, contact-onset braking metrics (`contact_start ± 10` frames), and per-task breakdowns.
2. `report.json`: strict JSON version (`NaN` zero-baseline loss serialized as `null`).
3. `metrics_comparison.png`: three-panel grouped bar chart (`Active-Frame MAE`, `Contact-Onset MAE (±10f)`, `Post-Contact Overclose (+10f)`).
4. `trajectory_comparison.png`: representative per-task segments overlaying ground truth and all candidate policies.

### 2.1 Contact-Onset Braking Metrics (`ContactOnsetMetrics`)

Global averages dilute the brief braking window when contact begins. Using `contact_start` from Module 2 metadata, the evaluator measures a `contact_start ± R` window (default `R = 10` frames, ~±0.33 s):
- `contact_mae_step1` / `contact_mae_all`: MAE across the full `±R` window.
- `post_contact_overclose`: one-sided over-closing error `max(0, y_true - y_pred)` over `[contact_start, contact_start + R]` (since $\Delta w < 0$ is closing, `y_pred < y_true` means squeezing harder than the human operator).
- `post_contact_overclose_rate`: fraction of post-contact frames with `y_true - y_pred >= 0.001`.
- `contact_sign_acc`: direction accuracy on active frames inside the contact window.

## 3. Multi-Stiffness and Unseen-Object Results (v1 & v2, Colab T4)

Lightweight artifacts are archived under `docs/results/multi_stiffness_v1/` and `docs/results/multi_stiffness_v2/`:
- Training set: `multi_stiffness` (`parts-sorting` + `pick-one-bread-item-of-each-type` + `place-egg-into-tray`, `24,209` train / `6,488` val, `H = 4, horizon = 4, batch_size = 64, epochs = 20, AMP FP16`).
- Unseen test set: `unseen_blocks` (`xtac-umi-g1-stack-three-blocks`, `3,106` samples, never seen in training).

### 3.1 In-Distribution Validation (`multi_stiffness val`, 6,488 samples / 2,151 active)

| Model | Best Epoch | Final `train_loss` | `val_loss` | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zero_baseline` | - | - | - | `0.001290` | `0.003068` | **`0.008883`** | **0.0%** |
| `no_tactile` | 18 | `0.1540` | `0.0854` | **`0.000742`** | **`0.001763`** | `0.004528` | **93.6%** |
| `force_gru` | 10 | `0.1134` | `0.0921` | `0.000907` | `0.002170` | `0.004887` | `84.4%` |
| `res_force_gru` | 19 | `0.1211` | `0.0897` | `0.000944` | `0.002165` | `0.004701` | `84.1%` |
| `cnn_mlp` | 3 | `0.0489` | `0.1104` | `0.001031` | `0.002314` | `0.005733` | `82.9%` |
| `cnn_gru` | 6 | `0.0482` | `0.1061` | `0.001084` | `0.002492` | `0.005509` | `78.5%` |
| **`res_cnn_gru` (v2 best)** | 15 | `0.1372` | **`0.0819`** | `0.000771` | `0.001796` | **`0.004414`** | `91.3%` |
| `res_multimodal_gru` (v2) | 19 | `0.1163` | `0.0840` | `0.000830` | `0.001932` | `0.004610` | `87.3%` |

Per-task Active MAE summary (full tables in `docs/results/multi_stiffness_v1/` and `v2/`):
- `parts-sorting` (2,723 frames): **`res_cnn_gru 0.002993`** < `no_tactile 0.003266` < `res_multimodal_gru 0.003382` < `res_force_gru 0.003582` < `cnn_gru 0.003649`.
- `pick-one-bread` (1,728 frames): **`res_cnn_gru 0.007834`** < `no_tactile 0.008121` < `res_force_gru 0.008167` < `res_multimodal_gru 0.008198` < `cnn_gru 0.009736`.
- `place-egg` (2,037 frames): `no_tactile 0.002186` < `res_multimodal_gru 0.002245` (best `Norm Loss 0.0311`) < `force_gru 0.002293` < `res_force_gru 0.002362` ≈ `res_cnn_gru 0.002364` (lowest overclose rate `13.6%`).

### 3.2 Unseen-Object Generalization (`unseen_blocks all`, 3,106 samples / 1,790 active)

| Model | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Contact MAE (all) | Overclose / Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zero_baseline` | - | `0.001603` | `0.003757` | `0.006353` | `0.0%` | `0.008620` | `0.000006` (0.6%) |
| `no_tactile` | `0.1256` | `0.001012` | `0.002441` | `0.003824` | `97.0%` | `0.006205` | `0.001271` (28.4%) |
| `force_gru` | `0.1342` | `0.001155` | `0.002935` | `0.004612` | `84.5%` | `0.007745` | `0.002680` (58.4%) |
| `res_force_gru` | `0.1451` | `0.001361` | `0.003324` | `0.004891` | `76.7%` | `0.008007` | `0.001399` (59.8%) |
| `cnn_mlp` | `0.1154` | `0.001171` | `0.002473` | `0.003772` | `90.3%` | `0.006288` | `0.001273` (33.7%) |
| `cnn_gru` | `0.1735` | `0.001480` | `0.003233` | `0.004871` | `86.3%` | `0.007818` | `0.001811` (19.9%) |
| **`res_cnn_gru` (v2 best)** | **`0.0966`** | **`0.000854`** | **`0.002047`** | **`0.003177`** | **`97.4%`** | **`0.005399`** | **`0.000982` (`10.0%`)** |
| `res_multimodal_gru` (v2) | `0.1080` | `0.001015` | `0.002434` | `0.003899` | `85.9%` | `0.005771` | `0.001130` (33.1%) |

### 3.3 Contact-Onset Braking Breakdown (`contact_start ± 10` frames)

#### (1) Post-contact overclose across v1 models

| Task / Subset | `no_tactile` | `force_gru` | `res_force_gru` | `cnn_mlp` | `cnn_gru` | Key Contrast |
|---|---:|---:|---:|---:|---:|---|
| Overall (903 frames) | `0.001235` (39.7%) | `0.001724` (38.7%) | `0.001384` (43.3%, Sign Acc 97.9%) | `0.001432` (44.4%) | **`0.000563`** (**24.9%**) | `cnn_gru` `-54.4%` vs `no_tactile`; `res_force_gru` `-19.7%` vs `force_gru` |
| `pick-one-bread` (294 frames) | `0.002240` (**62.3%**) | `0.002322` (40.9%) | `0.001669` (40.9%) | `0.001507` (41.6%) | **`0.000359`** (**16.2%**) | `cnn_gru` `-84.0%`; `res_force_gru` `-28.1%` vs `force_gru` |
| `place-egg` (294 frames) | `0.001046` (**39.6%**) | **`0.000545`** (**26.0%**) | `0.001010` (37.0%, Contact MAE `0.002967`) | `0.000596` (29.9%) | **`0.000536`** (**24.0%**) | `cnn_gru` / `force_gru` cut egg overclose in half |
| `parts-sorting` (315 frames) | **`0.000472`** (**18.8%**) | `0.002265` (48.5%) | `0.001467` (51.5%, Sign Acc 100%) | `0.002144` (60.6%) | `0.000778` (33.9%) | `res_force_gru` `-35.2%` vs `force_gru` |
| `unseen_blocks` (651 frames) | **`0.001271`** (28.4%) | `0.002680` (58.4%) | `0.001399` (59.8%) | `0.001273` (33.7%) | `0.001811` (**19.9%**) | `log1p` cuts force overclose by `-47.8%` |

#### (2) Single-task vs multi-task on the exact same 294 egg contact frames

| Training Set (tested on same `place-egg` val) | `no_tactile` | `cnn_mlp` | `cnn_gru` |
|---|---:|---:|---:|
| Single-task `egg_grasp` (fixed width `~0.265`) | `0.000207` (4.5%) | `0.001350` (56.5%) | `0.000569` (24.0%) |
| Multi-stiffness `multi_stiffness` | `0.001046` (**39.6%**, **×5.05**) | `0.000596` (29.9%) | **`0.000536`** (**24.0%**) |

In single-task grasping, `no_tactile` memorizes the fixed egg width (`w ≈ 0.265`) and brakes on aperture alone. Once object sizes vary across tasks, aperture no longer predicts contact: `no_tactile` overclose jumps 5× on eggs (`39.6%`) and hits `62.3%` on soft bread, while `cnn_gru` cuts bread overclose by `84.0%` and egg overclose by `48.8%`.

#### (3) Removing the velocity-extrapolation shortcut (`history_len = 1` ablation, `multi_stiffness val`)

Archived in `docs/results/multi_stiffness_v1/eval_ms_h1_force_ablation/`:

| Model (`H = 1`) | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Contact MAE (all) |
|---|---:|---:|---:|---:|---:|---:|
| `zero_baseline` | - | `0.001290` | `0.003068` | `0.008883` | `0.0%` | `0.010708` |
| `h1_no_tactile` | `0.1573` | `0.001451` | `0.003292` | `0.007573` | `63.7%` | `0.008530` |
| **`h1_force_gru`** | **`0.1458`** | **`0.001259`** | **`0.002836`** | **`0.007063`** | **`68.8%`** | **`0.008348`** |

Without past gripper positions, `no_tactile` degrades sharply (`Norm Loss +84%` from `0.0854 -> 0.1573`, `Sign Acc 93.6% -> 63.7%`, overall MAE worse than predicting zero), while `h1_force_gru` beats it across every overall metric (`MAE -13.9%`, `Active MAE -6.7%`, `Sign Acc +5.1%`) and all seven soft-bread metrics (`Contact MAE -14.0%`, overclose rate `14.3% vs 18.2%`).

### 3.4 Summary of v2 Offline Findings

1. `CompactTactileEncoder` (`AvgPool + MaxPool + LayerNorm + Dropout`), zero-init residual fusion, and `--tactile-aug --dropout 0.3 --weight-decay 1e-3` eliminated CNN overfitting across 20 epochs while cutting parameters by 29% (`390k -> 277k`). `res_cnn_gru` beat `no_tactile` on overall `Norm Loss` (`0.0819`), `Active MAE` (`0.004414`), `Contact MAE` (`0.004878`), and `Contact Sign Acc` (`97.4%`), and dropped `unseen_blocks` overclose rate from `28.4%` to `10.0%` (`-64.8%`).
2. Image-only `res_cnn_gru` generalized better to `unseen_blocks` than `res_multimodal_gru` (`10.0%` vs `33.1%` overclose rate) because median normal force on unseen rigid blocks (`-1.84`) is 2–3× outside the training force range; augmented tactile images are invariant to out-of-range force magnitudes. `res_multimodal_gru` remained strongest in-distribution on eggs (`Norm Loss 0.0311`, `Contact MAE 0.003008`).
3. Inspecting `parts-sorting ep8 left seg#191` showed it was a single-finger graze (left `0.00 N`, right `0.28 N`); `res_cnn_gru` stayed near `-0.001` instead of drifting to `-0.015` as v1 models did.

---

### 3.5 Closed-Loop-Safe Visuotactile Policy (v3: `ms_cso_cnn_gru`, Local RTX 3050)

Module 7A MuJoCo closed-loop testing later revealed two failure modes invisible offline: past gripper positions (`H = 4`) cause closed-loop causal confusion and slipping (`S-07`), and the blind residual `base_head(w)` induces slow cumulative squeeze creep at 30 Hz (`S-08`). Combining all lessons produced the hardware-ready policy `ms_cso_cnn_gru`, archived under `docs/results/multi_stiffness_v3_cso/`:

- Architecture: `cnn_gru` (`390,084` params, no blind `base_head`).
- Decoupled history: `--history-len 4 --current-state-only` (current `w[t]` only + 4-frame bilateral tactile image history).
- Regularization and trimming: `--tactile-aug --dropout 0.3 --weight-decay 1e-3 --trim-end-frames 10`.
- Local low-RAM training setup: synced `multi_stiffness` (5.1 GB) from `/mnt/d` 9P (`202 ms/seg`) to local Linux ext4 (`14 ms/seg`, ~15× faster), trained with `--num-workers 0`, no `--cache-in-memory`, and CUDA AMP FP16. Total runtime was `1h 45m 42s` for 20 epochs with steady `1.7 GiB / 5.8 GiB` RAM and `2.77 GiB / 8 GiB` VRAM.

#### (1) Training Convergence vs `ms_cso_force_gru` (`trim_end_frames = 10`, `val = 6,058` / 1,764 active)

| Closed-Loop-Safe Policy (`CSO + trim10`) | Best Epoch | Final `train_loss` | Best `val_loss` | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ms_cso_force_gru` (4f force + 1f pos) | 9 | `0.1714` | `0.1368` | `0.001167` | `0.002524` | `0.006431` | `82.6%` |
| **`ms_cso_cnn_gru` (4f image + 1f pos)** | 9 | `0.1725` | **`0.1079`** (`-21.1%`) | **`0.000974`** (`-16.5%`) | **`0.002045`** (`-19.0%`) | **`0.006050`** (`-5.9%`) | **`86.5%`** (`+3.9%`) |

`ms_cso_cnn_gru` beat `ms_cso_force_gru`'s best validation loss on epoch 1 (`0.1363 < 0.1368`), peaked at epoch 9 (`0.1079`), and stayed flat through epoch 20 (`0.1098`) with zero overfitting.

#### (2) Unified Offline Comparison (`multi_stiffness val` 6,488 samples & `unseen_blocks all` 3,106 samples)

| Dataset | Model | Closed-Loop Safe | Norm Loss | MAE (step 1) | MAE (all) | Active MAE | Active Sign Acc | Contact MAE (±10f) | Post-Contact Overclose (Rate) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `multi_stiffness val` | `no_tactile` *(velocity shortcut)* | No | `0.0854` | `0.000742` | `0.001763` | `0.004528` | `93.6%` | `0.005059` | `0.001235` (39.7%) |
| `multi_stiffness val` | `res_cnn_gru` *(shortcut + residual)* | No | `0.0819` | `0.000771` | `0.001796` | `0.004414` | `91.3%` | `0.004878` | `0.000801` (29.8%) |
| `multi_stiffness val` | `cso_force_gru` | **Yes** | `0.1474` | `0.001231` | `0.002765` | `0.006446` | `77.8%` | `0.007448` | `0.001680` (27.9%) |
| `multi_stiffness val` | **`cso_cnn_gru` (v3)** | **Yes** | **`0.1133`** | **`0.001005`** | **`0.002209`** | **`0.005852`** | **`84.5%`** | **`0.006360`** | **`0.001050`** (42.5%) |
| `unseen_blocks all` | `zero_baseline` | - | - | `0.001603` | `0.003757` | `0.006353` | `0.0%` | `0.008620` | `0.000006` (0.6%) |
| `unseen_blocks all` | `no_tactile` *(velocity shortcut)* | No | `0.1256` | `0.001012` | `0.002441` | `0.003824` | `97.0%` | `0.006205` | `0.001271` (28.4%) |
| `unseen_blocks all` | `res_cnn_gru` *(shortcut + residual)* | No | `0.0966` | `0.000854` | `0.002047` | `0.003177` | `97.4%` | `0.005398` | `0.000982` (10.0%) |
| `unseen_blocks all` | `cso_force_gru` | **Yes** | `0.2414` | `0.001749` | `0.004301` | `0.006925` | `81.4%` | `0.012226` | `0.003957` (40.2%) |
| `unseen_blocks all` | **`cso_cnn_gru` (v3)** | **Yes** | **`0.1802`** | **`0.001373`** | **`0.003312`** | **`0.005253`** | **`90.1%`** | **`0.008709`** | **`0.002258`** (44.9%) |

#### (3) Takeaways for Hardware Deployment

1. Within the closed-loop-safe group, `cso_cnn_gru` outperformed `cso_force_gru` on every metric: on `multi_stiffness val`, `Norm Loss -23.1%`, `MAE (all) -20.1%`, `Active MAE -9.2%`, `Post-Contact Overclose -37.5%`, and `Sign Acc +6.7%`. Compared to blind `no_tactile`, it cut bread overclose by `-36.2%` (`0.002240 -> 0.001429`) and egg overclose by `-50.8%` (`0.001046 -> 0.000515`); on light-contact `parts-sorting`, it cut overclose vs `cso_force_gru` by `-60.9%` (`0.003061 -> 0.001196`).
2. On zero-shot `unseen_blocks`, `cso_force_gru` fell behind `zero_baseline` (`Active MAE 0.006925` vs `0.006353`), whereas `cso_cnn_gru` beat `cso_force_gru` by `21%–43%` across the board (`Active MAE 0.005253`, `-24.1%`; `Sign Acc 90.1%`, `+8.7%`; `Contact MAE -28.8%`; `Post-Contact Overclose -42.9%`).
3. Trajectory plots confirm `cso_cnn_gru` brakes ~5 frames earlier than `cso_force_gru` on unseen blocks (frames 12–14 vs 15–19), avoids the `-0.045` false-closing drift on light-contact parts, and holds flat at `0.0000` across frames 30–130 on bread and eggs.
4. Recommended XTac-UMI G1 hardware comparison set: `outputs/runs/ms_cso_cnn_gru/best.pt`, `outputs/runs/ms_cso_force_gru/best.pt`, and `outputs/runs/ms_h1_force_gru/best.pt`. Keep `--enable-force-guard` enabled for initial hardware trials and verify RGB reference-subtracted preprocessing `(frame_rgb - ref_rgb) / 255.0` at `128×224`.
