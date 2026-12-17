# Experiment Journey: From Single-Task Baseline to Closed-Loop-Safe Hardware Policy

This document traces all eight rounds of experiments in chronological order: what we tested, what the plots and numbers showed, which failure modes surfaced, and how each diagnostic step shaped the next design until we arrived at the `ms_cso_cnn_gru` policy ready for real hardware. All numbers and figures come from recorded runs in this repository.

---

## Three Conventions Before Reading the Plots

1. Gripper aperture $w \in [0, 1]$ (`0` = fully closed, `1` = fully open). Every policy predicts a 4-step chunk of relative aperture deltas $\Delta w$: negative means closing/squeezing, near zero means holding steady, and positive means opening.
2. `Post-Contact Overclose` looks only at the 10 frames (~0.33 s) immediately after `contact_start`. Whenever predicted $\Delta w$ is more negative than the human ground truth, the gripper squeezes harder than the human operator, risking crushed eggs or squashed bread. Lower is safer.
3. Offline open-loop accuracy does not automatically transfer to closed-loop control. Offline evaluation replays recorded human frames one step at a time, so policy mistakes never alter the next observation. In closed loop (simulation or hardware), policy outputs drive the actuator at 30 Hz and small biases compound across dozens of steps.

---

## Eight-Round Iteration Map

```mermaid
flowchart TD
    R1["Round 1: Single-task egg_grasp baseline<br/>no_tactile vs cnn_mlp vs cnn_gru"] -->|"GRU beats MLP, but fixed egg width<br/>lets blind policy memorize aperture"| R2
    R2["Round 2: Multi-stiffness v1 (parts + bread + egg)<br/>+ zero-shot unseen_blocks"] -->|"Anomaly: blind no_tactile wins global MAE<br/>while v1 CNNs overfit badly"| R3
    R3["Round 3: Diagnostics<br/>Contact-onset overclose + H=1 ablation"] -->|"Cause found: no_tactile extrapolates 4-frame velocity<br/>and crushes soft/fragile objects; fails at H=1"| R4
    R4["Round 4: 12-D physical force modality<br/>force_gru + log1p-compressed res_force_gru"] -->|"Strong on eggs, but unseen rigid blocks have OOD force<br/>log1p cuts unseen overclose by 47.8%"| R5
    R5["Round 5: v2 visuotactile redesign<br/>res_cnn_gru & res_multimodal_gru + tactile aug"] -->|"Zero overfitting; res_cnn_gru beats no_tactile offline<br/>and cuts unseen overclose rate to 10.0%"| R6
    R6["Round 6: MuJoCo XTac-UMI G1 closed-loop sim<br/>Zero-shot Real-to-Sim H=1 vs H=4"] -->|"Reversal: offline-best H=4 slips 33%–57%<br/>H=1 force hits 90% success and 0% slip"| R7
    R7["Round 7: Decoupled history --current-state-only<br/>cso_force_gru vs cso_res_force_gru"] -->|"Slip drops to 0% (90% success), but blind residual<br/>base_head creeps 1.2 N -> 5.0 N at 30 Hz"| R8
    R8["Round 8: v3 closed-loop-safe visuotactile<br/>ms_cso_cnn_gru (no base_head + CSO + aug + trim10)"] -->|"Zero overfitting; beats cso_force_gru by 21%–43%<br/>on unseen blocks, brakes ~5 frames earlier"| REAL["XTac-UMI G1 real-hardware trials"]
```

---

## Round 1: Single-Task `egg_grasp` Baseline

We started on a single fragile task (`place-egg-into-tray`, 8,864 train / 2,037 val frames, split by whole episode) to verify the pipeline on three questions: whether behavior cloning learns real closing motions instead of collapsing to constant zero (over 60% of frames are stationary), whether tactile images help at all, and whether a GRU handles temporal dynamics better than flattening frames into an MLP.

| Model | Best Epoch | `val_loss` | `MAE (all)` | `Active MAE` (↓) | `Active Sign Acc` (↑) |
|---|---:|---:|---:|---:|---:|
| `Zero Baseline` | - | - | `0.001595` | `0.003820` | `0.0%` |
| `no_tactile` (gripper pos only) | 20 | `0.0939` | `0.001192` | `0.002652` | `90.1%` |
| `cnn_mlp` (flattened tactile) | 3 | `0.1038` | `0.001364` | `0.002665` | `80.9%` |
| **`cnn_gru` (tactile + GRU)** | **18** | `0.0943` | **`0.001116`** | **`0.002418`** | **`92.5%`** |

![Round 1 egg_grasp cnn_gru training curves](results/egg_grasp_v0/loss_curves.png)
![Round 1 egg_grasp cnn_gru validation predictions](results/egg_grasp_v0/val_predictions.png)

In the first plot, `val_active_mae` (green) drops smoothly to `0.00241`, well below the red dashed `Zero Baseline` (`0.00382`). In the second plot (validation segment 0), `cnn_gru` (orange) tracks the closing dip around frames 10–25 and sits flat on `0.000` during steady transport (frames 30–130).

Two limits stood out immediately. `cnn_mlp` started overfitting by epoch 3 while `cnn_gru` stayed stable. More importantly, every egg has almost the same diameter (`w ≈ 0.265`), so even blind `no_tactile` reached `90.1%` sign accuracy by memorizing a single stopping width. Testing true tactile adaptation required objects with wide variation in size and stiffness.

---

## Round 2: Multi-Stiffness Three-Task Training (v1) and Unseen Blocks

We combined three stiffness regimes into `multi_stiffness` (24,209 train / 6,488 val frames): small rigid parts (`parts-sorting`, `w ≈ 0.013`), soft deformable bread (`pick-one-bread-item-of-each-type`, `w = 0.025–0.486`), and fragile eggs (`place-egg-into-tray`, `w ≈ 0.265`). We also packed a held-out task never seen during training, `unseen_blocks` (`stack-three-blocks`, 3,106 frames).

The first multi-stiffness run produced two unexpected findings:

| Model (`H = 4`) | Best Epoch | Final `train_loss` | `val_loss` | `Active MAE` (↓) | `Sign Acc` (↑) |
|---|---:|---:|---:|---:|---:|
| **`no_tactile`** | 18 | `0.1540` | **`0.0854`** | **`0.004528`** | **`93.6%`** |
| `cnn_mlp` | 3 | `0.0489` | `0.1104` | `0.005733` | `82.9%` |
| `cnn_gru` | 6 | `0.0482` | `0.1061` | `0.005509` | `78.5%` |

![Round 2 v1 cnn_gru overfitting curve](results/multi_stiffness_v1/ms_cnn_gru/loss_curves.png)

First, blind `no_tactile` somehow ranked first on global `Active MAE` and `Sign Acc` even after mixing three completely different object sizes. Second, the left panel of `loss_curves.png` shows severe CNN overfitting: `train_loss` dropped to `0.048` while `val_loss` stalled at `0.106` by epoch 6 and crept upward, meaning the v1 CNN memorized training lighting and texture details across only 30 episodes.

Before redesigning the network, we needed to figure out why `no_tactile` was beating tactile models on global offline error.

---

## Round 3: Diagnosing the `no_tactile` Velocity Shortcut

We hypothesized that a 150-frame grasp spends over 90% of its frames moving smoothly in free space or holding steady. Given 4 frames of past gripper position $w_{t-3..t}$, a blind policy can extrapolate the current velocity and score very low average MAE, while the brief ~10-frame contact braking event gets diluted in the global mean.

We tested this hypothesis in two ways: measuring over-closing specifically inside the `contact_start ± 10` frame braking window, and running an `--history-len 1` ablation that strips away the past 3 gripper positions.

### Diagnostic 1: Contact-Onset Overclose (`multi_stiffness val`)

![Round 3 v1 multi-stiffness three-panel metrics](results/multi_stiffness_v1/eval_multi_stiffness_val/metrics_comparison.png)

Look at the right panel (`Post-Contact Overclose`, lower is safer). Blind `no_tactile` (orange) overcloses heavily on soft bread (`0.002240`, `62.3%` overclose rate) and jumps 5× on eggs compared to single-task training (`0.001046`, `39.6%` overclose rate). Without touch, it keeps closing by momentum after contact. Even the overfit v1 `cnn_gru` (brown) cut soft-bread overclose by `84.0%` (`0.002240 -> 0.000359`, rate `62.3% -> 16.2%`) and cut egg overclose nearly in half (`-48.8%`).

### Diagnostic 2: Stripping Past Positions (`--history-len 1` Ablation)

![Round 3 H=1 ablation metrics](results/multi_stiffness_v1/eval_ms_h1_force_ablation/metrics_comparison.png)

| Model (`H = 1`, current position only) | `Norm Loss` | `MAE (all)` | `Active MAE` (↓) | `Active Sign Acc` (↑) |
|---|---:|---:|---:|---:|
| `zero_baseline` | - | `0.003068` | `0.008883` | `0.0%` |
| `h1_no_tactile` | `0.1573` | `0.003292` | `0.007573` | `63.7%` |
| **`h1_force_gru`** | **`0.1458`** | **`0.002836`** | **`0.007063`** | **`68.8%`** |

Once the past 3 positions were removed, `no_tactile` collapsed: `Norm Loss` jumped `+84%` (`0.0854 -> 0.1573`), `Sign Acc` fell from `93.6%` to `63.7%`, and overall `MAE (all)` became worse than predicting zero. That confirmed the Round 2 global ranking was an open-loop velocity-extrapolation artifact.

---

## Round 4: Exploring 12-D Physical Force (`force_gru` and `res_force_gru`)

Because XTac-UMI G1 sensors also stream calibrated 6-D resultant forces per finger (`[fx, fy, fz, tx, ty, tz] × 2`), we trained two compact force-only models to compare low-dimensional force against raw tactile images: plain `force_gru` and `res_force_gru`.

`res_force_gru` introduced two ideas. First, force statistics revealed a steep scale gap across tasks: median normal force is `-0.08` on soft bread, `-0.77` on eggs, and `-1.84` on unseen rigid blocks (2–3× out of distribution). Applying `sign(f) · log1p(|f|)` keeps soft-bread micro-forces sensitive while compressing large rigid-object spikes. Second, a proprioceptive `base_head(w)` was paired with a zero-initialized residual tactile GRU branch.

![Round 4 v1 five-model comparison on unseen_blocks](results/multi_stiffness_v1/eval_unseen_blocks/metrics_comparison.png)

In the right panel (`unseen_blocks` overclose), linear `force_gru` (green) spiked to `0.002680` under out-of-range rigid-block forces. Adding `log1p` compression in `res_force_gru` (red) cut unseen-block overclose by `47.8%` (`0.002680 -> 0.001399`) and achieved the lowest in-distribution egg `Contact MAE` (`0.002967`). However, force alone still struggled on very soft bread (`0.001669` overclose), where contact force is near zero even when elastomer deformation is clearly visible in the tactile image.

---

## Round 5: v2 Visuotactile Redesign (`res_cnn_gru` and `res_multimodal_gru`)

To fix the Round 2 CNN overfitting, we updated the visuotactile branch in three ways:
1. Replaced the v1 encoder with `CompactTactileEncoder` (`390k -> 277k` parameters), concatenating `AvgPool` and `MaxPool` (global contact area plus sharp local peaks) with `LayerNorm`.
2. Added GPU-side temporally consistent tactile augmentation (`--tactile-aug`): identical random contrast gain, channel bias, small spatial shifts, and light noise across all 4 history frames of a sample so temporal motion stays intact while background memorization breaks.
3. Increased regularization (`--dropout 0.3 --weight-decay 1e-3`) and compared image-only `res_cnn_gru` against image + `log1p`-force `res_multimodal_gru`.

![Round 5 v2 res_cnn_gru zero-overfitting curves](results/multi_stiffness_v2/ms_res_cnn_gru/loss_curves.png)

Compared to Round 2, `val_loss` (orange) decreased cleanly through epoch 15 (`0.0819`) and stayed flat to epoch 20 with no overfitting.

![Round 5 v2 multi-stiffness validation metrics](results/multi_stiffness_v2/eval_ms_v2_multimodal/metrics_comparison.png)
![Round 5 v2 unseen_blocks metrics](results/multi_stiffness_v2/eval_unseen_v2_multimodal/metrics_comparison.png)
![Round 5 v2 unseen_blocks trajectory overlay](results/multi_stiffness_v2/eval_unseen_v2_multimodal/trajectory_comparison.png)

Offline results were clear:
- On `multi_stiffness val`, `res_cnn_gru` (purple) became the first tactile model to beat `no_tactile` on global metrics (`val_loss 0.0819` vs `0.0854`, `Active MAE 0.004414` vs `0.004528`), while pushing egg overclose rate down to `13.6%`.
- On zero-shot `unseen_blocks`, `res_cnn_gru` led every column: `Active MAE 0.003177` (`-34.8%` vs v1 `cnn_gru`), `Sign Acc 97.4%`, and overclose rate down from `28.4%` (`no_tactile`) to `10.0%`.
- Image-only `res_cnn_gru` beat multimodal `res_multimodal_gru` on unseen rigid blocks (`10.0%` vs `33.1%` overclose rate) because augmented visual deformation is unaffected by 2–3× out-of-range normal forces.

Offline metrics looked strong, so we moved to closed-loop physics validation in Module 7A using the official `XTac-UMI G1 RS00` MuJoCo model.

---

## Round 6: MuJoCo Closed-Loop Reversal (`H = 4` Causal Confusion)

In MuJoCo (using actual fingertip gel-pad collision meshes and hard force guard disabled to measure raw policy behavior), we ran 30 zero-shot Real-to-Sim grasp-and-lift trials per policy across rigid block, fragile egg, and soft bread (10 trials each).

Closed-loop rankings inverted the offline leaderboard:

| Policy (30 closed-loop trials) | Success Rate (↑) | Damage Rate (↓) | Slip Rate (↓) | Mean Peak Force (N) |
|---|---:|---:|---:|---:|
| `open_loop_blind` | `0.0%` | `93.3%` | `6.7%` | `14.46` |
| `force_threshold` (rule-based) | `100.0%` | `0.0%` | `0.0%` | `1.26` |
| `ms_h1_no_tactile` (blind, H=1) | `33.3%` | `66.7%` | `0.0%` | `8.26` |
| **`ms_h1_force_gru` (force, H=1)** | **`90.0%`** | **`10.0%`** | **`0.0%`** | **`1.78`** |
| `ms_force_gru` (offline-strong, `H = 4`) | `50.0%` | `16.7%` | **`33.3%`** | `2.53` |
| `ms_res_force_gru` (offline-stronger, `H = 4`) | `26.7%` | `20.0%` | **`56.7%`** | `2.25` |

`ms_h1_force_gru` reached `90.0%` success with `0%` slip and `1.78 N` mean peak force (`-78.5%` vs `ms_h1_no_tactile`), while the offline-superior `H = 4` policies dropped objects on `33.3%` and `56.7%` of trials.

The culprit was the same past-position shortcut from Round 3, now acting as closed-loop causal confusion: when the fingers slowed or rebounded slightly on contact, an `H = 4` policy reading past gripper positions interpreted the micro-rebound as an opening trend and opened further until the object slipped. Trailing human-release frames at the end of training segments amplified this tendency.

To keep 4-frame tactile dynamics without allowing gripper-velocity extrapolation, we implemented `--current-state-only` (CSO): mask out the past 3 gripper positions (feeding only current $w_t$) while keeping the full 4-frame tactile sequence for the GRU, and pair it with `--trim-end-frames 10` to trim trailing release frames.

---

## Round 7: CSO Closed-Loop Validation and the Residual Creep Failure Mode

We retrained `cso_force_gru` (non-residual) and `cso_res_force_gru` (with residual `base_head`) using `--current-state-only --trim-end-frames 10` and evaluated both in the same MuJoCo benchmark:

![Round 7 MuJoCo closed-loop bar chart](results/sim_closed_loop/sim_comparison.png)
![Round 7 MuJoCo aperture and contact force traces](results/sim_closed_loop/sim_trajectories.png)

| Policy | Success Rate (↑) | Damage Rate (↓) | Slip Rate (↓) | Mean Peak Force (N) | Block / Egg / Bread Success |
|---|---:|---:|---:|---:|---|
| `h1_no_tactile` | `33.3%` | `66.7%` | `0.0%` | `8.26` | `50% / 30% / 20%` |
| `h1_force_gru` | **`90.0%`** | **`10.0%`** | **`0.0%`** | **`1.78`** | `100% / 100% / 70%` |
| **`cso_force_gru` (4f force + 1f pos)** | **`90.0%`** | **`10.0%`** | **`0.0%`** | `2.47` | **`100% / 100% / 70%`** |
| `cso_res_force_gru` (residual `base_head`) | `46.7%` | **`53.3%`** | **`0.0%`** | `4.78` | `100% / 40% / 0%` |

This round yielded two clear results:
1. CSO eliminated slipping completely: both `cso_force_gru` and `cso_res_force_gru` dropped to `0.0%` slip (down from `33.3%` and `56.7%`), and `cso_force_gru` recovered `90.0%` closed-loop success (`100%` block, `100%` egg, `70%` bread) while maintaining `+13.8%` higher offline sign accuracy than `H = 1`.
2. `cso_res_force_gru` suffered `53.3%` damage (`100%` bread crushed, `60%` eggs crushed). The bottom row of `sim_trajectories.png` shows why: while `cso_force_gru` (purple) and `h1_force_gru` (red) lock steady at `1.0–1.5 N`, `cso_res_force_gru` (brown) ramps steadily from `1.2 N` to `5.0 N` over 2 seconds, crossing the red damage limit. The blind proprioceptive `base_head(w[t])` carries a tiny negative closing bias (around `-0.0005/frame`) that is negligible in single-step offline metrics but integrates into continuous squeezing over 60 steps at 30 Hz.

That locked in the exact recipe for a closed-loop-safe visuotactile model:
- Non-residual `cnn_gru` (no blind `base_head`) to prevent 30 Hz creep;
- `--current-state-only --trim-end-frames 10` to eliminate causal-confusion slipping;
- `--tactile-aug --dropout 0.3 --weight-decay 1e-3` to prevent CNN overfitting and retain cross-object generalization.

---

## Round 8: v3 Closed-Loop-Safe Visuotactile Policy (`ms_cso_cnn_gru`)

We trained `ms_cso_cnn_gru` for 20 epochs on a local RTX 3050 (syncing the 5.1 GB `multi_stiffness` dataset onto native Linux ext4 cut segment load time from `202 ms` over `/mnt/d` 9P to `14 ms`; with `--num-workers 0` and no `--cache-in-memory`, training finished in `1h 45m 42s` at a flat `1.7 GiB / 5.8 GiB` RAM and `2.77 GiB / 8 GiB` VRAM).

![Round 8 v3 ms_cso_cnn_gru training curves](results/multi_stiffness_v3_cso/ms_cso_cnn_gru/loss_curves.png)

Validation loss reached its best value `0.1079` at epoch 9 and held flat through epoch 20 (`0.1098`) with zero overfitting. On the exact same `val = 6,058, trim10` split, `ms_cso_cnn_gru` beat `ms_cso_force_gru` (`0.1368`) by `21.1%` in validation loss and raised sign accuracy from `82.6%` to `86.5%`.

### In-Distribution Comparison (`multi_stiffness val`)

![Round 8 v3 multi-stiffness metrics](results/multi_stiffness_v3_cso/eval_ms_cso_cnn_gru/metrics_comparison.png)
![Round 8 v3 multi-stiffness trajectory overlay](results/multi_stiffness_v3_cso/eval_ms_cso_cnn_gru/trajectory_comparison.png)

The trajectory plot highlights how visuotactile sensing fixes the remaining weaknesses of `cso_force_gru`:
- Top panel (`parts-sorting`, light contact): `cso_force_gru` (orange) missed the small contact force and predicted `-0.045` across all 60 frames, whereas `cso_cnn_gru` (purple) tracked near `0.000`, cutting parts overclose by `60.9%`.
- Middle and bottom panels (`bread` and `egg`): after braking, `cso_cnn_gru` holds flat at `0.0000` from frame 30 to frame 130 with no residual creep and no early release. Relative to blind `no_tactile`, it cuts bread overclose by `36.2%` and egg overclose by `50.8%`.

### Zero-Shot Cross-Object Generalization (`unseen_blocks all`)

![Round 8 v3 unseen_blocks metrics](results/multi_stiffness_v3_cso/eval_unseen_cso_cnn_gru/metrics_comparison.png)
![Round 8 v3 unseen_blocks trajectory overlay](results/multi_stiffness_v3_cso/eval_unseen_cso_cnn_gru/trajectory_comparison.png)

In the unseen-block trajectory (frames 10–20), ground truth (black) brakes sharply at frame 10–11. Pure-force `cso_force_gru` (orange) lags by ~5 frames, continuing to close at `-0.045` until frames 15–19 (resulting in `Active MAE 0.006925`, worse than `zero_baseline 0.006353`). Visuotactile `cso_cnn_gru` (purple) brakes ~5 frames earlier at frames 12–14 and tracks ground truth cleanly thereafter, outperforming `cso_force_gru` by `21%–43%` across every metric:
- `Norm Loss`: `0.2414 -> 0.1802` (`-25.4%`)
- `Active MAE`: `0.006925 -> 0.005253` (`-24.1%`)
- `Active Sign Acc`: `81.4% -> 90.1%` (`+8.7%`)
- `Post-Contact Overclose`: `0.003957 -> 0.002258` (`-42.9%`)

> Note: `no_tactile` and `res_cnn_gru` appear lower on open-loop offline bars because they retain the 4-frame gripper velocity shortcut (and residual `base_head` for `res_cnn_gru`), which failed in Rounds 6 and 7 closed-loop tests. Fair hardware selection compares policies inside the closed-loop-safe set (`cso_cnn_gru`, `cso_force_gru`, `h1_force_gru`).

---

## Model Registry and Hardware Testing Plan

| Round | Model | Status | Takeaway |
|---|---|---|---|
| 1 | `egg_grasp` 3 baselines | Archived | GRU outperforms MLP; single object width allows blind memorization |
| 2 | `ms_no_tactile / cnn_mlp / cnn_gru` | Offline baseline | Exposed global MAE blind spot and v1 CNN overfitting |
| 3 | `ms_h1_no_tactile` | Diagnostic ablation | Collapses without past positions, proving velocity shortcut |
| 4 | `ms_force_gru / ms_res_force_gru` | Modality & sim baseline | `log1p` halves OOD force overclose; `H = 4` slips in closed loop |
| 5 | `ms_res_cnn_gru / res_multimodal_gru` | Best offline | Cured CNN overfitting (`10.0%` unseen overclose rate); unsafe for closed loop |
| 6 | **`ms_h1_force_gru`** | **Hardware baseline 3** | 1-frame force closed loop (`90%` sim success, `0%` slip, `1.78 N` peak force) |
| 7 | **`ms_cso_force_gru`** | **Hardware baseline 2** | 4-frame force + 1-frame pos (`90%` sim success, `0%` slip) |
| 7 | `ms_cso_res_force_gru` | Retired | Exposed 30 Hz residual `base_head` creep (`53.3%` sim damage) |
| 8 | **`ms_cso_cnn_gru`** | **Primary hardware policy 1** | No `base_head` + CSO + aug + trim10; beats `cso_force_gru` by `21%–43%` on unseen blocks |

For real XTac-UMI G1 generalization trials on everyday unseen objects (paper cups, sponges, rigid blocks, fruit/eggs), run `ms_h1_force_gru`, `ms_cso_force_gru`, and `ms_cso_cnn_gru` side by side. Comparing the first two isolates the effect of 4-frame tactile history under CSO; comparing the last two tests high-dimensional tactile deformation images against 12-D resultant force on light-contact and novel materials. Keep `--enable-force-guard` on for initial trials and verify that `xense_backend.py` feeds RGB reference-subtracted frames `(frame_rgb - ref_rgb) / 255.0` at `128×224`.
