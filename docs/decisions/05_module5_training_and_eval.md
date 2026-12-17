# Module 5: Behavior-Cloning Training Loop and Offline Evaluation

## 1. Training Configuration

- Leakage-free normalization: `compute_action_stats()` runs strictly on `train_dataset`, and `policy.set_action_stats()` stores the resulting `mean` and `std` as model buffers. Both train and validation losses are computed in normalized action space so the 3.3× variance gap across the 4-step horizon does not skew gradients.
- Loss and optimizer: `SmoothL1Loss` (Huber loss), `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4` by default), `CosineAnnealingLR`, and gradient norm clipping (`max_norm = 1.0`).
- Handling action imbalance: `WeightedRandomSampler` is enabled by default (`active_weight = 3.0` on frames with `max|delta_w| >= 0.001`), with `--no-weighted-sampler` available for ablations.

## 2. Evaluation Metrics Against Stationary Collapse

Because ~60.9% of `horizon = 4` frames are near-stationary, raw global MAE can hide a collapsed policy that always predicts zero. Validation reports four physical-scale metrics alongside a constant-zero baseline (`Zero Baseline`):

1. `val_loss`: normalized-space validation loss (used to select `best.pt`).
2. `val_mae_step1` / `val_mae_all`: physical-scale MAE on the immediate next step and across all 4 horizon steps.
3. `val_active_mae`: physical-scale MAE restricted to active samples (`max|target_delta| >= 0.001`).
4. `val_active_sign_acc`: closing vs opening sign accuracy on the cumulative horizon delta over active samples.

## 3. Run Artifacts

Each `scripts/train.py` run writes to `outputs/runs/<arch>/`:
- `best.pt`: best validation checkpoint (config, weights, and normalization buffers).
- `history.json`: per-epoch train/val metrics and Zero Baseline scores.
- `loss_curves.png`: train/val loss and `val_active_mae` vs Zero Baseline.
- `val_predictions.png`: predicted vs ground-truth $\Delta w$ on validation segment 0.

## 4. Single-Task Baseline Results (`egg_grasp`: 8,864 train / 2,037 val, 782 active)

All three models were trained on the same split (`ep 0–7` train, `ep 8–9` val) with `history_len = 4`, `horizon = 4`, `SmoothL1Loss`, `WeightedRandomSampler(active_weight = 3.0)`, `20 epochs`, and `seed = 42` (`batch_size = 32` for `no_tactile` and `cnn_gru`; `batch_size = 64` for `cnn_mlp`):

| Model | Best Epoch | `val_loss` | `val_mae_step1` | `val_mae_all` | `val_active_mae` | `val_active_sign_acc` |
|---|---:|---:|---:|---:|---:|---:|
| Zero Baseline | - | - | `0.000677` | `0.001595` | `0.003820` | `0.0%` |
| `no_tactile` (MLP) | 20 | `0.0939` | `0.000527` | `0.001192` | `0.002652` | `90.1%` |
| `cnn_mlp` (flattened tactile) | 3 | `0.1038` | `0.000634` | `0.001364` | `0.002665` *(Ep5 min `0.002507`)* | `80.9%` *(Ep10 max `91.4%`)* |
| **`cnn_gru` (tactile + GRU)** | **18** | **`0.0943`** | **`0.000507`** | **`0.001116`** | **`0.002418`** | **`92.5%`** |

Main findings:
1. `cnn_gru` beat every baseline on physical-scale metrics, lowering `val_active_mae` by `36.7%` vs Zero Baseline (`0.003820 -> 0.002418`) and outperforming `no_tactile` on `val_mae_step1` (`-3.8%`), `val_mae_all` (`-6.4%`), `val_active_mae` (`-8.8%`), and sign accuracy (`90.1% -> 92.5%`), even though all eggs share nearly the same aperture (`~0.28`).
2. `cnn_mlp` overfit after epochs 3–5 (`train_loss` fell to `0.060` while `val_loss` rebounded to `0.115`) and showed a slight negative bias during steady holding. `cnn_gru` converged smoothly through epoch 18–20 (`val_active_mae` minimum `0.002409`) and stayed flat on `0.000` during holding.
3. Next step: train jointly across multiple stiffness and size regimes (eggs, soft bread, rigid parts) to break the single-width shortcut, and evaluate zero-shot transfer on unseen blocks (`xtac-umi-g1-stack-three-blocks`).
