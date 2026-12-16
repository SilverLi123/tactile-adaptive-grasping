# Module 5 技术决策：行为克隆训练循环与离线评估

## 1. 训练设计决策

- **严格防泄漏标准化**：
  - 仅在 `train_dataset` 上调用 `compute_action_stats()`，并将 `mean / std` 写入模型 buffer（`policy.set_action_stats()`），训练与验证损失均在标准化空间计算，消除 4 步预测方差相差 3.3 倍带来的梯度失衡。
- **损失函数与优化器**：
  - 默认采用 `SmoothL1Loss`（Huber Loss）+ `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR` + 梯度裁剪（`max_norm=1.0`），兼顾小误差区的平滑收敛与对偶发动作毛刺的鲁棒性。
- **缓解动作不平衡**：
  - 默认开启 `WeightedRandomSampler`（对 `max|delta_w| >= 0.001` 的动态帧赋 `active_weight=3.0`），在保留稳态保持能力的同时加强接触闭合与微调阶段的学习信号；支持 `--no-weighted-sampler` 做消融对比。

## 2. 防“摆烂输出 0”的离线评估体系

由于抓取稳态帧在真实数据中占 ~60.9%（`horizon=4`），仅看全局 MAE 容易被“恒输出 0”的退化模型迷惑。Module 5 在每次验证时统一计算 4 项物理尺度指标，并自动附带 **Zero Baseline（恒预测 0）** 作为硬对照下界：

1. **`val_loss`**：验证集标准化空间损失（用于选择保存 `best.pt`）。
2. **`val_mae_step1` / `val_mae_all`**：第 1 步及全部 4 步预测增量的物理尺度平均绝对误差。
3. **`val_active_mae`**：仅在真实存在动作变化（`max|target_delta| >= 0.001`）的动态样本上计算的物理尺度 MAE——检验模型是否真正学会了闭合与调节，而不是恒输出 0。
4. **`val_active_sign_acc`**：动态样本累积 `horizon` 步增量上的收紧/放松方向准确率。

## 3. 实验产物与可视化

`scripts/train.py` 每次运行均输出到独立目录（默认 `outputs/runs/<arch>/`）：
- `best.pt`：验证集最优权重（含 `policy_config`、`train_config`、`action_mean/std` buffer）
- `history.json`：每个 epoch 的训练与验证指标及 Zero Baseline 基准
- `loss_curves.png`：训练/验证 Loss 曲线及 `val_active_mae` vs Zero Baseline 曲线
- `val_predictions.png`：首个验证抓取段上预测 $\widehat{\Delta w}$ 与人类真实 $\Delta w$ 的逐帧曲线对比

## 4. 实测对比实验结果（单任务 `egg_grasp`：8,864 train / 2,037 val，782 动态验证样本）

三组模型均在相同数据划分（`ep 0–7` 训练、`ep 8–9` 验证）、`history_len=4`、`horizon=4`、`SmoothL1Loss`、`WeightedRandomSampler(active_weight=3.0)`、`20 epochs`、`seed=42` 下完成训练（`no_tactile` 与 `cnn_gru` 使用 `batch_size=32`，`cnn_mlp` 使用 `batch_size=64`）：

| 模型 | 最佳 Epoch | `val_loss` | `val_mae_step1` | `val_mae_all` | **`val_active_mae`** | **`val_active_sign_acc`** |
|---|---:|---:|---:|---:|---:|---:|
| Zero Baseline（恒猜 0） | - | - | `0.000677` | `0.001595` | `0.003820` | `0.0%` |
| `no_tactile`（无触觉纯 MLP） | 20 | `0.0939` | `0.000527` | `0.001192` | `0.002652` | `90.1%` |
| `cnn_mlp`（触觉 + 展平 MLP） | 3 | `0.1038` | `0.000634` | `0.001364` | `0.002665` *(Ep5 最低 `0.002507`)* | `80.9%` *(Ep10 最高 `91.4%`)* |
| **`cnn_gru`（触觉 + GRU 时序）** | **18** | **`0.0943`** | **`0.000507`** | **`0.001116`** | **`0.002418`** | **`92.5%`** |

### 核心实验发现

1. **`cnn_gru` 全面领先所有物理尺度指标**：
   - 相比 Zero Baseline，`val_active_mae` 下降 **36.7%**（`0.003820 → 0.002418`）；
   - 相比无触觉 `no_tactile`，即使在单尺寸鸡蛋（`no_tactile` 可记忆固定开合度 `~0.28`）上，`cnn_gru` 仍在 `val_mae_step1`（`-3.8%`）、`val_mae_all`（`-6.4%`）、`val_active_mae`（`-8.8%`）与方向准确率（`90.1% → 92.5%`）上全面胜出。
2. **GRU 时序建模显著缓解过拟合并消除稳态偏置**：
   - `cnn_mlp` 在第 3–5 轮后出现明显过拟合（`train_loss` 降至 `0.060` 而 `val_loss` 回弹至 `0.115`），且在稳态保持段存在轻微负偏置；
   - `cnn_gru` 收敛平滑至第 18–20 轮（`val_active_mae` 最低达 `0.002409`），在验证集抓取段上同时做到了“接触抓紧零滞后贴合 + 稳态紧贴 `0.000` 线”。
3. **下一步实验方向**：
   - 在已下载的多刚度任务（鸡蛋 + 软面包 + 刚性零件）上合并训练，打破 `no_tactile` 对单一开合度的记忆捷径；
   - 在未参与训练的积木任务（`xtac-umi-g1-stack-three-blocks`）上评估**未见物体泛化能力**。
