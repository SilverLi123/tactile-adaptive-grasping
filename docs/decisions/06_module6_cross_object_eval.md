# Module 6 技术决策：多模型统一离线评估与跨物体泛化对比

## 1. 设计目标

对照 `docs/plan.md` 第 5 节实验设计（多刚度对比、有无触觉消融、未见物体泛化评估），Module 6 提供一套与训练循环解耦的统一评测与出图框架：

- **同一份考卷公平对比**：`compare_checkpoints()` 自动从多个 `best.pt` 校验共享的 `history_len / horizon`，在同一 `TactileGraspDataset` 划分上依次评测，并自动附上 `zero_baseline` 下界。
- **单次前向同时输出整体与按任务明细**：`evaluate_by_task()` 按 `manifest.json` 的 `task_name` 切分预测结果，无需重复前向即可输出总体得分与各刚度物体（鸡蛋、软面包、刚性零件）的独立得分。
- **原生支持未见物体泛化测试**：对独立打包的未见物体数据集（如 `unseen_blocks`、`--val-ratio 0.0`），传入 `--split all` 即可评测零样本跨物体泛化表现。

## 2. 标准化输出产物

`scripts/evaluate.py` 每次评测自动生成 4 项可直接用于实验报告的产物：
1. `report.md`：包含总表、接触刹停窗口表（`contact_start ± 10` 帧）与按物体拆分表的 Markdown 报告；
2. `report.json`：严格合规 JSON（将 Zero Baseline 的 `NaN` loss 转为 `null`）便于后续制图或汇总；
3. `metrics_comparison.png`：三面板分组柱状对比图——`Active-Frame MAE`、`Contact-Onset MAE (±10f)`、`Post-Contact Overclose (+10f)`；
4. `trajectory_comparison.png`：每个任务选取代表性抓取段，将人类真实曲线与所有候选模型预测曲线叠画在同一坐标系中，直观对比接触响应速度、刹停精度与稳态稳定性。

### 2.1 接触刹停窗口指标（`ContactOnsetMetrics`）

为了单独量化“刚碰到物体是否刹得住、会不会捏碎易碎/软物体”，评测器直接读取每条抓取段的 `contact_start`（来自 Module 2 分段元数据），在 `contact_start ± R`（默认 `R=10` 帧，约 `±0.33s`）窗口内统计：
- `contact_mae_step1 / contact_mae_all`：接触前后窗口内的预测绝对误差；
- `post_contact_overclose`：仅在接触后窗口 `[contact_start, contact_start + R]` 内统计**单边过压误差** `max(0, y_true - y_pred)`（`Δw < 0` 代表继续闭合，因此 `y_pred < y_true` 意味着模型比人类多往下捏）；
- `post_contact_overclose_rate`：接触后窗口内出现明显过压（`y_true - y_pred >= 0.001`）的帧占比；
- `contact_sign_acc`：接触窗口内动态帧的动作方向一致率。

## 3. 实测多刚度与未见物体评测记录（Colab T4，v1 基线）

实验数据与图表已归档至 `docs/results/multi_stiffness_v1/`（不含 `.pt` 权重）：
- **训练集**：`multi_stiffness`（`parts-sorting` + `pick-one-bread-item-of-each-type` + `place-egg-into-tray`，共 `24,209` train / `6,488` val，`H=4, horizon=4, batch_size=64, epochs=20, AMP FP16`）
- **未见物体测试集**：`unseen_blocks`（`xtac-umi-g1-stack-three-blocks` 全集 `3,106` 样本，训练全程未见过）

### 3.1 多刚度验证集总体对比（`multi_stiffness val`，6,488 样本 / 2,151 动态样本）

| 模型 | 最佳 Epoch | 末轮 `train_loss` | `val_loss` | MAE (step 1) | MAE (all) | **Active MAE** | **Active Sign Acc** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zero_baseline` | - | - | - | `0.001290` | `0.003068` | **`0.008883`** | **0.0%** |
| **`no_tactile`** | 18 | `0.1540` | **`0.0854`** | **`0.000742`** | **`0.001763`** | **`0.004528`** | **93.6%** |
| `cnn_mlp` | 3 | `0.0489` | `0.1104` | `0.001031` | `0.002314` | `0.005733` | 82.9% |
| `cnn_gru` | 6 | `0.0482` | `0.1061` | `0.001084` | `0.002492` | `0.005509` | 78.5% |

- 分任务 Active MAE 详见 `docs/results/multi_stiffness_v1/eval_multi_stiffness_val/report.md`：
  - `parts-sorting`（2,723 帧）：`no_tactile 0.003266` < `cnn_gru 0.003649` < `cnn_mlp 0.004080` < `zero 0.005230`
  - `pick-one-bread`（1,728 帧）：`no_tactile 0.008121` < `cnn_gru 0.009736` < `cnn_mlp 0.009949` < `zero 0.017454`
  - `place-egg`（2,037 帧）：`no_tactile 0.002186` < `cnn_gru 0.003061` < `cnn_mlp 0.003124` < `zero 0.003820`

### 3.2 未见物体泛化对比（`unseen_blocks all`，3,106 样本 / 1,790 动态样本）

| 模型 | Norm Loss | MAE (step 1) | MAE (all) | **Active MAE** | **Active Sign Acc** |
|---|---:|---:|---:|---:|---:|
| `zero_baseline` | - | `0.001603` | `0.003757` | `0.006353` | 0.0% |
| `no_tactile` | `0.1256` | **`0.001012`** | **`0.002441`** | `0.003824` | **97.0%** |
| **`cnn_mlp`** | **`0.1154`** | `0.001171` | `0.002473` | **`0.003772`** | 90.3% |
| `cnn_gru` | `0.1735` | `0.001480` | `0.003233` | `0.004871` | 86.3% |

### 3.3 接触刹停窗口专项复测（`contact_start ± 10` 帧）

在不改动任何已训练权重的前提下，对上述 `multi_stiffness`（v1 Colab 权重）与本地单任务 `egg_grasp` 权重补充运行接触刹停窗口评测，结果已同步至 `docs/results/multi_stiffness_v1/eval_multi_stiffness_val/`：

#### （1）`multi_stiffness val` 接触后过压对比（903 窗口样本）

| 物体 / 子任务 | `no_tactile` 过压量（过压率） | `cnn_mlp` 过压量（过压率） | `cnn_gru` 过压量（过压率） | `cnn_gru` 相对 `no_tactile` |
|---|---:|---:|---:|---:|
| **Overall（903 帧）** | `0.001235`（39.7%） | `0.001432`（44.4%） | **`0.000563`**（**24.9%**） | **-54.4%** |
| **软面包 `pick-one-bread`（294 帧）** | `0.002240`（**62.3%**） | `0.001507`（41.6%） | **`0.000359`**（**16.2%**） | **-84.0%** |
| **易碎鸡蛋 `place-egg`（294 帧）** | `0.001046`（**39.6%**） | `0.000596`（29.9%） | **`0.000536`**（**24.0%**） | **-48.8%** |
| 刚性零件 `parts-sorting`（315 帧） | **`0.000472`**（**18.8%**） | `0.002144`（60.6%） | `0.000778`（33.9%） | +64.8% |
| 未见积木 `unseen_blocks`（651 帧） | `0.001271`（28.4%） | `0.001273`（33.7%） | `0.001811`（**19.9%**） | 过压率最低，但少数 OOD 段存在过拟合尖峰 |

#### （2）单任务 vs 多任务对比：完全相同的 294 帧鸡蛋验证集

| 模型来源（均测同一 `place-egg` 验证集） | `no_tactile` 过压量（过压率） | `cnn_mlp` 过压量（过压率） | `cnn_gru` 过压量（过压率） |
|---|---:|---:|---:|
| 单任务 `egg_grasp` 训练（宽度恒定 `~0.265`） | `0.000207`（4.5%） | `0.001350`（56.5%） | `0.000569`（24.0%） |
| 多硬度 `multi_stiffness` 训练（物体尺寸跨度大） | `0.001046`（**39.6%**，**×5.05**） | `0.000596`（29.9%） | **`0.000536`**（**24.0%**） |

这一对照直接验证了物理机理：单任务场景下 `no_tactile` 可以死背固定物体宽度（`w≈0.265`）提前刹车；一旦进入多尺寸/多刚度任务，宽度不再唯一对应接触点，`no_tactile` 在软面包（`62.3%`）和易碎鸡蛋（`39.6%`）上的接触后过压骤增，而 `cnn_gru` 借助时序触觉显著降低了过压风险（软面包 `-84.0%`、鸡蛋 `-48.8%`）。

### 3.4 实验现象诊断与后续改进方向

1. **接触刹停拐点处触觉优势已被定量证实，但被全局开环平均掩盖**：
   - 在 `multi_stiffness val` 上，`cnn_gru` 将接触后过压总体降低 `54.4%`（软面包 `-84.0%`、鸡蛋 `-48.8%`）；在未见积木（`unseen_blocks`）上，`cnn_mlp` 的 `Norm Loss`（`0.1154` vs `0.1256`）与 `Active MAE`（`0.003772` vs `0.003824`）均已优于 `no_tactile`，且在接触瞬间避免了 `no_tactile` 的 `-0.038` 过压尖峰。
2. **离线开环“速度惯性捷径”（Copycat / Kinematic Inertia）**：
   - 输入 `history_len=4` 帧真实人类历史位置时，`no_tactile` 仅凭平滑速度外推即可在大量非碰撞帧中获得极低误差；下一步将开展 `history_len=1` 消融评测（不修改代码，直接使用 `--history-len 1`），量化去除历史速度外推后的真实差距，并同步补齐 `unseen_blocks` 的接触窗口指标。
3. **多任务下触觉 CNN 过拟合严重，视觉噪声干扰了本体状态**：
   - `ms_cnn_mlp` 与 `ms_cnn_gru` 的 `train_loss` 均降至 `~0.048`，而 `val_loss` 在第 3–6 轮即停滞在 `0.106–0.110`，尤其 `cnn_mlp` 在 `parts-sorting` 出现系统负向偏置（过压率 `60.6%`）；128 维带过拟合噪声的图像特征直接拼接干扰了干净的 1 维开合度信息。
4. **下一轮架构与训练迭代方向（待 `history_len=1` 消融数据补齐后实施）**：
   - **架构与正则化**：引入残差触觉融合（本体主支路 + 触觉残差修正）、训练期触觉数据增强（轻微高斯噪声/亮度扰动）与更强正则（`dropout=0.3, weight_decay=1e-3`）；
   - **物理力表征消融**：参照 FARM 论文对比 `纯触觉图像` vs `物理 6 维合力` vs `图像 + 力`。
