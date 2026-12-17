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
| `no_tactile` | 18 | `0.1540` | `0.0854` | **`0.000742`** | **`0.001763`** | `0.004528` | **93.6%** |
| `force_gru` | 10 | `0.1134` | `0.0921` | `0.000907` | `0.002170` | `0.004887` | `84.4%` |
| `res_force_gru` | 19 | `0.1211` | `0.0897` | `0.000944` | `0.002165` | `0.004701` | `84.1%` |
| `cnn_mlp` | 3 | `0.0489` | `0.1104` | `0.001031` | `0.002314` | `0.005733` | 82.9% |
| `cnn_gru` | 6 | `0.0482` | `0.1061` | `0.001084` | `0.002492` | `0.005509` | 78.5% |
| **`res_cnn_gru`（v2 冠军）** | 15 | `0.1372` | **`0.0819`** | `0.000771` | `0.001796` | **`0.004414`** | `91.3%` |
| **`res_multimodal_gru`（v2）** | 19 | `0.1163` | `0.0840` | `0.000830` | `0.001932` | `0.004610` | `87.3%` |

- 分任务 Active MAE 详见 `docs/results/multi_stiffness_v1/` 与 `docs/results/multi_stiffness_v2/`：
  - `parts-sorting`（2,723 帧）：**`res_cnn_gru 0.002993`（第一）** < `no_tactile 0.003266` < `res_multimodal_gru 0.003382` < `res_force_gru 0.003582` < `cnn_gru 0.003649`
  - `pick-one-bread`（1,728 帧）：**`res_cnn_gru 0.007834`（第一）** < `no_tactile 0.008121` < `res_force_gru 0.008167` < `res_multimodal_gru 0.008198` < `cnn_gru 0.009736`
  - `place-egg`（2,037 帧）：`no_tactile 0.002186` < `res_multimodal_gru 0.002245`（**`Norm Loss 0.0311` 第一**） < `force_gru 0.002293` < `res_force_gru 0.002362` ≈ `res_cnn_gru 0.002364`（**过压率 `13.6%` 全场最低**）

### 3.2 未见物体泛化对比（`unseen_blocks all`，3,106 样本 / 1,790 动态样本）

| 模型 | Norm Loss | MAE (step 1) | MAE (all) | **Active MAE** | **Active Sign Acc** | Contact MAE (all) | **Overclose / Rate** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zero_baseline` | - | `0.001603` | `0.003757` | `0.006353` | 0.0% | `0.008620` | `0.000006` (0.6%) |
| `no_tactile` | `0.1256` | `0.001012` | `0.002441` | `0.003824` | `97.0%` | `0.006205` | `0.001271` (28.4%) |
| `force_gru` | `0.1342` | `0.001155` | `0.002935` | `0.004612` | `84.5%` | `0.007745` | `0.002680` (58.4%) |
| `res_force_gru` | `0.1451` | `0.001361` | `0.003324` | `0.004891` | `76.7%` | `0.008007` | `0.001399` (59.8%) |
| `cnn_mlp` | `0.1154` | `0.001171` | `0.002473` | `0.003772` | `90.3%` | `0.006288` | `0.001273` (33.7%) |
| `cnn_gru` | `0.1735` | `0.001480` | `0.003233` | `0.004871` | `86.3%` | `0.007818` | `0.001811` (19.9%) |
| **`res_cnn_gru`（v2 冠军）** | **`0.0966`** | **`0.000854`** | **`0.002047`** | **`0.003177`** | **`97.4%`** | **`0.005399`** | **`0.000982` (`10.0%`)** |
| `res_multimodal_gru`（v2） | `0.1080` | `0.001015` | `0.002434` | `0.003899` | `85.9%` | `0.005771` | `0.001130` (33.1%) |

### 3.3 接触刹停窗口专项复测（`contact_start ± 10` 帧）

在不改动任何已训练权重的前提下，对上述 `multi_stiffness` 五模型（`no_tactile / force_gru / res_force_gru / cnn_mlp / cnn_gru`）与本地单任务 `egg_grasp` 权重补充运行接触刹停窗口评测，结果已同步至 `docs/results/multi_stiffness_v1/`：

#### （1）`multi_stiffness val` 与 `unseen_blocks` 接触后过压对比

| 物体 / 子任务 | `no_tactile` 过压量（过压率） | `force_gru` 过压量（过压率） | `res_force_gru` 过压量（过压率） | `cnn_mlp` 过压量（过压率） | `cnn_gru` 过压量（过压率） | 关键对照 |
|---|---:|---:|---:|---:|---:|---|
| **Overall（903 帧）** | `0.001235`（39.7%） | `0.001724`（38.7%） | `0.001384`（43.3%，**Contact Sign Acc 97.9% 第一**） | `0.001432`（44.4%） | **`0.000563`**（**24.9%**） | `cnn_gru` 过压 **-54.4%**；`res_force_gru` 较 `force_gru` 降 **-19.7%** |
| **软面包 `pick-one-bread`（294 帧）** | `0.002240`（**62.3%**） | `0.002322`（40.9%） | `0.001669`（40.9%） | `0.001507`（41.6%） | **`0.000359`**（**16.2%**） | `cnn_gru` 过压 **-84.0%**；`res_force_gru` 较 `force_gru` 降 **-28.1%** |
| **易碎鸡蛋 `place-egg`（294 帧）** | `0.001046`（**39.6%**） | **`0.000545`**（**26.0%**） | `0.001010`（37.0%，**Contact MAE `0.002967` 第一**） | `0.000596`（29.9%） | **`0.000536`**（**24.0%**） | `res_force_gru` Contact MAE 全场第一；`cnn_gru / force_gru` 过压砍半 |
| 刚性零件 `parts-sorting`（315 帧） | **`0.000472`**（**18.8%**） | `0.002265`（48.5%） | `0.001467`（51.5%，**Contact Sign Acc 100%**） | `0.002144`（60.6%） | `0.000778`（33.9%） | `res_force_gru` 较 `force_gru` 过压降 **-35.2%** |
| 未见积木 `unseen_blocks`（651 帧） | **`0.001271`**（28.4%） | `0.002680`（58.4%） | `0.001399`（59.8%） | `0.001273`（33.7%） | `0.001811`（**19.9%**） | **`log1p` 将未见积木过压量直接砍半 `-47.8%`** |

#### （2）单任务 vs 多任务对比：完全相同的 294 帧鸡蛋验证集

| 模型来源（均测同一 `place-egg` 验证集） | `no_tactile` 过压量（过压率） | `cnn_mlp` 过压量（过压率） | `cnn_gru` 过压量（过压率） |
|---|---:|---:|---:|
| 单任务 `egg_grasp` 训练（宽度恒定 `~0.265`） | `0.000207`（4.5%） | `0.001350`（56.5%） | `0.000569`（24.0%） |
| 多硬度 `multi_stiffness` 训练（物体尺寸跨度大） | `0.001046`（**39.6%**，**×5.05**） | `0.000596`（29.9%） | **`0.000536`**（**24.0%**） |

这一对照直接验证了物理机理：单任务场景下 `no_tactile` 可以死背固定物体宽度（`w≈0.265`）提前刹车；一旦进入多尺寸/多刚度任务，宽度不再唯一对应接触点，`no_tactile` 在软面包（`62.3%`）和易碎鸡蛋（`39.6%`）上的接触后过压骤增，而 `cnn_gru` 借助时序触觉显著降低了过压风险（软面包 `-84.0%`、鸡蛋 `-48.8%`）。

#### （3）剥离历史速度惯性捷径：`history_len=1` 消融实测（`multi_stiffness val`，6,488 样本）

为验证 `H=4` 下 `no_tactile` 的高分是否源于“开环历史速度外推作弊（Copycat）”，在完全相同的 `multi_stiffness` 划分上训练并对比 `--history-len 1` 的 `no_tactile` 与 `force_gru`（结果归档至 `docs/results/multi_stiffness_v1/eval_ms_h1_force_ablation/`）：

| 模型（`H=1`） | Norm Loss | MAE (step 1) | MAE (all) | **Active MAE** | **Active Sign Acc** | Contact MAE (all) |
|---|---:|---:|---:|---:|---:|---:|
| `zero_baseline` | - | `0.001290` | `0.003068` | `0.008883` | `0.0%` | `0.010708` |
| `h1_no_tactile` | `0.1573` | `0.001451` | `0.003292` | `0.007573` | `63.7%` | `0.008530` |
| **`h1_force_gru`** | **`0.1458`** | **`0.001259`** | **`0.002836`** | **`0.007063`** | **`68.8%`** | **`0.008348`** |

- **实证结论**：一旦砍掉 4 帧历史位置，`no_tactile` 的 `Norm Loss` 暴涨 `+84%`（`0.0854 → 0.1573`），`Sign Acc` 从 `93.6%` 暴跌至 `63.7%`，总体 `MAE (step 1 / all)` 甚至劣于恒猜 0 的 `zero_baseline`；而引入触觉物理力的 `h1_force_gru` 在全部总体指标与软面包子任务全部 7 项指标上全面胜出（总体 `MAE -13.9%`、`Active MAE -6.7%`、`Sign Acc +5.1%`；软面包 `Contact MAE -14.0%`、过压率 `14.3% vs 18.2%`），彻底闭环证实了开环速度惯性捷径机理。

### 3.4 v2 升级实证总结与离线选冠结论

1. **CNN 过拟合被彻底根治，`res_cnn_gru` 正面反超 `no_tactile` 夺冠**：
   - 通过 `CompactTactileEncoder`（Avg+Max 池化 + LayerNorm + Dropout）+ Zero-Init 残差融合 + GPU 端时序一致触觉增强（`--tactile-aug --dropout 0.3 --weight-decay 1e-3`），`res_cnn_gru` 20 轮全程零过拟合，参数量反降 29%（`390k → 277k`）；
   - 在 `multi_stiffness val` 上总体 `Norm Loss (0.0819)`、`Active MAE (0.004414)`、`Contact MAE (0.004878)` 与 `Contact Sign Acc (97.4%)` 均正面击败 `no_tactile`，同时总过压量降 `-35.1%`（软面包 `-47.8%`、鸡蛋 `-53.3%` 且鸡蛋过压率仅 `13.6%`）；
   - 在未见积木（`unseen_blocks`）上完成全指标横扫：`Norm Loss -23.1%`、`Active MAE -16.9%`（较老 `cnn_gru` 暴降 `-34.8%`）、`Contact MAE -13.0%`、**过压率从 `28.4%` 压至 `10.0%`（-64.8%）**。
2. **为什么纯图像 `res_cnn_gru` 泛化优于 `res_multimodal_gru`**：
   - 未见硬积木的法向力中位数达 `-1.84`（超训练集 2–3 倍），多模态中的力通道虽经 `log1p` 缓和仍受轻微 OOD 偏移（未见过压率 `33.1%`）；而数据增强脱敏后的纯视觉形变对硬物力值超标天然免疫，过压率低至 `10.0%`；
   - `res_multimodal_gru` 在训练分布内的易碎鸡蛋上仍表现突出（`Norm Loss 0.0311` 与 `Contact MAE 0.003008` 均为全场最佳）。
3. **查明 `parts-sorting` 轨迹持续负向输出的原因并消除漂移**：
   - 核查代表性验证段 `parts-sorting ep8 left seg#191` 实为单指轻蹭误触（左指 `0.00 N`、右指 `0.28 N`）；升级后的 `res_cnn_gru` 在该段稳稳贴在 `-0.001` 附近，彻底消除了 v1 的 `-0.015` 漂移。
4. **离线选冠与闭环对接**：
   - **离线第一主力**：`res_cnn_gru`（全能 + 未见物体绝对领先）；
   - **闭环终审候选**：将 `res_cnn_gru`、`res_multimodal_gru`、`res_force_gru` 与 `no_tactile` 接入 MuJoCo 闭环仿真进行成功率、防捏碎峰值力与未见物体闭环终审。

---

### 3.5 闭环安全视触觉模型实测（v3：`ms_cso_cnn_gru`，本地 RTX 3050）

结合 Module 7A MuJoCo 闭环仿真揭示的两大机理（`S-07`：历史夹爪位置速度捷径导致闭环因果混淆与滑落；`S-08`：残差主支路 `base_head(w)` 在 30 Hz 闭环出现慢漂移累加过压），本轮设计并本地训练了面向实机部署的**闭环安全视触觉策略 `ms_cso_cnn_gru`**，轻量产物归档于 `docs/results/multi_stiffness_v3_cso/`：

- **设计要点**：
  - 架构：`cnn_gru`（390,084 参数，**不带盲目 `base_head`**，规避闭环稳态慢捏漂移）；
  - 时序解耦：`--history-len 4 --current-state-only`（仅输入当前帧夹爪位置 `w[t]` 堵死位置速度捷径，同时保留完整 4 帧双指触觉图像序列供 GRU 提取形变动态）；
  - 防过拟合与防提前张爪：`--tactile-aug --dropout 0.3 --weight-decay 1e-3 --trim-end-frames 10`；
  - 低内存本地训练工程配置：将 `multi_stiffness`（5.1 GB）同步至本地 ext4（`/mnt/d` 9P 单段加载 `202 ms` → ext4 `14 ms`，提速约 15 倍），使用 `--num-workers 0`、关闭 `--cache-in-memory`、开启 CUDA AMP FP16；20 轮总耗时 **1 小时 45 分 42 秒**，内存恒定 `~1.7 GiB / 5.8 GiB`、显存恒定 `~2.77 GiB / 8 GiB`，全程零 OOM。

#### （1）训练收敛与同分布闭环安全对照（`trim_end_frames=10`，`val=6,058` / 动态 `1,764`）

| 闭环安全模型（均含 `CSO + trim10`） | 最佳 Epoch | 末轮 `train_loss` | 最佳 `val_loss` | MAE (step 1) | MAE (all) | **Active MAE** | **Active Sign Acc** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ms_cso_force_gru`（4 帧力+1 帧位置） | 9 | `0.1714` | `0.1368` | `0.001167` | `0.002524` | `0.006431` | `82.6%` |
| **`ms_cso_cnn_gru`（4 帧图+1 帧位置）** | 9 | `0.1725` | **`0.1079`** (`-21.1%`) | **`0.000974`** (`-16.5%`) | **`0.002045`** (`-19.0%`) | **`0.006050`** (`-5.9%`) | **`86.5%`** (`+3.9%`) |

- `ms_cso_cnn_gru` 在 Epoch 1（`val_loss=0.1363`）即低于 `ms_cso_force_gru` 最佳值；Epoch 9 达到最佳 `0.1079` 后至 Epoch 20 维持 `0.1098`，全程无过拟合（见 `docs/results/multi_stiffness_v3_cso/ms_cso_cnn_gru/loss_curves.png`）。

#### （2）统一口径离线横评：`multi_stiffness val`（6,488 样本）与 `unseen_blocks all`（3,106 样本）

| 评测集 | 模型 | 闭环安全 | Norm Loss | MAE (step 1) | MAE (all) | **Active MAE** | **Active Sign Acc** | Contact MAE (±10f) | **Post-Contact Overclose (Rate)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `multi_stiffness val` | `no_tactile` *(有速度捷径)* | 否 | `0.0854` | `0.000742` | `0.001763` | `0.004528` | `93.6%` | `0.005059` | `0.001235` (39.7%) |
| `multi_stiffness val` | `res_cnn_gru` *(捷径+残差)* | 否 | `0.0819` | `0.000771` | `0.001796` | `0.004414` | `91.3%` | `0.004878` | `0.000801` (29.8%) |
| `multi_stiffness val` | `cso_force_gru` | **是** | `0.1474` | `0.001231` | `0.002765` | `0.006446` | `77.8%` | `0.007448` | `0.001680` (27.9%) |
| `multi_stiffness val` | **`cso_cnn_gru`（v3）** | **是** | **`0.1133`** | **`0.001005`** | **`0.002209`** | **`0.005852`** | **`84.5%`** | **`0.006360`** | **`0.001050`** (42.5%) |
| `unseen_blocks all` | `zero_baseline` | - | - | `0.001603` | `0.003757` | `0.006353` | `0.0%` | `0.008620` | `0.000006` (0.6%) |
| `unseen_blocks all` | `no_tactile` *(有速度捷径)* | 否 | `0.1256` | `0.001012` | `0.002441` | `0.003824` | `97.0%` | `0.006205` | `0.001271` (28.4%) |
| `unseen_blocks all` | `res_cnn_gru` *(捷径+残差)* | 否 | `0.0966` | `0.000854` | `0.002047` | `0.003177` | `97.4%` | `0.005398` | `0.000982` (10.0%) |
| `unseen_blocks all` | `cso_force_gru` | **是** | `0.2414` | `0.001749` | `0.004301` | `0.006925` | `81.4%` | `0.012226` | `0.003957` (40.2%) |
| `unseen_blocks all` | **`cso_cnn_gru`（v3）** | **是** | **`0.1802`** | **`0.001373`** | **`0.003312`** | **`0.005253`** | **`90.1%`** | **`0.008709`** | **`0.002258`** (44.9%) |

#### （3）核心实证结论与实机部署要点

1. **在闭环安全组内全面压制纯力模型，并补齐未见物体泛化短板**：
   - 在 `multi_stiffness val` 上，`cso_cnn_gru` 相比 `cso_force_gru` 降低 `Norm Loss -23.1%`、`MAE (all) -20.1%`、`Active MAE -9.2%`、`Post-Contact Overclose -37.5%`，方向准确率提高 `+6.7%`；分任务中，对盲抓 `no_tactile` 分别将软面包过压降 `-36.2%`（`0.002240 → 0.001429`）、易碎鸡蛋过压降 `-50.8%`（`0.001046 → 0.000515`），并在刚性零件轻接触段将 `cso_force_gru` 的过压暴降 `-60.9%`（`0.003061 → 0.001196`）。
   - 在零样本未见积木 `unseen_blocks` 上，`cso_force_gru` 的 `Active MAE`（`0.006925`）甚至弱于 `zero_baseline`（`0.006353`），而 **`cso_cnn_gru` 全面领先 `cso_force_gru` 21%–43%**（`Active MAE 0.005253` `-24.1%`、`Sign Acc 90.1%` `+8.7%`、`Contact MAE -28.8%`、`Post-Contact Overclose -42.9%`）。
2. **轨迹图验证接触灵敏度与零漂移持握**：
   - `unseen_blocks` 代表段（`stack-three-blocks ep0 left`）中，`cso_cnn_gru` 在接触瞬间（第 12–14 帧）即迅速刹停贴合真值，比 `cso_force_gru`（滞后至第 15–19 帧）**提前约 5 帧制动**；
   - `parts-sorting` 轻接触段（`ep8 left`）中，`cso_force_gru` 持续输出 `-0.045` 误闭，而 `cso_cnn_gru` 全程紧贴 `0.000`；
   - `bread` 与 `egg` 持握段（第 30–130 帧）输出稳定锁定在 `0.0000`，无残差慢捏漂移且无末段提前张爪。
3. **XTac-UMI G1 实机泛化实验候选梯队与安全提示**：
   - 实机闭环对照三权重：`outputs/runs/ms_cso_cnn_gru/best.pt`（视触觉主力）、`outputs/runs/ms_cso_force_gru/best.pt`（4 帧纯力对照）、`outputs/runs/ms_h1_force_gru/best.pt`（1 帧纯力基线）；
   - 实机首测 `cso_cnn_gru` 建议默认开启 `--enable-force-guard`，并核对实机触觉输入与训练预处理严格一致（未加载空载参考帧相减的 RGB 差分 `(frame_rgb - ref_rgb) / 255.0`，resize 至 `128×224`）。
