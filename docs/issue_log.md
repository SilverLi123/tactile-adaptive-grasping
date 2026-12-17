# 项目问题排查与技术迭代记录表（报告写作素材）

本文档持续汇总项目从 Module 1 到 Module 6 开发、数据处理、模型训练与跨物体评测过程中真实遇到的**工程问题、数据质量问题与科学/算法问题**，所有数据均来自仓库内可复现实验与单元测试，便于后续撰写技术报告或论文中的“问题分析（Failure Analysis）”、“消融与改进（Ablation & Iteration）”章节。

---

## 一、工程与基础设施问题（Data Pipeline & Compute）

| 编号 | 阶段 | 问题现象 | 根因定位 | 解决方案 | 验证结果与状态 |
|---|---|---|---|---|---|
| **E-01** | Module 1 | `.gitignore` 中的 `data/` 规则误忽略了源码目录 `src/tactile_grasping/data/`，导致核心模块未进入 Git 跟踪 | 未锚定根目录的 `data/` 会递归匹配任意层级同名子目录 | 改为根目录锚定 `/data/` 与 `/outputs/`；同步将 `AGENT.md` 更正为 `AGENTS.md` | **已解决**（Commit `0036e23`，源码正常跟踪） |
| **E-02** | Module 1 | LeRobot v3 多 episode 共享单个 `.mp4` 视频文件时，非第 0 条 episode 解码图像错位 | 早期脚本默认从 `start_frame=0` 解码，未按 `meta/episodes/**/*.parquet` 中的起止时间戳偏移 | 实现 `resolve_episode_video_slice()` 与 `read_episode_video_frames()`，基于官方时间戳精确对齐帧号 | **已解决**（单元测试全覆盖） |
| **E-03** | Module 1–3 | WSL2 系统盘（C 盘）剩余仅 ~13 GB，且不同机器/平台（WSL2、Colab、服务器）数据目录不一致 | 硬编码 `data/` 相对路径且 `uv`/HF 缓存默认落在主盘 | 实现跨平台路径解析 `get_data_root()`，支持环境变量 `TACTILE_DATA_ROOT` / `TACTILE_DATASETS_DIR` / `TACTILE_HF_CACHE_DIR` 统一重定向至大容量盘（`/mnt/d` 或 `/content`） | **已解决** |
| **E-04** | Module 1 | 本地运行 `pytest` 时被系统全局 ROS 2 Jazzy 插件拦截并报 `ModuleNotFoundError: No module named 'lark'` | ROS 2 的 `pytest11` entry points 注入了隔离 `.venv` 环境 | 在 `pyproject.toml` 中永久配置 `addopts = "-p no:launch_testing -p no:launch_testing_ros_pytest_entrypoint -p no:launch_ros"` | **已解决**（45/45 测试零警告通过） |
| **E-05** | Module 5 | 本地 WSL2 训练 `cnn_gru` 发生内存溢出（OOM），直接导致 WSL2 实例崩溃 | WSL2 可用内存仅 ~8 GB，同时开启 `--cache-in-memory` 与 `--num-workers 4` 时多进程 `fork` 复制了 4 份 ~1.85 GB 的解压缓存；而不开缓存时跨 `/mnt/d` 随机读取 65 个 `.npz` 文件导致严重磁盘 I/O 瓶颈 | 本地 WSL2 改用 `--num-workers 0 --cache-in-memory`（单进程驻留内存，仅占 ~1.85 GB）；多刚度大数据集迁移至 Google Colab T4（16 GB VRAM / 12.7 GB RAM）训练 | **已解决** |
| **E-06** | Module 5–6 | Colab T4 上 GPU 利用率极低、单轮训练耗时过长（约 300 s/epoch） | `DataLoader` 在 CPU 端对每个样本逐帧执行 `uint8 → float32` 转换、参考帧相减与轴转置（单轮 CPU 内存读写高达 ~360 GB），拖慢 GPU；且 `no_tactile` 仍无谓加载触觉图像 | ① `no_tactile` 设置 `load_tactile=False` 跳过读图；② Dataset 支持 `return_raw_uint8=True`，将类型转换与减参考帧移至 GPU 端 `prepare_tactile_batch()` 批量并行执行；③ 开启 CUDA AMP FP16 自动混合精度 | **已解决**（训练显著提速，T4 上完整 20 轮多刚度训练可稳定完成） |
| **E-07** | Module 5–6 | Colab 故障回退到本地 WSL2（5.8 GiB RAM + RTX 3050 8 GB）训练 5.1 GB 多刚度视觉模型 `ms_cso_cnn_gru` 时，开启 `--cache-in-memory` 必 OOM，而直接读 `/mnt/d` 9P 文件系统单段加载达 `202 ms`（20 轮预计超 25 小时） | ① 5.1 GB 数据集大于 WSL2 可用物理内存；② `WeightedRandomSampler` 跨 160+ 个未压缩 `.npz` 随机采样导致 LRU 缓存命中率低，WSL2 跨盘 `/mnt/d` 9P 协议成为严重 I/O 瓶颈 | 将 `multi_stiffness` 同步至本地 Linux ext4（`data/multi_stiffness`，已 gitignore），实测单段读取由 `202 ms → 14 ms`（**提速 ~15 倍**）；关闭 `--cache-in-memory` 并设 `--num-workers 0`（仅依赖 `lru_cache_size=8` 与内核可回收 Page Cache） | **已解决**（20 轮完整训练仅耗 **1h 45m 42s**，内存恒定 `1.7 GiB / 5.8 GiB`、显存 `2.77 GiB / 8 GiB`，零 OOM） |

---

## 二、数据切分与标注质量问题（Module 2–3）

| 编号 | 阶段 | 问题现象 | 根因定位 | 解决方案 | 验证结果与状态 |
|---|---|---|---|---|---|
| **D-01** | Module 2 | 鸡蛋数据集实测发现 1 处相邻片段重叠 5 帧（`ep03 right` `seg#5` 与 `seg#6`），且 `seg#6` 起始帧残留接触力 `0.259` | 两段薄盖捏合间隔 11 帧（略大于 `merge_gap_frames=10`），而旧逻辑仅用 `prev_contact_end` 而非 `prev_end_frame` 截断前导缓冲 | `seg_start` 改用 `prev_end_frame` 下界截断，`seg_end` 受 `next_contact_start` 上界约束 | **已解决**（重叠对数 `1 → 0`，Commit `95404fb`） |
| **D-02** | Module 2 | 无条件取片段起始帧 `seg.start_frame` 作为无接触参考帧时，全量 79 段中有 7 段参考帧接触力 `> 0.05`（最高达 `0.259`） | 紧邻前一段接触尾迹或操作员未完全松开导致 `seg.start_frame` 并非真正空载状态 | 新增 `load_episode_reference_frames()` 读取 LeRobot v3 官方 `tactile/*/reference_frame_index`（帧 0，100% 空载），逐指校验 `F <= 0.05`，不合格自动回退至官方参考帧并记录来源 | **已解决**（150 路用 `segment_start`、8 路回退 `metadata`，最大参考帧力降至 `0.0401 <= 0.05`） |
| **D-03** | Module 2 | 接触力阈值 `max(left, right)` 将少量单指蹭碰/单指压盖误切为双指抓取（共 3 段物体区单指误触 + 8 段单指轻触盖） | 单侧指尖受压即可触发 `max(left, right) >= force_on` | 保留主检测逻辑不变，新增可选持续双指接触过滤 `require_bilateral_contact`（统计 `max_bilateral_run`）以及片段类型标注 `object_grasp` / `lid_pinch` / `wide_contact` | **已解决**（开启双指过滤可精准滤除全部 3 段单指误触，同时保持 `60/60` 主鸡蛋抓取 100% 检出） |
| **D-04** | Module 2 | 默认 `post_contact_frames=5` 时，45.6%（36/79）片段在结束帧处于主动张开松手中途，易引起因果混淆 | 鸡蛋落入蛋托后力先降到阈值以下，随后约 `+5` 帧人手才继续松开；纯触觉策略无法仅凭触觉判断“臂部是否到达放置点该松手” | 将默认 `post_contact_frames` 调整为 `0`；Dataset 层保留 `trim_end_frames` 以便必要时进一步裁剪尾部松手帧 | **已缓解**（结束帧主动张开比例由 `45.6% → 29.1%`，`q99` 张开尾由 `+0.00761 → +0.00222`） |
| **D-05** | Module 2–3 | 动作标签极度不平衡：单步 `delta_w` 有 `84.2%` 为准静止帧（`horizon=4` 时仍有 `60.9%` 静止），且各预测步长方差相差 3.3 倍 | 人类示教中“提前预闭合 → 短暂微调 → 长时间匀速稳态搬运”占绝大多数；直接用原始 MSE 易退化为“恒输出 0” | ① 仅在训练集上计算 `action_mean / std` 做标准化；② 训练采样默认启用 `WeightedRandomSampler(active_weight=3.0)`；③ 评测强制引入 `Zero Baseline` 与 `Active-Frame MAE / Sign Acc` | **已解决**（所有训练模型 `Active MAE` 均显著优于 `Zero Baseline`） |

---

## 三、模型架构、训练与评测科学问题（Module 4–6）

| 编号 | 阶段 | 问题现象 | 根因定位 | 解决方案 / 后续计划 | 验证结果与状态 |
|---|---|---|---|---|---|
| **S-01** | Module 5–6 | **全局开环平均指标掩盖触觉优势**：在 `multi_stiffness val` 总表上，`no_tactile` 的 `Active MAE`（`0.004528`）与 `Sign Acc`（`93.6%`）反而高于 `cnn_gru`（`0.005509` / `78.5%`）与 `cnn_mlp`（`0.005733` / `82.9%`） | ① **开环速度惯性捷径（Copycat Shortcut）**：输入 4 帧真实历史位置 `w[t-3..t]` 后，`no_tactile` 仅凭平滑速度外推即可在绝大多数非碰撞帧拿到极低误差；② **关键事件被稀释**：真正需要触觉判断的“接触刹停拐点”仅占总帧数的极小比例 | ① 新增接触刹停窗口指标 `ContactOnsetMetrics`（`contact_start ± 10` 帧）；② 补充 `--history-len 1` 消融实验（`h1_no_tactile` vs `h1_force_gru`）剥离 4 帧速度外推捷径 | **已完全闭环验证**：① 接触后过压上 `cnn_gru` 将软面包过压降 **84.0%**（`62.3% → 16.2%`）、鸡蛋降 **48.8%**；② `H=1` 剥离历史速度后，`no_tactile` 崩盘（总体 MAE 甚至劣于 `zero_baseline`，`Sign Acc` 暴跌至 `63.7%`），`h1_force_gru` 全面反超（`MAE -13.9%`、`Active MAE -6.7%`、`Sign Acc +5.1%`） |
| **S-02** | Module 5–6 | **单任务“记尺寸捷径”在多物体场景彻底失效**：同一份 294 帧鸡蛋验证集，单任务 `no_tactile` 接触后过压率仅 `4.5%`（`0.000207`），但换到多刚度模型后暴涨 **5 倍**至 `39.6%`（`0.001046`），软面包更高达 `62.3%` | 单任务所有鸡蛋宽度相近（`~0.265`），`no_tactile` 可靠死背固定宽度提前刹车；进入多尺寸/多刚度任务（零件 `~0.013`、面包 `0.025–0.486`、鸡蛋 `~0.265`）后，开合度不再唯一对应接触点，无触觉策略盲目按惯性继续闭合 | 作为论文/报告中**论证“多刚度自适应抓取必须引入触觉反馈”的核心对照证据** | **已定量验证**（已归档至 `docs/decisions/06_module6_cross_object_eval.md`） |
| **S-03** | Module 4–6 | **多任务下触觉 CNN 严重过拟合**：v1 `ms_cnn_mlp` 与 `ms_cnn_gru` 的 `train_loss` 均降至 `~0.048`，而 `val_loss` 分别在第 3、6 轮停滞在 `0.110 / 0.106`；且 `cnn_gru` 在 `unseen_blocks` 少数 OOD 段出现尖峰 | ① 30 条 episode 样本量有限且无触觉图像数据增强；② 正则化偏弱（`dropout=0.1, weight_decay=1e-4`）；③ 老 `TactileEncoder` 卷积通道偏大且 `cnn_mlp` 暴力展平 `640` 维 | 推出 v2 残差视觉架构 `res_cnn_gru / res_multimodal_gru`：使用轻量 `CompactTactileEncoder`（Avg+Max 池化 + LayerNorm + Dropout）+ GPU 端时序一致触觉增强（`--tactile-aug`）+ 强正则（`dropout=0.3, weight_decay=1e-3`） | **已彻底解决**：`res_cnn_gru` 全程 20 轮零过拟合，验证 loss 降至 **`0.0819`**（正面击败 `no_tactile 0.0854`）；在 `unseen_blocks` 上 `Active MAE` 暴降 **-34.8%**（`0.004871 → 0.003177`）、过压率压至 **`10.0%`** |
| **S-04** | Module 4–6 | **`parts-sorting` 上触觉模型出现系统负向预测（`-0.015 ~ -0.020`）**：`cnn_mlp` 在零件上过压率达 `60.6%`，`force_gru` 在同一验证段（`ep8 left seg#191`）也掉至 `-0.020` | ① 核查 `seg#191` 实为**单指轻蹭误触片段**（左指 `0.00 N`、右指 `0.28 N`）；② 老架构缺少残差隔离与局部 MaxPool，导致视觉/力偏移直接拉偏平稳段输出 | ① `res_cnn_gru` 引入 Zero-Init 残差主支路 + `AvgPool+MaxPool` + `--tactile-aug`；② 数据层支持 `--min-bilateral-run 10` 过滤单指误触 | **已解决**：`res_cnn_gru` 在 `parts-sorting` 轨迹图上稳贴 `-0.001` 附近（消除漂移），且 `parts-sorting` 的 `Active MAE (0.002993)` 与 `Contact MAE (0.003687)` 均夺得**全场第一** |
| **S-05** | Module 6 | **物理力模态 vs 视觉触觉图像的跨物体互补与域外偏移**：`force_gru` 在易碎鸡蛋表现优异，但在软面包过压高、未见硬积木因力值超训练分布 2–3 倍导致过压飙至 `0.002680` | 实测法向力中位数：软面包 `-0.08`（力极弱但形变大）、鸡蛋 `-0.77`、未见硬积木 `-1.84`（OOD 大力） | ① `res_force_gru` 引入 `sign(f)·log1p(|f|)` 软压缩压住 OOD 力；② 对比 `res_cnn_gru`（纯图）vs `res_multimodal_gru`（图+力） | **已闭环验证**：`log1p` 将纯力模型未见积木过压砍半 `-47.8%`；`res_multimodal_gru` 在分布内鸡蛋夺得最优 `Norm Loss (0.0311)`；而 **`res_cnn_gru` 对硬物力值 OOD 天然免疫**，在 `unseen_blocks` 全面领跑（过压率 **`10.0%`**） |
| **S-06** | Module 6–7A | **离线开环评测 vs 闭环物理验证鸿沟**：早期仅做离线开环评测，且 MuJoCo 物理仿真目前输出高精度 12 维接触力（不含 Xense 光学三色光渲染图），无法直接测试真实视触觉图像权重 | 离线数据集不响应策略自身动作改变下一帧接触力；常规物理引擎与真实三色光视触觉存在光学域差距 | ① Module 7A 已落地官方 XTac-UMI G1 RS00 MuJoCo 闭环多刚度仿真，用 12 维物理力完成 Real-to-Sim 闭环验证；② `res_cnn_gru` 留待真机 `xensesdk` 闭环验证 | **物理力闭环已落地**（见 `docs/decisions/07_module7a_mujoco_closed_loop.md`）；视触觉真机闭环待硬件到位 |
| **S-07** | Module 7A | **离线高分 `H=4` 模型在真闭环中发生严重因果混淆（Causal Confusion）**：旧 `H=4` 模型进 MuJoCo 闭环滑落率高达 `33.3%–56.7%`（`ms_force_gru` 成功率仅 `50.0%`、`ms_res_force_gru` 仅 `26.7%`），大幅落后于 `ms_h1_force_gru (90.0%)` | ① **历史位置速度捷径在闭环反噬**：`H=4` 偷看过去 4 帧夹爪位置 `w(t-3..t)`，一进闭环便导致过冲与回弹松手滑落；② 尾部残留轻微松手帧（`D-04`）进一步放大滑落 | 实现 **`--current-state-only`（方案 2）**：屏蔽过去 3 帧夹爪位置（只留当前帧 `w(t)` 堵死速度作弊），同时保留完整 4 帧触觉序列给 GRU 提取力变化率，并搭配 `--trim-end-frames 10` | **已彻底解决滑落与因果混淆**：`cso_force_gru`（4 帧力 + 1 帧位置）闭环成功率由 **`50.0% → 90.0%`**（+40%）、滑落率由 **`33.3% → 0.0%`**（清零！刚性块 `100%`、鸡蛋 `100%`、软面包 `70%`），且离线方向准确率较 `H=1` 提升 `+13.8%`（`68.8% → 82.6%`）；`cso_res_force_gru` 滑落率亦从 **`56.7% → 0.0%`** |
| **S-08** | Module 7A | **残差主支路在 30 Hz 闭环中出现“慢漂移累加过压”**：离线表现优秀的残差结构加上 `--current-state-only` 后（`cso_res_force_gru`），滑落已清零但接触后 2 秒内接触力匀速斜坡式爬升（`1.2 N → 5.0 N`），导致损伤率达 `53.3%`（软面包 `100%` 压坏、鸡蛋 `60%` 压坏），明显逊于无残差 `cso_force_gru`（损伤 `10.0%`） | 盲目本体主支路 `base_head(w[t])` 看不到接触力，在夹爪半开稳态下会持续输出极微小的闭合偏置（如 `-0.0005/帧`）；当残差支路早停（`best_epoch=3`）未能 100% 抵消该偏置时，离线单步几乎不可见，但在 30 Hz 闭环累加 60 步即形成持续过压 | ① 闭环力控场景优先采用无盲目 `base_head` 的纯触觉门控 GRU（`cso_force_gru / h1_force_gru`），力曲线自动锁定在 `1.0–1.4 N` 零漂移；② 后续若需结合 `log1p` 软压缩冲刺软面包，直接单独给 `cso_force_gru` 加对数力压缩（不带 `base_head`） | **机理已通过闭环力学曲线实证定位**（见 `outputs/sim_eval/v2_cso_check/sim_trajectories.png`） |
| **S-09** | Module 5–6 / 7B | **闭环安全架构下的视触觉跨物体泛化验证**：纯力闭环冠军 `cso_force_gru` 在未见积木（`unseen_blocks`）上泛化偏弱（`Active MAE 0.006925` 弱于 `zero_baseline 0.006353`），且接触刹停滞后约 5 帧、轻接触硬零件易误闭（`-0.045`） | 仅依赖 12 维合力在硬物 OOD 大力与轻接触微力两极均存在灵敏度短板；而此前未将防过拟合（`S-03`）、防因果混淆（`S-07`）与无残差防慢捏（`S-08`）三项改进合并到视触觉模型 | 训练 v3 实机闭环安全视触觉模型 **`ms_cso_cnn_gru`**（`cnn_gru + H=4 + --current-state-only + --tactile-aug + --trim-end-frames 10 + dropout=0.3 + wd=1e-3`，无盲目 `base_head`） | **离线与跨物体泛化已闭环验证，就绪上实机**：20 轮零过拟合（最佳 `val_loss=0.1079` 较 `cso_force_gru` `-21.1%`）；`unseen_blocks` 全面领先 `cso_force_gru` 21%–43%（`Active MAE 0.005253` `-24.1%`、`Sign Acc 90.1%`、`Overclose -42.9%`），刹车提前约 5 帧且持握段零漂移，已归档至 `docs/results/multi_stiffness_v3_cso/` |

---

## 四、报告写作核心量化证据索引

撰写报告时可直接引用以下已归档的真实实验报告与对比图：

1. **Module 2 全量分段实测与精修前后对比**：[02_module2_grasp_segmentation.md](decisions/02_module2_grasp_segmentation.md)
2. **Module 5 单任务 `egg_grasp` 对比（`cnn_gru` 全面胜出）**：[05_module5_training_and_eval.md](decisions/05_module5_training_and_eval.md)
3. **Module 6 多刚度 + 未见物体 + 接触刹停过压完整分析**：[06_module6_cross_object_eval.md](decisions/06_module6_cross_object_eval.md)
4. **多刚度验证集报告与三面板对比图 / 轨迹叠画图**：
   - `docs/results/multi_stiffness_v1/eval_multi_stiffness_val/report.md`
   - `docs/results/multi_stiffness_v1/eval_multi_stiffness_val/metrics_comparison.png`
   - `docs/results/multi_stiffness_v1/eval_multi_stiffness_val/trajectory_comparison.png`
5. **未见物体（`unseen_blocks`）零样本泛化报告与对比图**：
   - `docs/results/multi_stiffness_v1/eval_unseen_blocks/report.md`
   - `docs/results/multi_stiffness_v1/eval_unseen_blocks/metrics_comparison.png`
   - `docs/results/multi_stiffness_v1/eval_unseen_blocks/trajectory_comparison.png`
6. **`H=1` 剥离历史速度惯性消融报告与对比图**：
   - `docs/results/multi_stiffness_v1/eval_ms_h1_force_ablation/report.md`
   - `docs/results/multi_stiffness_v1/eval_ms_h1_force_ablation/metrics_comparison.png`
7. **v2 残差防过拟合冲冠对比（`res_cnn_gru` 全面反超 `no_tactile`）**：
   - `docs/results/multi_stiffness_v2/eval_ms_v2_multimodal/report.md`
   - `docs/results/multi_stiffness_v2/eval_unseen_v2_multimodal/report.md`
   - `docs/results/multi_stiffness_v2/ms_res_cnn_gru/loss_curves.png`
8. **Module 7A MuJoCo 闭环 Real-to-Sim 实测与 `H=1` vs `H=4` 因果混淆验证**：[07_module7a_mujoco_closed_loop.md](decisions/07_module7a_mujoco_closed_loop.md)
9. **v3 闭环安全视触觉模型实测（`ms_cso_cnn_gru` 本地训练 + 跨物体泛化对比）**：
   - `docs/results/multi_stiffness_v3_cso/ms_cso_cnn_gru/loss_curves.png`
   - `docs/results/multi_stiffness_v3_cso/eval_ms_cso_cnn_gru/report.md`
   - `docs/results/multi_stiffness_v3_cso/eval_ms_cso_cnn_gru/trajectory_comparison.png`
   - `docs/results/multi_stiffness_v3_cso/eval_unseen_cso_cnn_gru/report.md`
   - `docs/results/multi_stiffness_v3_cso/eval_unseen_cso_cnn_gru/trajectory_comparison.png`
