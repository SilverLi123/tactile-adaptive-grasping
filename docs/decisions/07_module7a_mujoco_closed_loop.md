# Module 7A 技术决策：通用闭环控制架构与 MuJoCo 多刚度自适应抓取仿真

## 1. 设计目标与解耦策略

对照 `docs/plan.md` 第 4.4 节（闭环抓取控制）与第 5 节（多刚度稳定性/防损伤/防滑落对比实验），Module 7A 在**不修改任何数据/模型/训练代码**的前提下，构建一套 Sim2Real 复用的闭环控制层与轻量化 MuJoCo 物理仿真评测环境：

- **代码隔离**：新增独立子包 `src/tactile_grasping/control/` 与 `src/tactile_grasping/sim/`，仅在推理阶段只读调用 `TactileGraspPolicy.predict_delta()`。
- **依赖隔离**：在 `pyproject.toml` 通过可选依赖组 `[project.optional-dependencies] sim = ["mujoco>=3.2.0"]` 引入 MuJoCo，不污染核心训练环境。
- **统一后端协议（`GripperBackend`）**：抽象最小 4 方法接口（`get_observation / send_target / step / close`），使当前 `MuJoCoGraspEnv` 与后续 `XenseHardwareBackend`（Module 7B）共用同一套 30 Hz 闭环控制器、历史帧缓冲、Temporal Ensembling 与安全护栏。

---

## 2. `control/` 核心实现决策

### 2.1 状态契约与训练预处理严格对齐
- 夹爪开合度统一采用归一化尺度 `gripper_pos ∈ [0.0, 1.0]`（`0=全闭, 1=全开`），双指 6 维合力拼为 `force_12d ∈ R^12`，与 TacVerse 数据集及 `TacCap-Gripper` (`xense.taccap`) 硬件协议一致。
- `ObservationHistoryBuffer` 在启动阶段采集空载样本估算静态力零偏（中位数）与无接触参考图，冷启动按与 `TactileGraspDataset` 相同的边界复制规则填充前 `H` 帧，图像差分按 `(img - ref) / 255.0` 排布为 `(H, 6, h, w)`。

### 2.2 阻抗控制器的指令锚点决策（实测关键发现）
在实测 MuJoCo 位置伺服夹爪（等效于 Xense `ImpedanceController`）闭环时验证了一个关键物理机理：
- 阻抗/位置伺服夹爪的夹持力由虚拟压入量决定：$F \approx k_p \cdot (q_{\text{meas}} - q_{\text{cmd}})$。
- 若使用 `anchor_mode="measured"`，策略在接触后输出稳态指令 `delta_w = 0` 会把目标重设为 `w_cmd = w_measured`，导致虚拟压入量瞬间归零、夹持力掉零并发生滑落；同时阻尼滞后会拖慢无接触接近速度。
- 因此默认采用 **`anchor_mode="commanded"` + 抗积分饱和（`max_tracking_lag=0.30`）**：
  - `delta_w < 0` 平稳增加虚拟压入、建立夹持力；
  - `delta_w = 0` 维持当前虚拟压入、稳定保持夹持力；
  - `delta_w > 0` 平稳减小压入、卸力防捏碎；
  - 当夹爪被硬物挡住时，`anti_windup` 限制最大跟踪滞后（同时设为 `0.30` 约对应 `~7.6 N` 上限，确保在关闭 `enable_force_guard` 做公平模型评测时不会意外掩盖盲闭/过压策略的捏碎行为）。

### 2.3 多步动作聚合与三级安全护栏
- **`ActionAggregator`**：支持 `first_step`（直接取 `chunk[0]`）与 `temporal_ensemble`（利用模型累计增量 `chunk[k] = w[t+k+1] - w[t]` 换算未来绝对目标，对重叠预测做指数衰减加权平均抑制闭环抖动）。
- **`SafetyGuard`**：依次执行 L1 步长限幅、L2 可开关的软/硬过力保护（`overforce_block` / `emergency_relief`，评测时默认关闭以暴露模型真实过压风险，实机部署强制开启）、抗积分饱和与 L3 机械行程限位。
- **`LearnedPolicyAdapter`**：通过 `load_checkpoint()` 无缝加载 `no_tactile / force_gru / cnn_mlp / cnn_gru` 任意 `best.pt`，提供显式 `force_scale` 参数用于仿真/实机力标定对齐。

---

## 3. `sim/` MuJoCo 多刚度仿真环境决策

- **官方 XTac-UMI G1 RS00 MJCF 集成（默认，`--gripper-model xtac_umi_g1`）**：
  - 通过可选依赖引入官方 MIT 协议包 `xtac-umi-description`（`XenseRobotics-AI/xtac-umi-description`，锁定于 `uv.lock`，零大体积网格入库污染），使用 `mujoco.MjSpec.attach()` 将官方 `taccap_g1_slave_rs00_{left,right}.xml` 倒挂安装于 Z 轴抬升导轨 `lift_joint`（行程 `0–0.15 m`）上方，直接复用官方多色 STL 外观、简化碰撞网格、RobStride RS00 电机参数（`kp=40, kv=2, forcerange=±3.6 N·m`）与 `0 ~ 0.5047 rad` 左右镜像耦合约束。
  - 通过 `GripperBindings` 将官方转动关节角线性归一化到 `w ∈ [0.0, 1.0]`，同时保留轻量级平行夹爪模型（`--gripper-model simple`）作为无外部资产回退选项。
- **双指 6 维局部接触力与碰撞体精修（`scene.py` / `mujoco_env.py`）**：
  - **消除内凹手指的凸包“隐形墙”**：官方 MJCF 的 `left_link_collision / right_link_collision` 为整根内凹弧形手指的单网格，MuJoCo 对其自动生成的外包凸包会在指节内侧拉出一道悬空斜墙，导致指尖硅胶垫尚未视觉贴合便提前触发接触。因此在组装 `MjSpec` 时显式关闭整指粗糙碰撞体，直接启用官方**凸形指尖硅胶垫网格** `left_link_visual_gel / right_link_visual_gel` 作为真实碰撞面，使视觉接触与物理传感 100% 一致（已新增回归测试 `test_xtac_umi_g1_contact_occurs_at_actual_gel_pad_no_ghost_hull` 锁定，首接触间隙误差 `< 4 mm`）。
  - 每物理子步（`sim_dt=0.001 s`，30 Hz 对应 33 子步）筛选目标物体与左右指硅胶垫的接触，调用 `mujoco.mj_contactForce()` 将接触力/力矩转换至各自硅胶垫局部坐标系，输出 `[fx, fy, fz, tx, ty, tz] × 2`，并全程监测子步级峰值法向力与压缩率。
- **Linux/WSL2 离屏渲染与视频抽帧**：在 `tactile_grasping.sim` 导入前默认配置 `MUJOCO_GL=egl`（未被用户显式覆盖时），屏蔽调试 `sitegroup` 以呈现干净的官方外观；支持 `--video-stride`（默认 `2`）并自动匹配输出 MP4 帧率以保证 1:1 真实倍速播放。
- **5 阶段闭环测试协议**：空载标定 → 接近闭合 → 接触刹停与调力（满足双指接触 + 动作收敛切入 `HOLDING`）→ **带 30 Hz 触觉闭环的平滑抬升与悬停** → 自动判定 `success / damaged / slipped`。

---

## 4. 实测验证结果（真实硅胶垫碰撞精修版）

1. **单元测试**：`.venv/bin/pytest -q` 全部 **73 项测试通过（0 警告）**（含全部模型线单测 + 8 项 `control/` 单测 + 8 项 `sim/` 物理、无空气缝接触回归与闭环测试）。
2. **官方 XTac-UMI G1 RS00 闭环基准实测**（`scripts/run_sim_eval.py --gripper-model xtac_umi_g1 --trials 10 --record-video --video-stride 4 --approach-mode pre_contact_assist`，关闭硬过力护栏；所有学习模型均为真实 TacVerse 权重**零样本 Real-to-Sim 闭环迁移**，已逐类抽帧核验抬升瞬间双指硅胶垫严丝合缝贴合物体；产物位于 `outputs/sim_eval/xtac_umi_g1_eval/`）：

| 策略 | 总体成功率 | 总体损伤率 | 滑落率 | 平均峰值力 (N) | `rigid_block` 成功/损伤/滑落 | `fragile_egg` 成功/损伤/滑落 | `soft_bread` 成功/损伤/滑落 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `open_loop_blind`（盲闭） | `0.0%` | `93.3%` | `6.7%` | `14.46` | `0% / 80% / 20%` | `0% / 100% / 0%` | `0% / 100% / 0%` |
| `force_threshold`（规则力控） | `100.0%` | `0.0%` | `0.0%` | `1.26` | `100% / 0% / 0%` | `100% / 0% / 0%` | `100% / 0% / 0%` |
| `ms_h1_no_tactile`（无触觉, H=1） | `33.3%` | `66.7%` | `0.0%` | `8.26` | `50% / 50% / 0%` | `30% / 70% / 0%` | `20% / 80% / 0%` |
| **`ms_h1_force_gru`（物理力, H=1）** | **`90.0%`** | **`10.0%`** | **`0.0%`** | **`1.78`** | **`100% / 0% / 0%`** | **`100% / 0% / 0%`** | **`70% / 30% / 0%`** |
| `ms_force_gru`（物理力, H=4） | `50.0%` | `16.7%` | `33.3%` | `2.53` | `60% / 0% / 40%` | `70% / 0% / 30%` | `20% / 50% / 30%` |
| `ms_res_force_gru`（残差力, H=4） | `26.7%` | `20.0%` | `56.7%` | `2.25` | `40% / 0% / 60%` | `40% / 0% / 60%` | `0% / 60% / 50%` |
| **`cso_force_gru`（4 帧力+1 帧位置, CSO）** | **`90.0%`** | **`10.0%`** | **`0.0%`** | `2.47` | **`100% / 0% / 0%`** | **`100% / 0% / 0%`** | **`70% / 30% / 0%`** |
| `cso_res_force_gru`（残差力, CSO） | `46.7%` | `53.3%` | **`0.0%`** | `4.78` | `100% / 0% / 0%` | `40% / 60% / 0%` | `0% / 100% / 0%` |

关键结论：
- **零样本 Real-to-Sim 触觉闭环优势显著**：同为 `H=1`，`ms_h1_force_gru` 相对无触觉 `ms_h1_no_tactile` 将总体闭环成功率从 **`33.3% → 90.0%`**、平均峰值力降低 **78.5%**（`8.26 N → 1.78 N`），其中刚性块与易碎鸡蛋均 **`100%` 无损抬起**、软面包达 **`70%`**，全程 **`0%` 滑落**。
- **`--current-state-only`（CSO）彻底根治 `H=4` 闭环因果混淆与滑落**：屏蔽过去 3 帧夹爪位置并保留 4 帧力序列后，`cso_force_gru` 相比旧 `ms_force_gru` 将闭环成功率从 **`50.0% → 90.0%`**、滑落率从 **`33.3% → 0.0%`**（`cso_res_force_gru` 滑落率亦从 **`56.7% → 0.0%`**），力学曲线显示接触后可主动卸力并平稳锁压在 `1.0–1.4 N`，同时离线方向准确率较 `H=1` 高出 `+13.8%`（`82.6% vs 68.8%`）。
- **发现残差主支路闭环慢漂移现象**：`cso_res_force_gru` 虽彻底消除滑落，但盲目本体主支路 `base_head(w)` 的微小闭合偏置在 30 Hz 闭环累加 60 步后导致接触力斜坡式慢爬（`1.2 N → 5.0 N`）压坏软物体；闭环控力更适合无盲目 `base_head` 的纯触觉门控 GRU 架构。
