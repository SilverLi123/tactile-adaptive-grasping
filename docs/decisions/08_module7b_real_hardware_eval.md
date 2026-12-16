# Module 7B 技术决策与真机泛化实测指南（Xense XTac-UMI G1）

## 1. 设计目标与架构解耦

Module 7B 将 Module 7A 的通用闭环控制层（`ClosedLoopGraspController`）对接至真实 **Xense XTac-UMI G1 电动 Follower 夹爪** 与 **双侧视触觉传感器**，用于开展未见物体（不同刚度、脆性、尺寸）的真机泛化对比实验，同时保持与模型训练线（`data/`、`models/`、`train/`）**零代码耦合**：

- **硬件后端（`src/tactile_grasping/control/xense_backend.py`）**：实现 `GripperBackend` 协议，内部封装 `xense.taccap`（`scan_grippers / FollowerGripper / ImpedanceConfig.for_spec / ImpedanceController / snapshot`）与 `xensesdk`（`Sensor.create / OutputType.Rectify / OutputType.ForceResultant`）。
- **实验记录与汇总（`src/tactile_grasping/control/real_eval.py`）**：每轮自动保存 `.npz` 原始轨迹与双面板曲线图，采用防崩溃追加式 `real_eval_log.jsonl`，实时刷新按“策略 × 物体”分组的 `real_eval_summary.md / .json`。
- **全架构即插即用**：`LearnedPolicyAdapter` 自动适配模型线全部 7 种架构（`no_tactile`、`force_gru`、`res_force_gru`、`cnn_mlp`、`cnn_gru`、`res_cnn_gru`、`res_multimodal_gru`，含 `current_state_only=True`），且对不需要图像的策略自动跳过 `Rectify` 读图以保障 30 Hz 实时性。

---

## 2. 真机对接关键防坑设计

1. **视触觉图像色彩与朝向对齐（极其关键）**：
   - `xensesdk` 的 `OutputType.Rectify` 默认返回 **`(700, 400, 3)` 竖屏 BGR**，而 TacVerse 训练数据为 **`(400, 700, 3)` 横屏 RGB**（缩放至 `128×224`）。
   - `preprocess_xense_rectify()` 默认开启 `bgr_to_rgb=True` 与 `image_rotate="auto_ccw90"`（自动将 `H > W` 竖图逆时针旋转 90° 对齐横屏），并通过 `--check-sensors` 输出 `sensor_check.png` 供上机前 10 秒肉眼确认左右指编号与图像朝向（若左右相反可加 `--swap-fingers`，若方向倒置可切 `--image-rotate auto_cw90` 或 `180`）。
2. **四级渐进安全机制（含代码审查安全加固）**：
   - **L0 固件兜底**：堵转保护、温控、RS00/EL05 力矩上限由 `ImpedanceConfig.for_spec()` 与夹爪 MCU 固件强制执行；自动设备发现严禁回退到 `Leader` 设备，只允许显式匹配 `Follower/Slave`。
   - **L1 软件安全护栏与三层 `NaN/Inf` 拦截（真机默认开启）**：
     - 传感器接入层、历史缓冲层、`SafetyGuard` 三层全部校验 `np.isfinite`，杜绝 IEEE-754 下 `NaN >= soft_force_limit` 返回 `False` 绕过护栏；
     - `extract_snapshot_position()` 拒绝明显超出归一化 `[0, 1]` 的原始读数（如未转换的 mm 单位），防止静默裁剪为全开；
     - 过力护栏默认开启（`max_close_step=0.015`、`pos_min=0.02 / pos_max=0.98`、`soft_force_limit=4.0`、`hard_force_limit=6.0`），配合 `commanded` 锚点防阻抗保力掉零。
   - **L2 丢帧即刻锁停与断连中止**：一旦发生读帧失败或非有限力值，后端将观测标记为 `is_stale=True`；`ClosedLoopGraspController` 与 `SafetyGuard` 立即将本步增量清零（`stale_obs_hold`，**绝不在盲帧上继续闭合**），且默认连续失败 `3` 帧（`<= 100 ms`）即硬中止。
   - **L3 异常退出零动作急停**：`XenseHardwareBackend.__exit__` 在异常退出时强制以 `emergency=True` 进入清理（**绝不发送自动张开指令**，直接 `stop() → motor.disable() → close() → release()`）；`run_real_grasp.py` 捕获 `Ctrl-C` / 异常后先停闭不动，由操作员托住物体后再手动决定是否输入 `o` 缓慢张开。
   - **L4 上机自检与 30 Hz 实时监控**：`check` 命令内置只读 `probe_xense_sdk_compatibility()` 探针、6 维力与 `[0, 1]` 开度范围核验；`dry` / `run` 自动并排打印模型训练期 `force_mean / force_std` 与端到端单步总耗时 `loop_ms (mean / p95 / max)` 及 30 Hz 超时计数。

- **硬件配置与预设（`src/tactile_grasping/control/presets.py`）**：将固定硬件参数持久化至 `configs/real_hardware.yaml`（`--config` / `init` 向导），自动扫描 `outputs/runs/**/best.pt` 读取模型架构元信息，并内置 6 类常见刚度物体预设与推荐力护栏。
- **同步诊断采集（`DiagnosticRecorder`）**：开启诊断采集后（默认开启，支持 `--record-data / --no-record-data` 或交互开关），每轮自动保存：
  1. `diagnostics/<trial_id>_diag.npz`：与 Module 3 数据集字段同构，包含原始/去偏双指 6 维力、力零偏、模型完整多步预测 `raw_chunks (T, horizon)`、安全护栏标记、以及 `128×224 uint8` 双指触觉图像与无接触参考图（支持事后将同一段真实接触数据离线回放给任意其他模型做横向诊断）；
  2. `diagnostics/<trial_id>_keyframes.png`：自动抽取“起点 → 接触瞬间 → 峰值受力 → 结束/保持” 4 个关键帧，拼出左右触觉图 + `|img - ref|` 差分热力图 + 动作/力读数，一键定位失败根因。

---

## 3. 实验室真机泛化测试操作清单

> 在连接真实 XTac-UMI G1 的 Ubuntu 22.04+ 宿主机上运行（确保已安装 `xense.taccap` 与 `xensesdk`）。

### 方式 A：零参数交互菜单（推荐，全程数字点选、无需记参数）
```bash
.venv/bin/python scripts/run_real_grasp.py
```
按菜单顺序依次操作即可：
1. 选 `[6]` 创建 `configs/real_hardware.yaml`（自动扫夹爪、填一次左右传感器 SN，之后永久复用）；
2. 选 `[2]` 只读核验传感器（电机不上电，检查 `preflight/sensor_check.png` 朝向与受力）；
3. 选 `[3]` Dry-Run 推理测试（电机不上电，用手捏硅胶垫看模型 `raw_dw` 刹车与推理耗时）；
4. 选 `[4]` 开始真机泛化实验：自动列出 `outputs/runs/**/best.pt` 与 6 类预设物体，每组测完无需重连即可直接切换下一模型或下一物体，结束后自动刷新 `real_eval_summary.md` 与诊断关键帧图。

### 方式 B：极简短子命令（自动读取 `configs/real_hardware.yaml`）
```bash
.venv/bin/python scripts/run_real_grasp.py init
.venv/bin/python scripts/run_real_grasp.py scan
.venv/bin/python scripts/run_real_grasp.py check
.venv/bin/python scripts/run_real_grasp.py dry -m ms_h1_force_gru
.venv/bin/python scripts/run_real_grasp.py run -m ms_h1_force_gru -p paper_cup -n 5 --record-data
.venv/bin/python scripts/run_real_grasp.py report
```

---

## 4. 离线 Mock 验证状态

- 新增纯软件 Mock 单测 `tests/test_xense_backend.py`（12 项测试，全仓共 **90 项通过、0 警告**），全程不触碰物理硬件，覆盖设备扫描、BGR→RGB 与竖转横旋转、`dry_run` 禁使能电机、`swap_fingers`、力模型免读图加速、丢帧容错与断连中止、`res_force_gru / res_cnn_gru / res_multimodal_gru`（含 `current_state_only`）端到端闭环、YAML 配置与自动模型发现，以及 `DiagnosticRecorder`（`_diag.npz` + `_keyframes.png`）和汇总报告生成。
