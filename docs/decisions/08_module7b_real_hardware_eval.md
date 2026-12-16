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
2. **四级渐进安全机制**：
   - **L0 固件兜底**：堵转保护、温控、RS00/EL05 力矩上限由 `ImpedanceConfig.for_spec()` 与夹爪 MCU 固件强制执行。
   - **L1 软件安全护栏（真机默认开启）**：`max_close_step=0.015`、`pos_min=0.02 / pos_max=0.98`、`soft_force_limit=4.0`（阻断继续闭合）、`hard_force_limit=6.0`（主动微张卸力），配合 `commanded` 锚点防阻抗保力掉零。
   - **L2 丢帧容错与断连停机**：单帧 `None` 自动复用上一有效帧；连续失败达到 `max_consecutive_read_errors=5` 立即抛出异常安全退出并释锁。
   - **L3 优雅退出与平滑释爪**：`Ctrl-C` 或任意异常触发 `finally` 平滑张开至 `--initial-open`、`stop()`、`motor.disable()` 并释放双指传感器句柄。

---

## 3. 实验室真机泛化测试操作清单（4 步渐进上机）

> 在连接真实 XTac-UMI G1 的 Ubuntu 22.04+ 宿主机上按顺序执行（确保已安装 `xense.taccap` 与 `xensesdk`）：

### 第 1 步：零动作设备扫描（确认串口与左右手）
```bash
.venv/bin/python scripts/run_real_grasp.py --scan
```

### 第 2 步：只读传感器核验（电机不上电，10 秒核对图像朝向与力零偏）
```bash
.venv/bin/python scripts/run_real_grasp.py \
  --check-sensors \
  --side right \
  --left-sensor OP000001 \
  --right-sensor OP000002 \
  --output-dir outputs/real_eval/preflight
```
打开 `outputs/real_eval/preflight/sensor_check.png`，确认：
- 左右图均为横屏（`400×700`）且与实际左右指一致（否则加 `--swap-fingers` / 调 `--image-rotate`）；
- 用手轻捏左右指尖硅胶垫，终端对应侧 `|F_L| / |F_R|` 明显上升。

### 第 3 步：Dry-Run 实时推理验证（电机不上电，验证模型刹车反应与耗时）
```bash
.venv/bin/python scripts/run_real_grasp.py \
  --dry-run \
  --checkpoint outputs/runs/ms_h1_force_gru/best.pt \
  --policy-name ms_h1_force_gru \
  --object-name dry_check \
  --trials 1 \
  --left-sensor OP000001 \
  --right-sensor OP000002
```
用手捏压硅胶垫，确认终端打印的 `dw` 随接触力增大迅速收敛至 `0`，且 `infer < 20 ms`（满足 30 Hz 实时节拍）。

### 第 4 步：真机多物体泛化对比实验（建议顺序：硬物 → 软物 → 易碎物）
建议测试集（每物体 × 每策略跑 `5` 次，使用完全相同的初始张开度与护栏参数）：
- **刚性未见物体**：塑料瓶 / 木块 / 金属件（`--object-category unseen_rigid`）
- **软质未见物体**：空纸杯 / 海绵 / 面包（`--object-category unseen_soft`）
- **易碎未见物体**：生鸡蛋 / 圣女果 / 葡萄（`--object-category unseen_fragile`）

示例命令（替换 `--checkpoint` 依次测 `no_tactile`、`res_force_gru`、`res_cnn_gru`、`res_multimodal_gru`）：
```bash
.venv/bin/python scripts/run_real_grasp.py \
  --checkpoint outputs/runs/ms_h1_force_gru/best.pt \
  --policy-name ms_h1_force_gru \
  --object-name paper_cup \
  --object-category unseen_soft \
  --trials 5 \
  --side right \
  --left-sensor OP000001 \
  --right-sensor OP000002 \
  --approach-mode pre_contact_assist \
  --soft-force-limit 4.0 \
  --hard-force-limit 6.0 \
  --output-dir outputs/real_eval/generalization_v1
```
每轮提示进入 `HOLDING` 后，提起夹爪或轻拉物体测试抗滑，按 `ENTER` 平滑释放并输入实测结果（`s` 成功 / `d` 压坏 / `l` 滑落 / `f` 失败），脚本会自动追加 `real_eval_log.jsonl` 并实时刷新 `real_eval_summary.md` 对比表。

---

## 4. 离线 Mock 验证状态

- 新增纯软件 Mock 单测 `tests/test_xense_backend.py`（10 项测试，全程不触碰物理硬件），覆盖设备扫描、BGR→RGB 与竖转横旋转、`dry_run` 禁使能电机、`swap_fingers`、力模型免读图加速、丢帧容错与断连中止、`res_force_gru / res_cnn_gru / res_multimodal_gru`（含 `current_state_only`）端到端闭环，以及 JSONL 日志与报告生成。
