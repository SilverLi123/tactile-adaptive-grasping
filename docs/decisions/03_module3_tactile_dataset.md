# Module 3 技术决策：触觉预处理、离线打包与 PyTorch 数据集

## 1. 为什么采用“离线打包 + 分段 `.npz` + `manifest.json`”

- **避免训练时视频解码瓶颈**：原始 Xense 视触觉视频为 `400×700×3` 的 H.264/MP4 流，训练期直接在线解码会导致 GPU（尤其是 4090D）长期空等 CPU 解码与跨盘 I/O。
- **分段存储便于多任务扩展**：每个抓取片段独立保存为 `segments/seg_XXXXX.npz`（未压缩 `uint8` 图像数组，读写快且体积远小于 `float32`），由人类可读的 `manifest.json` 统一索引。
- **双内存模式**：`TactileGraspDataset` 提供 `cache_in_memory=True`（大内存服务器全载入零 I/O）与 `cache_in_memory=False`（本地调试配合 LRU 缓存省内存）。

## 2. 触觉分辨率与空载参考帧差分设计

- **默认缩放尺寸 `128×224`**：严格保持原始 `400:700 = 4:7` 纵横比不变形，兼顾清晰保留指尖 marker 位移纹理与高效训练。
- **保留原图 + 已校验参考帧**：
  - 打包时按 Module 2 校验输出的 `reference_frame_left/right` 分别提取无接触参考帧（当 `seg.start_frame` 受力超 `0.05` 时自动回退至 LeRobot v3 官方 `metadata` 参考帧），并记录来源到 `manifest.json`。
  - 磁盘存原始 `uint8` 帧与参考帧，在线读取时根据 `use_diff=True/False` 实时输出 `(frame - ref) / 255.0 ∈ [-1, 1]` 或 `frame / 255.0 ∈ [0, 1]`，无需重新打包即可做“差分触觉 vs 原始触觉”消融对比。

## 3. 防数据泄漏与在线消融过滤

- **按 `(task_name, episode_index)` 粒度划分 `train / val`**：`assign_episode_splits()` 对每个任务取末尾 `val_ratio`（默认 20%）的整条 episode 作为验证集，杜绝同一轨迹相邻帧跨集合泄漏。
- **一次打包、在线筛选**：`manifest.json` 完整保存 `segment_type`（`object_grasp` / `lid_pinch` / `wide_contact`）与 `max_bilateral_run`；`TactileGraspDataset` 支持在线按 `allowed_segment_types`、`min_bilateral_run` 和 `trim_end_frames` 灵活筛选，无需反复解码视频。

## 4. 滑窗输入、动作标签与不平衡处理

- **输入张量**：
  - `tactile`: `(H, 6, 128, 224)`（历史 `H` 帧，左右指尖 3+3 通道拼接，段开头用首帧前向复制填充）
  - `gripper_pos`: `(H, 1)`
  - `force`: `(H, 12)`（左右双指 6+6 维力，预留消融对比）
- **标签张量**：
  - `target_delta`: `(horizon,)`，严格采样段内 `t ∈ [0, N - trim_end_frames - horizon - 1]`，确保所有标签均为真实未来增量 $\Delta w_t = w_{t+k} - w_t$，不含尾部零填充。
- **直面 Module 2 实测的 84.2% 静止帧不平衡**：
  - `compute_action_stats()` 仅基于 `gripper_pos` 向量化计算训练集动作均值、标准差与分位数（不加载图像），供 Module 4 目标标准化；
  - `compute_sample_weights()` 给 `max(|target_delta|) >= active_threshold` 的动态帧赋予更高采样权重，可直接对接 PyTorch `WeightedRandomSampler`。

## 5. 实测打包统计（`TacVerse/xtac-umi-g1-place-egg-into-tray`, Episodes 0–9）

基于 `scripts/build_dataset.py` 在全部 10 条真实鸡蛋轨迹上的实测输出（`image_size=(128, 224)`, `val_ratio=0.2`, `history_len=4`, `horizon=4`）：

- **打包概览**：
  - 处理轨迹：`10` 条 episode（`ep 0–7` 为 `train`，`ep 8–9` 为 `val`）
  - 总抓取段数：`79` 段（`train=65`, `val=14`），总帧数 `11,217` 帧
  - 段类型分布：`object_grasp: 65`，`lid_pinch: 14`
  - 参考帧来源：`segment_start: 150`，`metadata: 8`（双指合计 158 路，与 Module 2 验证结果完全一致）
  - 磁盘占用：`1854.06 MiB`（约 `1.81 GiB`，未压缩 `uint8` `.npz`，兼顾高速顺序/随机读取）
- **PyTorch 样本与动作统计（`H=4, horizon=4`）**：
  - 样本总数：`Train = 8,864`，`Val = 2,037`（合计 `10,901 = 11,217 - 79 × 4`，精确一致）
  - 单样本张量形状：`tactile (4, 6, 128, 224)`、`gripper_pos (4, 1)`、`force (4, 12)`、`target_delta (4,)`
  - 训练集 `target_delta` 统计（4 步预测）：
    - `mean`: `[-0.00037, -0.00071, -0.00101, -0.00129]`
    - `std`: `[0.00251, 0.00467, 0.00657, 0.00828]`
    - `q01`: `[-0.00971, -0.01853, -0.02537, -0.03215]`
    - `q99`: `[+0.00167, +0.00335, +0.00476, +0.00636]`
  - **动态/静止帧比例**：采用 `horizon=4` 后，动态样本（`max|dw| >= 0.001`）占比由单步的 `15.8%` 提升至 **`39.1%`**，准静止样本降至 **`60.9%`**，动作不平衡显著缓解。
  - **对 Module 4 的直接指导**：由于第 1 步与第 4 步的 `std` 相差 3.3 倍（`0.00251` vs `0.00828`），训练时应对 `target_delta` 做逐维度 z-score 标准化（`(y - mean) / std`），保证短步长和长步长获得均衡梯度。
