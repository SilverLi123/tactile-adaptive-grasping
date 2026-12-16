# Module 4 技术决策：触觉抓取行为克隆策略模型

## 1. 统一多架构策略设计（`TactileGraspPolicy`）

对照 `docs/plan.md` 第 4.3 节与第 5 节的对比实验需求，Module 4 用单一模型类 `TactileGraspPolicy` 通过 `PolicyConfig.arch` 统一支持 7 种可公平对比的策略架构（涵盖 v1 基线与 v2 残差防过拟合架构）：

| 模式（`arch`） | 输入模态 | 时序融合与编码方式 | 默认可训练参数量 | 研究角色 |
|---|---|---|---:|---|
| `no_tactile` | 仅夹爪历史开合度 `(B, H, 1)` | 展平 `(B, H)` → MLP | **17,668** | 无触觉对照基线（验证触觉反馈必要性） |
| `force_gru` | 双指 12 维物理合力 + 夹爪开合度 | `LayerNorm` 投影 + 状态投影 → GRU → MLP | **121,348** | 纯物理力基线（对齐 FARM 与真机 `xensesdk`） |
| `res_force_gru` | `sign(f)·log1p(|f|)` 压缩物理力 + 夹爪 | 本体主支路 `base_head` + Zero-Init 力残差 GRU | **139,016** | 抗 OOD 力的极速物理力升级版 |
| `cnn_mlp` | 双侧触觉图 + 夹爪开合度 | 共享 `TactileEncoder` + 展平 `(B, H*160)` → MLP | **344,260** | 核心视触觉行为克隆基线 |
| `cnn_gru` | 双侧触觉图 + 夹爪开合度 | 共享 `TactileEncoder` + 单层 GRU → MLP | **390,084** | 时序视触觉基线 |
| `res_cnn_gru` | 双侧触觉图 + 夹爪开合度 | `CompactTactileEncoder`（Avg+Max 池化 + Dropout）+ Zero-Init 残差 GRU | **276,808** | 专治 CNN 过拟合与小物体稀释的纯图像升级版 |
| `res_multimodal_gru` | 双侧触觉图 + `log1p` 物理力 + 夹爪 | `CompactTactileEncoder` + 力编码 + Zero-Init 残差 GRU | **302,344** | 全能主力冲冠版（软物看图 + 脆物/硬物看力） |

## 2. 关键实现决策

1. **轻量 4 层自建 2D CNN（`TactileEncoder`）而非大型 ResNet**：
   - 输入为 **6 通道双指触觉差分图**（左指 RGB + 右指 RGB 通道拼接），分布显著不同于自然图像；
   - 4 层 `Conv2d(stride=2) + BatchNorm2d + ReLU` 配合 `AdaptiveAvgPool2d(1)` 将任意分辨率压缩为 128 维特征，参数量控制在 ~34–39 万，兼顾在 8.8k 样本上防过拟合与未来真机 30–100 Hz 实时推理低延迟。
2. **跨时间步共享 CNN 权重**：
   - 将 `(B, H, 6, h, w)` 合并为 `(B*H, 6, h, w)` 过同一编码器后再恢复 `(B, H, 128)`，保证所有历史帧特征处于同一表征空间。
3. **低维状态先投影再融合**：
   - 将 1 维 `gripper_pos` 先经 `Linear(1 -> 32) + ReLU` 投影再与 128 维触觉特征拼接为 160 维，避免本体开合度被高维触觉特征淹没。
4. **动作标准化统计内置为模型缓冲区（`register_buffer`）**：
   - Module 3 实测 `target_delta` 的 4 步标准差相差 3.3 倍（`0.00251` vs `0.00828`）。将 `action_mean` 与 `action_std` 存为模型 `buffer`，随 `state_dict` 自动保存/加载：
     - 训练阶段 `forward()` 预测标准化空间 `delta_w_norm`；
     - 推理阶段 `predict_delta()` 自动反标准化输出真实物理尺度增量 $\widehat{\Delta w}$。
5. **严格隔离的无触觉与物理力消融**：
   - `no_tactile` 模式下不构建触觉编码器且完全忽略 `tactile` 参数（单测已验证输入全零与高幅随机噪声时输出严格一致）；
   - `force_gru` / `res_force_gru` / `res_multimodal_gru` 仅在用到力时注册 `force_mean / force_std` 缓冲区（仅在训练集拟合，避免破坏旧版权重 `state_dict` 严格加载），且纯力架构训练与评测时自动跳过图像加载（`load_tactile=False`）。
6. **防闭环因果混淆解耦开关（`current_state_only` / `--current-state-only`）**：
   - 开启后屏蔽过去 `H-1` 帧夹爪开合度（仅保留当前帧 `w(t)`，彻底堵死速度惯性 Copycat 作弊），同时保留完整 `H` 帧触觉力或触觉图像序列供 GRU 提取时序接触动态；单测严格验证修改历史夹爪位置输出不变、修改历史触觉输出响应，且对旧权重 100% 向后兼容。

## 3. 单元测试验证

- `tests/test_grasp_policy.py` 与全仓库共 **78 项测试全部通过（0 warning）**，验证了全部 7 种架构的前向输出形状、全参数梯度流通、`no_tactile / force_gru` 图像隔离、`current_state_only` 零位置历史泄漏、旧权重 `state_dict` 向后兼容、任意图像分辨率兼容以及标准化缓冲区持久化一致性。
