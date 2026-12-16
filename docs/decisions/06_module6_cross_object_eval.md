# Module 6 技术决策：多模型统一离线评估与跨物体泛化对比

## 1. 设计目标

对照 `docs/plan.md` 第 5 节实验设计（多刚度对比、有无触觉消融、未见物体泛化评估），Module 6 提供一套与训练循环解耦的统一评测与出图框架：

- **同一份考卷公平对比**：`compare_checkpoints()` 自动从多个 `best.pt` 校验共享的 `history_len / horizon`，在同一 `TactileGraspDataset` 划分上依次评测，并自动附上 `zero_baseline` 下界。
- **单次前向同时输出整体与按任务明细**：`evaluate_by_task()` 按 `manifest.json` 的 `task_name` 切分预测结果，无需重复前向即可输出总体得分与各刚度物体（鸡蛋、软面包、刚性零件）的独立得分。
- **原生支持未见物体泛化测试**：对独立打包的未见物体数据集（如 `unseen_blocks`、`--val-ratio 0.0`），传入 `--split all` 即可评测零样本跨物体泛化表现。

## 2. 标准化输出产物

`scripts/evaluate.py` 每次评测自动生成 4 项可直接用于实验报告的产物：
1. `report.md`：包含总表与按物体拆分表的 Markdown 报告；
2. `report.json`：严格合规 JSON（将 Zero Baseline 的 `NaN` loss 转为 `null`）便于后续制图或汇总；
3. `metrics_comparison.png`：多模型 `Active-Frame MAE` 与 `Active-Frame Sign Accuracy` 分组柱状对比图；
4. `trajectory_comparison.png`：每个任务选取代表性抓取段，将人类真实曲线与所有候选模型预测曲线叠画在同一坐标系中，直观对比接触响应速度、刹停精度与稳态稳定性。

## 3. 实测多刚度与未见物体评测记录（待运行填充）

> 待在 4090D 服务器（或本地）完成 `multi_stiffness` 三组模型训练并运行 `scripts/evaluate.py` 后，记录真实同分布多刚度对比结果与 `unseen_blocks` 未见物体泛化结果。
