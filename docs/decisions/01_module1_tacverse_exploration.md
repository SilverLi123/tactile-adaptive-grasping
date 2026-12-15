# Module 1 技术决策与数据探查记录

## 1. 环境与存储布局决策

- **包管理**：采用 `pyproject.toml` + `uv` 管理 Python 3.12 依赖与 `.venv`，保证依赖可复现。
- **跨平台可配置存储布局**：
  - 代码与 `.venv` 保留在仓库目录内，保证 Git、Python 导入与小文件读写性能。
  - 数据集与缓存默认指向跨平台相对路径 `data/`（受 `.gitignore` 中 `/data/` 屏蔽），并通过环境变量 `TACTILE_DATA_ROOT`、`TACTILE_DATASETS_DIR`、`TACTILE_HF_CACHE_DIR` / `HF_HOME`（或 CLI 参数）灵活配置到外置大容量磁盘（例如 WSL2 下指向 `/mnt/d/tactile_robotics_data/`）。

## 2. 感知模态设计决策（v1 先纯触觉，架构预留视觉）

- **v1 基线仅以双侧视触觉 + 夹爪本体状态作为策略输入**：
  - 避免模仿学习中的“视觉捷径（Visual Shortcut）”，防止模型过拟合背景/光照/物体外观而忽略真实接触形变。
  - 局部接触形变与滑移规律天然具备外观不变性，更有利于在少量示教下泛化到未见物体。
- **数据层保留视觉通道扩展能力**：
  - `tacverse_loader.py` 通过 `include_rgb` 参数控制是否同步拉取腕部/头部 RGB 视频；默认 `False` 以节省下载体积。
  - 后续对比实验（纯视觉 vs 纯触觉 vs 视触觉融合）或极易碎物体的接触前预判可直接复用同一套加载接口。

## 3. TacVerse 数据读取设计决策

- **同时兼容 LeRobot v2 与 v3 目录结构**：
  - `select_sample_files()` 会自动识别 `episode_xxxxxx.parquet`（v2 单条轨迹单文件）与 `file-xxx.parquet`（v3 多条轨迹分片文件），仅按需拉取 `meta/` 与最小样本，避免下载全量数据。
  - 默认按特征键关键词（`tactile` / `tac` / `xense` / `gelsight`）筛选触觉视频通道。
- **视频解码与多 Episode 对齐**：采用 `PyAV (av)` 解码为 RGB `uint8` 数组 `(T, H, W, 3)`；针对 LeRobot v3 多轨迹拼接分片视频，`resolve_episode_video_slice()` 与 `read_episode_video_frames()` 读取 `meta/episodes/**/*.parquet` 中的 `chunk_index`、`file_index`、`from_timestamp` 与 `to_timestamp`，按时间戳精确定位并解码目标 episode 对应的视频片段。

## 4. 实测数据结构记录（`TacVerse/xtac-umi-g1-place-egg-into-tray`）

以下均来自 `scripts/explore_tacverse.py` 在真实数据上的实测输出（2026-12-15）：

- **基本属性**：
  - `codebase_version`: `v3.0`
  - `fps`: `30.0`
  - `total_episodes`: `10`，`total_frames`: `25418`（Episode 0 长 2404 帧 ≈ 80.1 s）
- **状态与动作空间（29 维 `float32`）**：
  - `observation.state` 与 `action` 共享相同的 29 维定义：
    - 左手 TCP 位姿（索引 `0–8`：`x, y, z, r1..r6`）+ **左手夹爪开合度（索引 `9`：`left_gripper.pos`）**
    - 右手 TCP 位姿（索引 `10–18`：`x, y, z, r1..r6`）+ **右手夹爪开合度（索引 `19`：`right_gripper.pos`）**
    - 头部 6-DoF 位姿（索引 `20–28`）
  - 夹爪开合度干净归一化在 **`[0.0, 1.0]`**（`1.0` 近似全开，`0.0` 全闭；Episode 0 夹持鸡蛋稳态约在 `0.25–0.35`）。
- **四路视触觉传感器（左右手各双侧指尖）**：
  - 传感器命名：`left_tactile_left`、`left_tactile_right`、`right_tactile_left`、`right_tactile_right`。
  - 每路传感器同时提供 4 种同步模态：
    1. 原始三色光+点阵视触觉视频 `observation.images.<sensor>`：`[400, 700, 3]`；
    2. **6 维合力/力矩** `observation.tactile.<sensor>.force_resultant`：`[6]`（`fx, fy, fz, tx, ty, tz`）；
    3. **二维标记点坐标** `observation.tactile.<sensor>.marker2d`：`[1400]`（700 个 marker 点的 `(x, y)` 坐标）；
    4. 标记点位移渲染视频 `observation.tactile.<sensor>.marker_move`：`[400, 700, 3]`（可视化用，后续批量下载可跳过以省一半体积）。
- **视觉同步核验（Episode 0 前 300 帧 = 前 10 s）**：
  - 右手夹爪在前 5 s 从 `0.96` 闭合至 `0.28` 夹住鸡蛋，对应 `right_tactile_left/right` 出现明显 marker 位移箭头，且像素差分能量升至 `5.05 / 3.71`；
  - 左手夹爪前 10 s 基本保持张开（`0.88–0.92`），对应左手触觉无明显位移（`diff_energy` 仅 `2.09 / 2.00`）。
  - 验证了状态轨迹、6 维力与双侧触觉视频严格时间同步，且 `force_resultant` 非常适合作为 Module 2 自动切分“有效抓取接触片段”的高精度物理依据。
