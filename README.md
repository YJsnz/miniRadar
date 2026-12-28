# MiniRadar 微型雷达站

MiniRadar 是面向新生的视觉定位项目：从固定相机画面中检测车辆、识别装甲板身份、持续跟踪目标，并把车辆位置和速度显示在 8 m × 8 m 的场地地图上。项目以 [docs/MiniRadar_开发实施规范.md](docs/MiniRadar_开发实施规范.md) 为详细设计依据；本 README 说明最终要做出的功能、模块分工、已有材料和验收要求。

## 项目要完成什么

最终需要完成一条可运行、可验证的视觉定位链路：

```text
迈德威视相机 / 视频 / 模拟输入
  → 相机畸变矫正
  → 车辆检测模型
  → 车辆区域内的装甲板检测与身份识别
  → 多目标跟踪和身份管理
  → 车辆落地点像素坐标
  → 相机图像到 8×8 m 场地的映射
  → 世界坐标位置与速度估计
  → 相机画面、实时地图、轨迹和运行状态显示
  → 数据记录、回放与评估
```

交付时应能做到：

1. **输入可替换。** 主程序可选择迈德威视工业相机、视频文件或模拟输入；视频与模拟输入用于无相机开发和复现。
2. **两级识别。** 第一模型找出车辆框；第二模型只在车辆 ROI 内识别装甲板和机器人编号。结果要还原到原始画面的像素坐标。
3. **跨帧跟踪。** 为每辆车维护稳定的 `track_id`，把它与模型给出的 `robot_id` 分开管理；处理漏检、遮挡、目标进入和离开。
4. **地图定位。** 取车辆框底边中心作为默认落地点，使用标定得到的单应性矩阵换算成以米为单位的场地坐标。场地范围为 `X=[0,8]`、`Y=[0,8]`，原点在左下角，X 向右、Y 向上。
5. **位置与速度估计。** 对每条目标轨迹使用世界坐标卡尔曼滤波，输出位置、速度、协方差以及当前是实测更新还是短时预测。
6. **实时可视化。** 同屏显示相机画面和俯视地图；相机上标出车辆框、装甲板、编号和跟踪 ID，地图上标出目标、速度方向和历史轨迹。显示 FPS、处理耗时、丢帧数及标定状态。
7. **可复现评估。** 记录带时间戳的原始测量和滤波结果，支持回放及性能统计。有真值时才计算绝对定位误差；没有真值时不得报告虚构的定位精度。
8. **可靠退出与配置。** 相机、线程、窗口和文件在退出时释放；标定配置必须带有效性和几何信息，图像尺寸、相机参数或坐标系不一致时拒绝定位，不能用单位矩阵假冒真实标定。

本项目是视觉定位工具，不负责裁判系统通信、机器人控制或比赛策略。

## 目录和模块分工

主体代码文件已按模块建好，留给学生实现。先完成可单独验证的接口和模拟链路，再接入相机与真实模型；各工具应调用主体模块，避免在工具里重复实现检测、跟踪和滤波算法。

| 目录/文件 | 学生需要完成的内容 |
|---|---|
| `core/`、`main.py` | 配置加载与检查、统一数据类型、处理流水线、命令行入口和资源生命周期 |
| `camera/` | 使用已有迈德威视实现；补全 USB、视频、模拟输入适配器和统一相机接口 |
| `detector/` | 加载双模型、车辆/装甲板推理、ROI 裁剪和坐标还原、模拟检测器 |
| `tracking/`、`management/` | 框卡尔曼、匈牙利匹配、目标生命周期、身份稳定和遮挡管理 |
| `localization/` | 相机内参、去畸变、落地点计算、单应性标定、像素与米制坐标转换 |
| `estimation/` | 世界坐标位置和速度的卡尔曼滤波、测量门控和预测状态管理 |
| `visualization/` | 相机叠加画面、8×8 地图、轨迹和状态面板 |
| `evaluation/` | 记录、回放数据格式、误差指标和离线性能统计 |
| `config/` | 相机、模型、地图、内参、单应性、跟踪器和滤波参数；真实标定数据不能预填为有效 |
| `assets/weights/`、`assets/maps/` | 已放置的两个 27 赛季模型权重和 8×8 地图底图 |
| `tool/` | 已实现的相机、标定、地图、检测、跟踪、滤波、录制和评估工具；主体算法完成后再接通相应接口 |
| `data/`、`logs/`、`tests/` | 标定/录像/轨迹/真值/结果、运行日志及测试用例 |
| `docs/` | 详细架构、算法、标定、部署和工具使用说明 |

## 模型与参数文件

已从本机 27 赛季方案的 `vision/models/` 复制原始 YOLOv5 `.pt` 权重：

| 模型 | 项目路径 | 用途 | 27 赛季方案的类别/输入默认值 |
|---|---|---|---|
| 车辆模型 `car.pt` | `assets/weights/vehicle/car.pt` | 第一层检测车辆框 | `car`、`armor`、`ignore`、`watcher`、`base`；输入 `640×640` |
| 装甲板模型 `armor.pt` | `assets/weights/armor/armor.pt` | 第二层检测装甲板并输出身份类别 | `B1–B5`、`B7`、`R1–R5`、`R7`；车辆 ROI 画布 `640×640`，推理输入默认 `1280×1280` |

模型路径、格式、类别及输入尺寸记录在 [`config/detector.yaml`](config/detector.yaml)。这些权重是原始 `.pt` 文件，不是为当前电脑编译的 TensorRT 引擎；学生需要实现/适配推理加载、预处理、后处理和类别映射。输入尺寸是 27 赛季方案中的起始参数，最终应通过本项目的检测工具和相机画面验证。复制权重不代表已完成本项目的检测器实现，也不代表模型在当前环境已推理验证。

## 地图和坐标约定

- 地图底图：[`assets/maps/field.png`](assets/maps/field.png)，基于用户提供的科技网格图片生成，已去除中央品牌文字并保持连续网格；图片为 1254×1254 像素，场地按横纵各 8 格解释。
- 场地物理尺寸：`8.0 m × 8.0 m`；每个大格对应 `1 m × 1 m`。
- 地图参数：[`config/map.yaml`](config/map.yaml)。屏幕像素仅用于绘制，计算和日志里的位置、速度必须使用米和米/秒。
- 相机到地图的映射由学生使用地图选点工具采集图像点与地图点，拟合并验证单应性。必须使用独立验证点检查误差；相机挪动或图像几何变化后重新标定。

## 已有内容与待完成边界

目前已准备好：工程目录、12 个独立工具及命令行入口、工具共用代码、迈德威视 `MV-SUA133GC-T` 相机 SDK 封装、两份模型权重、地图图片，以及全部基础 YAML 配置模板。相机工具直接使用项目的 MindVision 相机适配，不连接其他品牌相机。

阶段 A 的工程基础设施已经接通：`core/types.py` 定义统一数据接口，`core/config.py` 完成安全 YAML 加载、严格字段校验、项目路径解析和 `geometry_id` 一致性检查；`camera/synthetic.py` 提供不使用系统时钟的确定性模拟输入；`main.py` 与 `run.sh` 可以运行无相机、无模型权重的 headless 采集与封包链路。真实内参和单应性模板均保持 `valid: false`，合成几何只保存在带 `simulated: true` 标记的独立 `config/synthetic.yaml` 中。

相机与标定定位模块也已接通：`localization/` 统一实现全图去畸变、单应性拟合与独立点验证、车辆框底边中心落地点提取、像素到世界米制转换、场地边界检查和地图像素坐标转换；去畸变、单应性与地图选点工具复用这些主体实现。真实内参和单应性仍需先在实机完成标定与确认，模板不会把单位矩阵冒充有效标定。

双层检测模块也已接通：`detector/yolov5.py` 自包含加载两份旧式 YOLOv5 `.pt` checkpoint，完成 letterbox、CPU/GPU 推理与类别感知 NMS；`vehicle.py`、`armor.py` 和 `detector.py` 完成车辆检测、车辆 ROI 裁剪、装甲板身份识别及全图坐标恢复。`detector/synthetic.py` 只生成显式模拟真值，不读取真实权重，也不会与真实模型路径混用。

多目标跟踪与身份管理也已接通：`tracking/` 实现 8 维 Box Kalman、IoU 代价门控、SciPy 匈牙利分配、跨帧身份证据积累和重复身份抑制；`management/` 实现 tentative/confirmed/lost/deleted 生命周期、轨迹容器和遮挡预测管理。`track_id` 与 `robot_id` 分别管理，不能用跟踪编号冒充装甲板身份。

世界坐标状态估计也已接通：`estimation/world_kalman.py` 实现规范要求的 4 维 `[X,Y,Vx,Vy]` 卡尔曼、Joseph 协方差更新和马氏距离门控；`estimation/estimator.py` 处理遮挡仅预测、预测超时、丢失恢复重初始化和按 `track_id` 清理。`kalman_debug` 已改为直接调用该主体实现并输出估计、增益、协方差及创新诊断。

可视化、记录与评估也已接通：`visualization/` 提供相机叠加、地图目标/轨迹/速度箭头、状态面板以及只消费最新快照的 GUI 循环；`evaluation/` 原子记录原始测量、估计/预测状态、耗时、配置版本和真值来源，并计算 RMSE、MAE、P95、静止抖动、ID 切换及遮挡恢复时间。没有可信真值来源时，绝对定位误差保持 `null` 并给出不可用原因。`main.py` 的 non-headless 模式已串起完整 synthetic 在线链路；industrial 输入可显示实机检测、跟踪和地图，并在真实标定有效后自动启用定位与世界估计。采集、推理和 GUI 通过两个有界最新项队列解耦。

实机相机-地图选点工具也已与车辆检测/跟踪合并：同一窗口中左侧为地图、右侧为实时相机，后台真实 YOLOv5 检测与多目标跟踪持续运行。每次启动都从 0 点重新选点，不自动载入旧 H；本次满 4 对并计算 H 后，真实车辆框底边中心立即转换到地图并显示位置、速度与轨迹。保存的原始像素 H 可在后续 `--source industrial` 运行中启用 `raw_homography_realtime`。

`--headless` 默认仍保留阶段 A 的确定性采集/封包链路以兼容回归；追加 `--full-pipeline` 可在无窗口模式运行完整 synthetic 链路并生成评估。

当前基础链路可直接运行：

```bash
# 300 帧确定性 headless 模拟，默认写入 data/results/foundation_synthetic_frames.jsonl
./run.sh --source synthetic --headless --frames 300

# 只输出用于脚本比对的确定性 JSON 摘要，不写逐帧记录
./run.sh --source synthetic --headless --frames 300 --no-record --json

# 完整 synthetic 链路（GUI；采集/推理/GUI 异步解耦）
./run.sh --source synthetic --frames 300

# USB 工业相机实时画面；未完成真实标定时只显示检测/跟踪与标定状态
./run.sh --source industrial

# 无窗口完整链路并记录/评估
./run.sh --source synthetic --headless --full-pipeline --frames 300 \
  --record-output data/results/trace_synthetic.jsonl

# 对轨迹 JSONL 生成离线评估报告
PYTHON=.venv/bin/python ./tool/benchmark.sh \
  --records data/results/trace_synthetic.jsonl \
  --output data/results/evaluation.json

# 运行基础设施与模拟链路测试
.venv/bin/python -m pytest -q

# 真实双层 YOLOv5 推理（相机输入；离线可改用 --image 或 --video）
PYTHON=.venv/bin/python ./tool/detector_test.sh --camera --max-frames 1 --headless
```

依赖按用途分为基础、推理、GUI 和开发四组：`pyproject.toml` 的 `dependencies` 是基础组，`inference`、`gui`、`dev` 是可选组；`requirements.txt` 用同名注释分组列出与本项目 CPU 开发环境对应的固定版本。

GPU 环境使用 [`requirements-gpu.txt`](requirements-gpu.txt) 中的 CUDA 12.8
PyTorch/TorchVision。需先安装 NVIDIA 官方驱动并重启，然后运行
`./install_gpu_env.sh`；配置 `device: auto` 会自动优先 `cuda:0`。详细步骤见
[`docs/deployment.md`](docs/deployment.md)。

## 工具

在项目根目录运行 `./tool/launch.sh` 可打开菜单，数字 `0` 退出。也可以直接运行对应脚本：

| 工具入口 | 用途 |
|---|---|
| `tool/camera_test.sh` | MindVision 相机取流和图像预览 |
| `tool/camera_intrinsics.sh` | 棋盘格采集与相机内参标定 |
| `tool/camera_undistort.sh` | 检查去畸变结果 |
| `tool/map_generator.sh` | 生成或调整场地图 |
| `tool/map_point_selector.sh` | 实时相机/地图选点、计算 H，并同屏检测和定位车辆 |
| `tool/homography_test.sh` | 检查单应性映射和独立点误差 |
| `tool/detector_test.sh` | 图片、视频或 MindVision 输入上的双层检测调试 |
| `tool/tracker_test.sh` | 多目标关联与生命周期调试 |
| `tool/kalman_debug.sh` | 位置滤波与异常/遮挡场景调试 |
| `tool/video_recorder.sh` | 录制相机画面和时间信息 |
| `tool/trajectory_replay.sh` | 回放目标轨迹 |
| `tool/benchmark.sh` | 离线性能统计 |

无相机时可以先使用图片/视频输入的工具路径和模拟数据开发；以相机为输入的功能需在接入 MindVision 设备及其厂商运行库后验证。运行入口：

```bash
./tool/launch.sh
./tool/camera_test.sh --help
./tool/detector_test.sh --help
```

## 建议实施顺序与验收

1. **公共接口和模拟输入：** 定义带 `frame_id`、单调时间戳和图像几何标识的数据结构；无相机运行确定性模拟输入。
2. **相机与标定：** 验证 MindVision 取流、棋盘格内参、去畸变、标定配置保存和几何不匹配拒绝。
3. **两级模型：** 实现 `.pt` 加载、车辆检测、ROI 装甲板检测、边界处理和全图坐标还原；用图片/视频及 `detector_test` 查看结果。
4. **跟踪与身份：** 覆盖空检测、交叉目标、漏检、遮挡、重复身份和轨迹删除，确保 `track_id` 与 `robot_id` 不混淆。
5. **地图与状态估计：** 在 8×8 m 场地内验证像素到世界坐标的正反映射、边界和独立标定点误差；检查滤波预测、测量更新和变帧间隔。
6. **界面、记录和评估：** 完成相机/地图同屏显示、运行状态、数据落盘和回放；确认无真值时不输出绝对定位精度。
7. **整机验收：** 12 个工具入口可运行，模拟链路通过测试；接上真实相机后记录设备、配置、数据和实测结果，明确列出尚未验证的项目。

详细算法接口、字段、默认参数和验收边界见 [`docs/MiniRadar_开发实施规范.md`](docs/MiniRadar_开发实施规范.md)。
