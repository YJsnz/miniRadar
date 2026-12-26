# MiniRadar 微型雷达站

MiniRadar 是面向新生的视觉定位项目：从固定相机画面中检测车辆、识别装甲板身份、持续跟踪目标，并把车辆位置和速度显示在 8 m × 8 m 的场地地图上。项目以 [docs/MiniRadar_开发实施规范.md](docs/MiniRadar_开发实施规范.md) 为详细设计依据；当前仓库已经实现从输入、畸变矫正、双层检测、跟踪、地图定位、世界坐标卡尔曼到记录/回放/可视化的完整软件链路，并保留真实相机与实地验收边界。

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

主体模块、主程序入口和 12 个工具均已实现并接通；各工具复用主体算法，没有另写一套检测、跟踪或滤波实现。

| 目录/文件 | 职责与当前实现 |
|---|---|
| `core/`、`main.py`、`run.sh` | 配置加载校验、统一数据类型、端到端流水线、命令行入口和资源生命周期 |
| `camera/` | MindVision 工业相机（含 `libMVSDK.so` 的 ctypes 兼容层）、USB、视频、模拟输入适配器 |
| `detector/` | 旧 YOLOv5 `.pt` 双层检测、ROI 裁剪/letterbox、全图坐标还原、模拟检测器 |
| `tracking/`、`management/` | 8 维 Box Kalman、IoU 门控与匈牙利匹配、轨迹生命周期、身份稳定、遮挡和目标管理 |
| `localization/` | 内参校验、`geometry_id`、去畸变、落地点提取、单应性拟合与投影、地图坐标转换 |
| `estimation/` | 4 维世界坐标卡尔曼、马氏距离门控、预测时限、长间隔重置和异常测量处理 |
| `visualization/` | 相机叠加、俯视地图、速度箭头/历史轨迹、状态面板和可选 OpenCV 窗口 |
| `evaluation/` | 轨迹 CSV/JSONL 记录、标注视频、定位/抖动/恢复/性能指标和离线报告 |
| `config/` | 相机、模型、地图、内参、单应性、跟踪器和滤波参数；真实内参由标定工具/标定包导入，单应性模板默认无效，模拟链路另有显式标记 `simulated: true` 的几何文件 |
| `assets/weights/`、`assets/maps/` | 两个 27 赛季模型权重和 8×8 地图底图 |
| `tool/` | 12 个相机、标定、地图、检测、跟踪、滤波、录像、回放和评估工具 |
| `tests/` | 单元与模拟集成测试，覆盖规范要求的几何、跟踪、卡尔曼、生命周期、配置、记录和工具链路 |
| `docs/` | 详细架构、算法、标定、部署和工具使用说明 |

## 模型与参数文件

已从本机 27 赛季方案的 `vision/models/` 复制原始 YOLOv5 `.pt` 权重：

| 模型 | 项目路径 | 用途 | 27 赛季方案的类别/输入默认值 |
|---|---|---|---|
| 车辆模型 `car.pt` | `assets/weights/vehicle/car.pt` | 第一层检测车辆框 | `car`、`armor`、`ignore`、`watcher`、`base`；输入 `640×640` |
| 装甲板模型 `armor.pt` | `assets/weights/armor/armor.pt` | 第二层检测装甲板并输出身份类别 | `B1–B5`、`B7`、`R1–R5`、`R7`；车辆 ROI 画布 `640×640`，推理输入默认 `1280×1280` |

模型路径、格式、类别及输入尺寸记录在 [`config/detector.yaml`](config/detector.yaml)。这些权重是旧 YOLOv5 `.pt` 文件，检测适配器通过 Ultralytics 兼容层加载，支持 CPU/GPU 推理。输入尺寸与类别是 27 赛季方案的起始参数；检测器软件接口已实现，但真实场地画面上的检测率、误检率、类别稳定性和帧率仍需现场使用真实数据验证。

## 地图和坐标约定

- 地图底图：[`assets/maps/field.png`](assets/maps/field.png)，来自用户提供的科技网格图片，保持原图；图片为 1254×1254 像素，场地按横纵各 8 格解释。
- 场地物理尺寸：`8.0 m × 8.0 m`；每个大格对应 `1 m × 1 m`。
- 地图参数：[`config/map.yaml`](config/map.yaml)。屏幕像素仅用于绘制，计算和日志里的位置、速度必须使用米和米/秒。
- 相机到地图的映射使用地图选点工具采集图像点与地图点，再由单应性工具拟合并用独立点验证。必须使用独立验证点检查误差；相机挪动或图像几何变化后重新标定。

## 当前实现与验证边界

已实现并接通：配置和数据契约、相机/视频/模拟输入、畸变矫正、双层车辆/装甲板检测、ROI 坐标还原、Box Kalman、匈牙利关联、身份积累与切换、轨迹生命周期、落地点提取、单应性定位、World Kalman、异常测量门控、遮挡预测、目标管理、相机/地图界面、记录/回放/指标、主程序和 12 个工具。

没有代填、也不宣称以下需要现场完成的结果：

- 真实相机接入、曝光/设备参数和相机实际帧率；
- 真实棋盘格内参、实际重投影误差和去畸变效果；
- 实地选点得到的单应性矩阵及独立验证误差；
- 真实模型在场地画面上的检测/身份识别效果；
- 实车运动下的定位精度、速度误差、遮挡恢复时间和 ID 切换指标。

当前 `config/camera_intrinsics.yaml` 已导入序列号 `048170110020` 的真实内参（`1280×1024`，RMS 约 `0.438 px`）；`config/homography.yaml` 仍为 `valid: false`，需要完成场地选点与独立验证后才能在地图上显示真实车辆坐标。模拟链路使用独立的 `config/synthetic_camera_intrinsics.yaml` 与 `config/synthetic_homography.yaml`（显式标记 `simulated: true`），不会冒充或覆盖真实标定。

## 快速运行

安装依赖后（见 [docs/deployment.md](docs/deployment.md)），可先运行确定性模拟链路：

```bash
./run.sh --source synthetic --headless --frames 300
./run.sh --source synthetic --headless --frames 300 --record --no-annotated-video \
  --output-trajectory data/results/demo.csv \
  --output-metadata data/results/demo.json
```

不带 `--headless` 时会打开同屏相机/地图界面；按 `q` 或 `Esc` 退出。真实视频和工业相机入口：

```bash
./run.sh --source video --video data/videos/test.mp4
./run.sh --source industrial --serial <相机序列号>
```

后两者要求先完成现场标定，使 `config/camera_intrinsics.yaml` 与 `config/homography.yaml` 有效且 `geometry_id` 一致；`--source industrial` 还需要 MindVision SDK 和实际设备。当前没有把任何真实标定或现场性能结果预填进仓库。

运行自动化测试：

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
# 或在已安装 pytest 的环境：
python -m pytest -q
```

## PyQt 雷达操作界面

仓库提供 RoboMaster 赛场雷达操作台前端，布局为左侧场地地图 + 控制台、右侧真实相机画面 + 系统日志，四个区域均使用紫色边框，控制按钮为白底紫字圆角矩形。

界面行为：

- 左侧地图底图直接加载 `config/map.yaml` 指向的 `assets/maps/field.png`（仓库 8×8 场地地图）；
- 右上接入 `config/camera.yaml` 中的真实相机（当前为 MindVision，序列号 `048170110020`）；相机打开失败时直接报错，不会自动切换到模拟输入；
- 内参有效时先执行去畸变，再只加载 `config/detector.yaml` 的 `vehicle` 模型（`assets/weights/vehicle/car.pt`）并将类别过滤为 `car`；前端不加载 `armor.pt`，因此只显示车辆框和轨迹，不识别机器人编号；
- 单应性 `config/homography.yaml` 有效时，在实际 8×8 地图上叠加车辆坐标 `(X, Y) m`、速度、预测状态、历史轨迹和原始测量；
- 当前 `config/homography.yaml` 未标定时，只显示真实 8×8 地图底图和“H 未标定”提示，不伪造车辆世界坐标；
- 左下控制台：开始运行、暂停/继续、结束、重置、四点外参标定、截图、保存日志；
- 点击“四点外参标定”后会冻结当前真实相机画面并打开双视图窗口：在左侧相机画面点击地面参照点，再在右侧 8×8 m 地图点击对应位置，重复完成 4 组配对；支持滚轮缩放、右键拖动平移、撤销和清空。点击“保存并启用”会备份并写入 `config/homography.yaml`，同时立即热加载到正在运行的相机引擎；
- 控制台四点标定会在配置中显式写入 `calibration_method: field_four_point`，并提示该误差只是四点拟合误差；它不是独立验证精度，正式验收仍建议额外选取未参与拟合的验证点复核；
- 右下系统日志：记录相机连接、标定状态、检测/跟踪事件、暂停/继续和导出事件；
- 截图与日志保存到 `data/results/`。

安装依赖后启动：

```bash
python3 -m pip install -r requirements.txt
./radar_ui.sh
# 显式指定相机/曝光/输入源
./radar_ui.sh --source industrial --serial 048170110020 --exposure-us 11000 --device cpu
# 使用真实录像测试界面（不启用模拟相机）
./radar_ui.sh --source video --video data/videos/field-test.mp4
python3 radar_ui.py --fullscreen
```

可以直接在控制台完成四点外参标定并热加载，也可以继续使用 `map_point_selector` + `homography_test` 完成更多拟合点和独立验证。`config/homography.yaml` 未产生有效标定时，左侧地图只显示真实 8×8 底图，不伪造车辆世界坐标。

如果需要在本机只安装界面相关依赖，可执行：

```bash
python3 -m pip install PyQt5==5.15.10 PyQt5-Qt5==5.15.2
```

## 工具

在项目根目录运行 `./tool/launch.sh` 可打开菜单，数字 `0` 退出。也可以直接运行对应脚本：

| 工具入口 | 用途 |
|---|---|
| `tool/camera_test.sh` | MindVision 相机取流和图像预览 |
| `tool/camera_intrinsics.sh` | 棋盘格采集与相机内参标定 |
| `tool/camera_undistort.sh` | 检查去畸变结果 |
| `tool/map_generator.sh` | 生成或调整场地图 |
| `tool/map_point_selector.sh` | 选取相机图像与地图的对应点 |
| `tool/homography_test.sh` | 检查单应性映射和独立点误差 |
| `tool/detector_test.sh` | 图片、视频或 MindVision 输入上的双层检测调试 |
| `tool/tracker_test.sh` | 在确定性模拟检测上运行实际 Tracker，或回放跟踪记录 |
| `tool/kalman_debug.sh` | 使用 World Kalman 调试 Q/R/P0、异常/遮挡场景并确认保存参数 |
| `tool/video_recorder.sh` | 录制相机画面和时间信息 |
| `tool/trajectory_replay.sh` | 回放目标轨迹 |
| `tool/benchmark.sh` | 采集/解码基准，或离线轨迹定位/抖动/恢复/性能评估 |

无相机时可以先使用图片/视频输入的工具路径和模拟数据开发；以相机为输入的功能需在接入 MindVision 设备及其厂商运行库后验证。运行入口：

```bash
./tool/launch.sh
./tool/camera_test.sh --help
./tool/detector_test.sh --help
```

## 软件验证与现场验收

自动化测试覆盖：配置校验、ROI/letterbox 坐标还原、内参/去畸变尺寸、单应性正逆映射与退化点、地图坐标轴、匈牙利空矩阵/门控、身份稳定与冲突切换、Box/World 两级 Kalman 的预测更新/异常门控/变 dt/遮挡预测/协方差对称与半正定、生命周期清理、记录/回放/指标、工具链，以及带双车交叉、漏检和异常测量的确定性模拟集成链路。无真值时指标输出保持空值，不虚构绝对定位误差。

现场验收需要你使用真实设备完成并记录：相机枚举/取流与参数、棋盘格内参和去畸变检查、场地选点与独立误差、真实画面检测/身份效果、整机场地定位/速度/遮挡/ID 切换与 FPS。硬件或现场数据不足时，不把模拟结果表述为实机精度。

详细算法接口、字段、默认参数和验收边界见 [`docs/MiniRadar_开发实施规范.md`](docs/MiniRadar_开发实施规范.md)。
