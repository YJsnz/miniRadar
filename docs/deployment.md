# MiniRadar 部署与运行说明

本文说明 MiniRadar 的运行环境、依赖、MindVision 相机与模型准备、配置检查、工具启动、验证步骤和故障排查。首次标定流程见 [calibration.md](calibration.md)，全部工具参数见 [tool_manual.md](tool_manual.md)。

## 1. 部署目标与当前状态

目标部署环境：

- Ubuntu / Linux 优先，Python 3.10+。
- 无硬件开发路径：确定性模拟相机 + 模拟检测器（不依赖相机和模型权重）。
- 真实相机路径：MV-SUA133GC-T 工业相机 + MindVision SDK；另提供 OpenCV USB 相机和视频文件适配器。
- GPU 可选；CPU 模式可运行工具与模型推理，但速度需以实测为准。

当前仓库状态：

- 已实现：相机适配器（模拟、视频、USB、MindVision/ctypes 兼容层）、两级 YOLOv5 检测与 ROI 还原、模拟检测器、Box Kalman、IoU/匈牙利关联、身份与生命周期管理、内参/去畸变/落地点/单应性定位、World Kalman、目标管理、可视化、记录与评估、`main.py`、`run.sh` 和 12 个工具。
- 软件链路已通过确定性模拟与自动化测试；真实 MindVision 设备接入、真实棋盘格标定、实地选点、真实模型识别效果和实车定位/速度/FPS 没有代填，也没有宣称已验收。
- 默认配置使用确定性模拟源和显式标记 `simulated: true` 的模拟几何文件；真实视频/工业相机入口会在真实标定配置无效或几何 ID 不匹配时明确拒绝定位。

## 2. 基础环境准备

### 2.1 Python 与系统依赖

建议使用独立虚拟环境或 Conda 环境，避免污染系统 Python：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

仓库已提供 `requirements.txt` 和 `pyproject.toml`。可以直接安装 `requirements.txt`，或按用途拆分安装（真实模型推理和 PyTorch 版本需按机器环境调整）：

```bash
python -m pip install -r requirements.txt
```

所需组件如下：

| 组件 | 用途 | 说明 |
|---|---|---|
| `numpy` | 数值计算、矩阵运算 | 必需 |
| `opencv-python` | 图像处理、相机、窗口显示 | 需要 GUI 工具时使用带 HighGUI 的版本；`opencv-python-headless` 不能调用 `cv2.imshow` |
| `PyYAML` | 读取/写入配置 | 必需 |
| `torch` | YOLOv5 权重加载与推理 | 根据 CPU/GPU 环境选择官方安装命令 |
| `torchvision` | 配合 PyTorch 模型运行 | 如权重前向需要则安装与 PyTorch 匹配版本 |
| `ultralytics` | 提供旧 YOLOv5 网络层兼容实现 | 检测器通过兼容层加载旧 `.pt` 权重 |
| `scipy` | 匈牙利匹配 `linear_sum_assignment` | 跟踪关联需要 |
| `matplotlib` | `kalman_debug`、`trajectory_replay --plot` 绘图 | 使用绘图功能时安装 |
| `PySide6` 或 `PyQt5` | 可选 Qt GUI 绑定 | 当前工具主要使用 OpenCV 窗口；`tool/common/gui.py` 提供 Qt 延迟加载 |
| `pytest` | 单元/集成测试 | 开发与验收时安装 |

如不使用 `requirements.txt`，示例安装命令如下（把 PyTorch 部分替换为与机器匹配的官方安装方式）：

```bash
python -m pip install numpy opencv-python PyYAML scipy matplotlib pytest
python -m pip install torch torchvision ultralytics
```

如需无显示器服务器运行纯命令行流程，可安装 `opencv-python-headless`，但 `camera_intrinsics capture`、`map_point_selector`、`homography_test --image` 等依赖窗口的工具将无法使用。

### 2.2 目录与写权限

运行前确认项目根目录及以下目录可写：

```text
config/          # 标定与运行配置
data/calibration/
data/videos/
data/trajectories/
data/ground_truth/
data/results/
logs/
```

工具通过 `tool/common/paths.py` 解析路径：相对路径按项目根目录解释，绝对路径保持原样；配置写入采用临时文件 + 原子替换，已有文件会保留 `.bak`。

## 3. MindVision 相机部署

### 3.1 SDK 与 Python 模块

`camera/industrial.py` 通过 `import mvsdk` 使用厂商 SDK，并检查以下接口是否存在：

```text
CameraEnumerateDevice, CameraInit, CameraGetCapability, CameraSetIspOutFormat,
CameraSetTriggerMode, CameraSetAeState, CameraSetExposureTime,
CameraAlignMalloc, CameraPlay, CameraGetImageBuffer, CameraImageProcess,
CameraReleaseImageBuffer, CameraUnInit, CameraAlignFree, c_ubyte
```

部署步骤：

1. 安装与系统架构、Python 版本匹配的 MindVision Linux SDK。
2. 确保共享库 `libMVSDK.so` 可被找到；若 SDK 带 Python 模块 `mvsdk.py`，也把其目录加入 `PYTHONPATH`。
3. 在 `~/.config/shark-radar/mindvision.env` 中设置 `MINDVISION_SDK_ROOT`（或 `MVSDK_LIBRARY` 指向 `libMVSDK.so`）；工具脚本若存在 `tool/common/mindvision_env.sh` 会自动加载它，缺省时 `camera/mindvision_ctypes.py` 也会自行读取该 env 文件并搜索 `libMVSDK.so`。
4. 确认运行用户有相机设备访问权限（通常是 `/dev/video*` 或厂商设备节点，必要时配置 udev 规则）。
5. 启动脚本 `tool/*.sh` 会按需加载 `tool/common/mindvision_env.sh`（若存在），不存在时不会阻止 Python 入口启动；实际相机仍要求 SDK 能被加载。

- `camera/industrial.py` 优先使用厂商 `mvsdk`；不可用时自动切换到项目内 `camera/mindvision_ctypes.py`，按 `CameraDefine.h`/`CameraApi.h` ABI 直接调用 `libMVSDK.so`。ABI 结构与库查找已检查，但真实相机取流仍需现场连接设备验证。
- 相机封装会优先请求 BGR8；若厂商 SDK 不支持 BGR8 则退回 RGB8 并在读取时转换，单色传感器则转换为三通道 BGR 输出。
- 相机工具不连接其他品牌相机，也不会在 MindVision 初始化失败时自动切换到模拟源。

### 3.2 相机参数

默认工业相机参数在 `config/camera.yaml` 和命令行中配置：

- 曝光时间 `exposure_us`：MV-SUA133GC 允许范围 `4–32400 μs`，默认 `11000 μs`。
- 多台相机时通过 `--serial` 或 `device_serial` 指定序列号；默认 `require_single: true`，检测到多台且未指定时直接报错。
- 设备枚举不打开相机：

```bash
./tool/camera_test.sh --list
```

## 4. 模型与权重准备

仓库已提供两份 27 赛季 YOLOv5 `.pt` 权重：

| 模型 | 默认路径 | 作用 | 类别起点 |
|---|---|---|---|
| 车辆模型 | `assets/weights/vehicle/car.pt` | 第一层车辆框检测 | `car, armor, ignore, watcher, base`，默认只保留 `car` |
| 装甲板模型 | `assets/weights/armor/armor.pt` | 第二层 ROI 内装甲板与身份 | `B1–B5, B7, R1–R5, R7` |

`config/detector.yaml` 定义路径、输入尺寸、阈值和类别表：

- 当前模型格式只支持 `yolov5_pt`；其他格式会报错。
- `device: auto` 优先选择 CUDA，其次 MPS，最后 CPU；可显式指定 `cpu`、`cuda:0` 等。
- 模型类别数与配置不一致时会发出警告；正式使用前必须核对类别顺序与模型一致。
- 权重文件存在不等于已在真实场地上验证检测率、误检率或身份稳定性；部署时应运行检测测试确认真实画面上的输出。

真实模型测试示例：

```bash
./tool/detector_test.sh \
  --image data/results/test-frame.png \
  --config config/detector.yaml \
  --device auto
```

`--vehicle-model` 和 `--armor-model` 仅在需要覆盖 `config/detector.yaml` 中的路径时传入。

无图片时可先验证输入通路：

```bash
./tool/detector_test.sh --image assets/maps/field.png --view-only
```

`--view-only` 只验证读取和显示，不加载模型，也不会产生检测结果。

## 5. 配置文件部署

首次部署重点检查 `config/system.yaml` 引用的 7 个配置文件：

```text
config/system.yaml
  ├── config/camera.yaml
  ├── config/detector.yaml
  ├── config/map.yaml
  ├── config/camera_intrinsics.yaml
  ├── config/homography.yaml
  ├── config/tracker.yaml
  └── config/kalman.yaml
```

模拟链路另有独立配置：

```text
config/system.yaml → simulation
  ├── config/synthetic_camera_intrinsics.yaml
  └── config/synthetic_homography.yaml
```

检查要点：

- `config/camera.yaml`：选择 `synthetic`、`video`、`webcam` 或 `mindvision`；真实相机填写序列号/曝光，视频填写路径。
- `config/camera_intrinsics.yaml`：模板默认 `valid: false`。必须用 `tool/camera_intrinsics.sh` 完成真实标定后再使用；不得手填单位矩阵冒充标定结果。
- `config/homography.yaml`：模板默认 `valid: false`、`H: null`。必须通过选点、拟合和独立验证后确认。
- `config/map.yaml`：默认 8 m × 8 m、100 px/m、原点左下；地图底图 `assets/maps/field.png` 为 1254×1254。
- `config/synthetic_camera_intrinsics.yaml`、`config/synthetic_homography.yaml`：模拟链路使用，显式 `simulated: true`，不得作为真实标定结果。
- `config/system.yaml` 的 `localization.ground_point_offset_px`：落地点像素偏移，默认 `[0, 0]`（底边中心）。
- `config/detector.yaml`：核对权重路径、输入尺寸和类别表。
- `config/tracker.yaml`、`config/kalman.yaml`：当前参数为开发起点，需用实测轨迹调整。

配置加载异常、字段不明、几何不一致时应输出可读错误并停止；不要为了“先跑起来”而绕过几何校验。

## 6. 启动与验证流程

### 6.1 工具菜单

```bash
./tool/launch.sh
```

菜单 `1–12` 对应相机测试、内参标定、去畸变、地图生成、地图选点、单应性验证、检测测试、跟踪测试、Kalman 调试、录像、轨迹回放、性能基准；`0` 退出。也可以直接调用：

```bash
./tool/launch.sh 1 --source synthetic --frames 30 --headless
./tool/camera_test.sh --help
```

### 6.2 推荐部署验收顺序

1. **纯离线取流**：

```bash
./tool/camera_test.sh --source synthetic --frames 30 --headless
```

2. **真实相机枚举与取流**：

```bash
./tool/camera_test.sh --list
./tool/camera_test.sh --serial <序列号> --exposure-us 11000 --frames 150
```

3. **内参、去畸变、地图选点与单应性验证**：按 [calibration.md](calibration.md) 执行。
4. **模型推理测试**：使用 `tool/detector_test.sh` 在图片或视频上检查车辆框、装甲板类别和全图坐标。
5. **录像与回放**：

```bash
./tool/video_recorder.sh --source synthetic --frames 60 --fps 30 --output data/videos/synthetic.mp4 --headless
./tool/trajectory_replay.sh data/results/miniradar-trajectory.csv --plot data/results/trajectory.png
```

6. **读帧性能基准**：

```bash
./tool/benchmark.sh --source synthetic --frames 120 --output data/results/benchmark-synthetic.json
./tool/benchmark.sh --source video --input data/videos/test.mp4 --frames 300 --output data/results/benchmark-video.json
```

采集模式下 `benchmark` 报告只统计图像采集/视频解码吞吐与延迟，不包含检测、跟踪或定位算法；报告中会明确标注 `measurement_scope`。

另可对主流程记录做离线指标评估：

```bash
./tool/benchmark.sh \
  --trajectory data/results/miniradar-trajectory.csv \
  --output data/results/trajectory-evaluation.json
```

没有参考真值时，报告中的定位 RMSE/MAE/P95 会保持空值，不会虚构绝对精度。

### 6.3 完整主流程

主入口已实现：

```bash
./run.sh --source synthetic --headless --frames 300
./run.sh --source video --video data/videos/test.mp4
./run.sh --source industrial
```

模拟链路可直接运行并记录结果：

```bash
./run.sh --source synthetic --headless --frames 300 --record --no-annotated-video \
  --output-trajectory data/results/miniradar-trajectory.csv \
  --output-metadata data/results/miniradar-metadata.json
```

不加 `--headless` 时会打开相机/地图同屏窗口；按 `q` 或 `Esc` 退出。`--source video` 与 `--source industrial` 会加载真实标定配置，若 `config/camera_intrinsics.yaml` 或 `config/homography.yaml` 仍为 `valid: false`、图像尺寸不一致或 `geometry_id` 不匹配，会明确报错并拒绝定位。真实运行前请按 [calibration.md](calibration.md) 完成现场标定。

## 7. 显示与无显示器环境

- 工具中的 `--headless` 会跳过 `cv2.imshow`，适用于 Camera Test、检测测试、去畸变、录像和基准测试。
- `camera_intrinsics capture`、`map_point_selector`、`map_generator --gui`、`homography_test --image` 必须打开交互窗口，需要桌面显示环境（X11/Wayland/VNC 等）。
- 远程服务器可通过 VNC 或 X11 转发运行带窗口工具；不要在没有显示器时直接调用 HighGUI，否则会报 Qt/GTK 或 X display 错误。
- 所有工具退出时应关闭窗口、释放视频/相机句柄并刷新文件；`Ctrl+C` 在录像工具中会正常停止并返回 `130`。

## 8. 运行产物与数据管理

常用输出位置：

| 工具 | 产物 |
|---|---|
| `camera_intrinsics calibrate` | `config/camera_intrinsics.yaml`（含 `.bak`）及 `.report.json` |
| `camera_undistort` | `data/results/undistort-comparison.png` 等对照图 |
| `map_point_selector` | 默认 `config/homography.yaml` 对应点文件 |
| `homography_test` | 默认 `data/results/homography-validation.json` 与更新后的 `homography.yaml` |
| `video_recorder` | MP4 视频与同名 `.csv` 逐帧时间戳/元数据 |
| `kalman_debug` | 默认 `data/results/kalman-debug.csv`、`.parameters.json`、`.png` |
| `benchmark` | 默认 `data/results/benchmark.json`，可选逐帧 CSV |
| 主流程（`./run.sh`） | `data/results/` 下轨迹 CSV/JSONL、运行元数据 JSON、可选标注 MP4 |

建议把真实标定文件、模型版本、原始录像和评估报告单独归档并记录日期/环境。不要将私密设备配置、大体积原始视频或运行生成物随意提交到 Git。

## 9. 常见故障排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `无法加载 MindVision SDK` / 找不到 `libMVSDK.so` | 未安装厂商 SDK、未设置 `MINDVISION_SDK_ROOT`/`MVSDK_LIBRARY` 或缺少共享库 | 按第 3 节配置 SDK；ctypes 兼容层会搜索 env 文件和常见目录 |
| `检测到多台相机` | 存在多个 MindVision 设备且未指定序列号 | 使用 `--serial` 或 `config/camera.yaml` 的 `device_serial` |
| 相机打不开或权限拒绝 | 设备被占用、无 `/dev/video*` 权限 | 关闭占用程序，检查设备权限和 udev 配置 |
| 视频无法打开/解码 | 路径错误、编码器不支持、文件损坏 | 核对路径，使用 OpenCV 可解码的格式；检查 `VideoCamera` 错误信息 |
| `cv2.imshow` / Qt 报错 | 无显示环境，或安装了 `opencv-python-headless` | 使用 `--headless`，或改在有桌面的环境运行并安装带 GUI 的 OpenCV |
| 模型加载失败 | 缺少 `torch`/`ultralytics`，CUDA 不可用，`.pt` 与版本不兼容 | 先使用 `--device cpu` 验证依赖；确认权重为旧 YOLOv5 `.pt` 且类别数匹配 |
| 去畸变工具拒绝内参 | `valid` 为 false，矩阵形状/数值非法，或帧尺寸不符 | 重新检查 `camera_intrinsics.yaml` 和运行分辨率 |
| 单应性工具报几何 ID 不一致 | 选点文件与当前内参不属于同一几何档案 | 用当前内参的 `geometry_id` 重新选点并拟合 |
| `numpy`/`cv2` 出现 ABI 或导入错误 | 二进制包版本不匹配 | 在干净虚拟环境中重新安装互相兼容的 NumPy 与 OpenCV |
| 依赖导入失败（如缺 `yaml`/`scipy`/`torch`） | 未安装对应分组依赖 | 按第 2 节安装；模拟主链路至少需要 NumPy、OpenCV、PyYAML、SciPy，绘图另需 Matplotlib |

## 10. 已知限制与验收边界

- 软件主流程和界面已实现；真实硬件、真实标定和实地数据仍需使用者现场完成，模拟运行不代表真实场地验收。
- 单平面定位假设要求车辆接地点与标定平面重合；坡面、不同高度或相机移动会导致系统性误差。
- 没有真实相机、真实标定或场地数据时，只能报告软件和模拟链路验证结果；不得宣称真实定位精度、速度或 FPS。
- `config/tracker.yaml`、`config/kalman.yaml` 的数值是开发起点，必须用有代表性的实测数据调参。
- MindVision ctypes 兼容层已做 ABI 与库查找检查，但真实设备连接、曝光效果和采集稳定性待现场验证；交互 GUI 需在桌面显示环境检查。
