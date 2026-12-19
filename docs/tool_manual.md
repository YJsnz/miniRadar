# MiniRadar 工具手册

MiniRadar 提供 12 个工具入口，覆盖相机调试、标定、地图、检测、跟踪、卡尔曼调试、录像、回放和性能基准。本文按当前代码实现说明每个工具的参数、操作方式、输出和现状；完整标定流程见 [calibration.md](calibration.md)，部署环境见 [deployment.md](deployment.md)。

## 1. 通用使用约定

### 1.1 启动方式

交互菜单：

```bash
./tool/launch.sh
```

直接运行指定编号并转发参数：

```bash
./tool/launch.sh 1 --source synthetic --frames 30 --headless
```

每个工具也可以直接调用脚本或查看帮助：

```bash
./tool/camera_test.sh --help
./tool/detector_test.sh --help
```

### 1.2 脚本行为

- 每个 `tool/*.sh` 都会自行定位项目根目录、切换到根目录、设置 `PYTHONPATH`，因此可从任意工作目录启动。
- 脚本默认使用 `python3`，可通过环境变量覆盖：

```bash
PYTHON=/path/to/venv/bin/python ./tool/camera_test.sh --source synthetic --frames 10 --headless
```

- 脚本会在 `tool/common/mindvision_env.sh` 存在时加载它来配置 MindVision SDK 路径；文件缺失时仍可进入 Python，`camera/mindvision_ctypes.py` 会自行读取 `~/.config/shark-radar/mindvision.env`、`MINDVISION_SDK_ROOT`/`MVSDK_LIBRARY` 并搜索 `libMVSDK.so`。
- 配置相对路径统一按项目根目录解析；绝对路径保持原样。
- YAML 配置写入使用原子替换；覆盖已有配置前会生成 `.bak` 备份。
- 当前工具窗口主要由 OpenCV HighGUI 实现；交互窗口需要可用显示环境，不支持显示时使用各工具提供的 `--headless`（仅对支持的工具有效）。

### 1.3 退出码约定

| 退出码 | 含义 |
|---|---|
| `0` | 成功完成 |
| `1` | 结果有效阈值未通过或输入不足（如内参 RMS 超限、单应性对应点少于 4 组） |
| `2` | 参数、配置、设备、模型或运行时错误 |
| `130` | `video_recorder` 收到 `Ctrl+C` 后正常停止 |

## 2. 工具菜单总览

| 编号 | 脚本 | 当前定位与状态 |
|---|---|---|
| 1 | `tool/camera_test.sh` | 相机枚举、取流、元数据与平均帧率测试；已实现 |
| 2 | `tool/camera_intrinsics.sh` | 棋盘格采集、内参求解与报告；已实现 |
| 3 | `tool/camera_undistort.sh` | 原图/去畸变对照与网格检查；已实现 |
| 4 | `tool/map_generator.sh` | 米制网格地图生成与 GUI 预览；已实现 |
| 5 | `tool/map_point_selector.sh` | 图像/地图双视图选点、拟合预览与保存；已实现 |
| 6 | `tool/homography_test.sh` | H 拟合、独立点误差与点击投影检查；已实现 |
| 7 | `tool/detector_test.sh` | 两级检测器与输入预览；已接通 `Detector` |
| 8 | `tool/tracker_test.sh` | 在确定性模拟检测上运行实际 Tracker，或回放导出记录；已实现 |
| 9 | `tool/kalman_debug.sh` | 使用实际 WorldKalman 调试 Q/R/P0、异常/遮挡并确认保存；已实现 |
| 10 | `tool/video_recorder.sh` | 原始视频与逐帧时间戳录制；已实现 |
| 11 | `tool/trajectory_replay.sh` | CSV/JSON/JSONL 轨迹摘要、绘图与逐帧回放；已实现 |
| 12 | `tool/benchmark.sh` | 采集/解码吞吐基准，或离线轨迹指标评估；已实现 |

## 3. 相机与标定工具

### 3.1 相机取流测试：`camera_test.sh`

用途：枚举 MindVision 设备、打开取流、打印相机元数据并统计平均帧率。

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--list` | 关 | 只枚举设备并输出 JSON，不打开相机 |
| `--source {mindvision,synthetic}` | `mindvision` | 显式选择设备或离线演练源；失败时不会自动切换 |
| `--serial <SN>` | 无 | 多台 MindVision 相机时指定序列号 |
| `--exposure-us <int>` | `11000` | 曝光时间，范围 4–32400 μs |
| `--frames <int>` | `150` | 采集帧数；`0` 表示按 `q`/`Esc` 退出 |
| `--timeout-ms <int>` | `1000` | 取帧超时 |
| `--headless` | 关 | 不打开预览窗口 |
| `--save-config <PATH>` | 无 | 原子写入与 `config/camera.yaml` 兼容的配置（保留其他既有字段和 `.bak`） |

示例：

```bash
./tool/camera_test.sh --list
./tool/camera_test.sh --source synthetic --frames 30 --headless
./tool/camera_test.sh --serial 0123456789 --exposure-us 11000 --frames 150
```

输出与行为：

- 控制台打印 `camera.get_metadata()` JSON（设备名、序列号、输出格式、图像尺寸、曝光、模拟标记等）和平均采集 FPS。
- 预览窗口叠加来源、帧号、平均 FPS；按 `Q`/`Esc` 提前退出。
- `--frames 0` 与 `--headless` 且 `source=synthetic` 的组合会被拒绝（需要有限帧数）。
- `--save-config` 会把 `source`、`serial`、`timeout_ms` 以及 `mindvision.exposure_us/device_serial/timeout_ms` 写入目标 YAML；若目标已存在则保留其他字段，并通过 `CameraConfig` 校验后原子写入和生成 `.bak`。

### 3.2 相机内参标定：`camera_intrinsics.sh`

用途：从 MindVision 采集棋盘格图片，或从图片目录求解 `K/D`、重投影误差和 `geometry_id`。

子命令 `capture`：

```bash
./tool/camera_intrinsics.sh capture \
  --output data/calibration/intrinsics \
  --columns 8 --rows 6 --square-mm 25.0 \
  --max-samples 40 --exposure-us 11000 \
  --serial <SN> --lens "<镜头>" --focus "<对焦>"
```

- 必填：`--columns`（横向内角点数）、`--rows`（纵向内角点数）、`--square-mm`（实测方格边长 mm）。
- 预览时自动检测棋盘格；按 `Space` 保存有效帧，按 `Q`/`Esc` 结束；未检测到完整角点的帧不会保存。
- 输出 `view_XXXX.png` 和 `camera_metadata.json`。
- 需要图形显示环境，无 `--headless` 模式。

子命令 `calibrate`：

```bash
./tool/camera_intrinsics.sh calibrate \
  --images data/calibration/intrinsics \
  --columns 8 --rows 6 --square-mm 25.0 \
  --output config/camera_intrinsics.yaml \
  --max-rms-px 2.0
```

- 自动筛选图片（无法读取、分辨率不一致、未检测到完整棋盘格的图片记入 `rejected_images`）。
- 至少 3 张有效图，建议 20 张以上；求解结果写 YAML、同名 `.report.json` 和 `.bak`。
- 输出 `K`、`D`、`K_new`（默认等于 `K`）、`rms_px`、`reprojection_rms_px`、逐图误差、`geometry_id`。
- RMS 不超过阈值时 `valid: true` 且返回 `0`；超限时返回 `1`。`physical_validation_confirmed` 仍需人工验证后确认。

### 3.3 去畸变检查：`camera_undistort.sh`

用途：对比原始图像和去畸变结果，验证内参文件与图像尺寸是否匹配。

输入源二选一：

- `--input <图片>`：处理单张图片；
- `--camera`：从 MindVision 实时取流。

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--intrinsics <PATH>` | `config/camera_intrinsics.yaml` | 内参 YAML |
| `--serial <SN>` | 无 | 实时相机序列号 |
| `--exposure-us <int>` | `11000` | 实时曝光 |
| `--output <PATH>` | `data/results/undistort-comparison.png` | 并排对照图输出 |
| `--frames <int>` | `1` | 实时模式处理帧数 |
| `--grid` | 关 | 在两侧图像叠加检查网格 |
| `--headless` | 关 | 不显示窗口，只写结果 |

示例：

```bash
./tool/camera_undistort.sh --input data/calibration/intrinsics/view_0001.png --grid --headless
./tool/camera_undistort.sh --camera --serial <SN> --frames 5 --grid
```

检查行为：

- 拒绝 `valid != true`、`K/K_new` 不是有限 3×3、`D` 不是 5 个有限值或 `image_size` 非法的配置。
- 当前帧尺寸与 `image_size` 不一致时直接报错。
- 输出为左右拼接的对照图；实时模式多帧会覆盖同一输出文件。

## 4. 地图与单应性工具

### 4.1 地图生成：`map_generator.sh`

用途：按米制尺寸生成俯视网格地图 PNG，并可选更新 `config/map.yaml`。

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--width-m` | `8.0` | 场地宽（米） |
| `--height-m` | `8.0` | 场地高（米） |
| `--pixels-per-meter` | `100` | 比例尺 |
| `--grid-m` | `1.0` | 网格间距（米） |
| `--output` | `assets/maps/field.png` | 输出地图路径 |
| `--write-config` | 关 | 同步写入完整字段的 `config/map.yaml`（保留 `.bak`） |
| `--gui` | 关 | 打开滑块预览，`S` 确认、`Q`/`Esc` 取消 |

示例：

```bash
./tool/map_generator.sh --width-m 8 --height-m 8 --pixels-per-meter 100 --grid-m 1 --output data/results/field-grid.png
./tool/map_generator.sh --gui
```

注意：

- 默认输出路径是项目已有底图 `assets/maps/field.png`；除非确定要替换，否则显式指定新路径。
- `--write-config` 写入 `schema`、`image`、`width_m`、`height_m`、`grid_cells`、`pixels_per_meter`、`grid_m`、`origin`、`x_axis`、`y_axis`，与主程序读取的字段一致。

### 4.2 地图对应点选择：`map_point_selector.sh`

用途：左侧显示相机图像、右侧显示俯视地图，成对点击地面点并保存图像像素到世界坐标的对应关系。

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--image <PATH>` | 必填 | 用于选点的相机图像 |
| `--map <PATH>` | 无 | 俯视地图 PNG；缺省时临时生成网格 |
| `--width-m` | `8.0` | 场地宽（米） |
| `--height-m` | `8.0` | 场地高（米） |
| `--pixels-per-meter` | `100` | 临时地图比例尺 |
| `--geometry-id` | 空 | 绑定内参档案 ID，应填写 `camera_intrinsics.yaml` 的值 |
| `--output` | `config/homography.yaml` | 对应点输出 YAML |

交互操作：

- 左键在图像上选点，再左键在右侧地图点对应位置。
- 滚轮缩放当前侧视图；右键按住拖动平移。
- `Z` 撤销最后一点；`R` 清空全部点。
- `S` 结束并保存；`Q`/`Esc` 也会结束并在点数足够时保存。
- 达到 4 组点后，界面显示当前 H 拟合内点数与平均内点误差预览；预览不替代独立验证点报告。

输出：

- 至少需要 4 组点；不足时返回 `1` 且不写文件。
- 写入 `schema: miniradar.homography.v1`、`valid: false`、`validation_confirmed: false`、`geometry_id`、`transform: image_px_to_world_m`、`image_size`、`map_size`、`correspondences`、`validation_points: []` 和提示说明。
- 该工具只保存对应点，不拟合并验证 `H`；需继续运行 `homography_test.sh`。

### 4.3 单应性验证：`homography_test.sh`

用途：用已保存的对应点拟合 `H`，计算独立验证点误差，并可选交互点击图像查看世界坐标。

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config <PATH>` | `config/homography.yaml` | 包含 `correspondences` 的输入配置 |
| `--intrinsics <PATH>` | 无 | 可选内参 YAML，用于核验/继承 `geometry_id` |
| `--point U V X Y` | 无 | 追加独立验证点，可重复；像素坐标与实测世界米 |
| `--ransac-threshold-m` | `0.05` | RANSAC 阈值（米） |
| `--max-error-m` | 无 | 最大独立验证误差限制（米） |
| `--confirm` | 关 | 人工确认将标定标记为有效 |
| `--image <PATH>` | 无 | 打开图片窗口，左键查看投影世界坐标 |
| `--report <PATH>` | `data/results/homography-validation.json` | 验证报告输出 |
| `--output <PATH>` | `config/homography.yaml` | 更新后的单应性 YAML |

示例：

```bash
./tool/homography_test.sh \
  --config config/homography.yaml \
  --intrinsics config/camera_intrinsics.yaml \
  --point 180 610 0.5 0.5 \
  --point 1080 640 7.5 0.5 \
  --ransac-threshold-m 0.05 \
  --max-error-m 0.08 \
  --confirm \
  --report data/results/homography-validation.json \
  --output config/homography.yaml
```

行为说明：

- 4 组点直接求解，多于 4 组使用 RANSAC；要求 `H` 为有限满秩 3×3 且至少 4 个内点。
- 独立验证点优先来自 YAML 的 `validation_points`，再追加 `--point`。
- 仅当存在验证点、指定 `--confirm` 且不超过 `--max-error-m`（如提供）时，才写 `valid: true` 与 `validation_confirmed: true`。
- 报告包含 `H`、内点索引、逐点参考/预测坐标、误差、是否在场地内、平均/最大误差、几何 ID。
- 工具会把带误差的验证结果写回 `validation_points`；再次以该文件为输入时能够识别 `reference_xy_m` 并重新验证。仍建议单独归档原始独立验证点，便于审计。

## 5. 检测、跟踪与估计工具

### 5.1 检测器测试：`detector_test.sh`

用途：在图片、视频或 MindVision 实时流上验证取图或两级 YOLOv5 检测。

输入源三选一：

- `--image <PATH>`
- `--video <PATH>`
- `--camera`（MindVision，可用 `--serial`、`--exposure-us`）

检测参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | `config/detector.yaml` | 检测器配置 |
| `--vehicle-model` | 读取配置 | 可选覆盖第一层车辆权重路径 |
| `--armor-model` | 读取配置 | 可选覆盖第二层装甲板权重路径 |
| `--device` | `auto` | `auto`、`cpu`、`cuda:0` 等 |
| `--view-only` | 关 | 只验证输入与显示，不加载模型 |
| `--headless` | 关 | 不显示窗口 |
| `--max-frames` | `300` | 视频/相机最大处理帧数 |

示例：

```bash
./tool/detector_test.sh --image assets/maps/field.png --view-only
./tool/detector_test.sh \
  --image data/results/test.png \
  --config config/detector.yaml \
  --device cpu \
  --headless
```

说明：

- 执行检测时默认使用 `config/detector.yaml` 中的权重路径、类别表、输入尺寸和阈值；只有需要换模型时才传 `--vehicle-model`/`--armor-model`。
- 工具调用 `Detector.from_config`，结果通过 `DetectionResult` 输出，并在窗口中绘制车辆框、装甲板框、`robot_id`、置信度和 `SIMULATED DETECTIONS`（模拟时）。
- 前提是已安装 PyTorch/Ultralytics 且权重可用；`--view-only` 可用于排除模型依赖问题。模型软件适配可运行不等于真实场地识别效果已验收。

### 5.2 跟踪器测试：`tracker_test.sh`

用途：回放跟踪器导出的逐帧记录；`--demo` 会在确定性模拟检测上运行实际 `tracking.Tracker`（Box Kalman + 匈牙利关联 + 生命周期 + 身份管理），用于检查预测框、匹配代价和丢失轨迹。

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `input`（位置参数） | 无 | CSV、JSON 或 JSONL 跟踪记录 |
| `--demo` | 关 | 运行确定性模拟检测 + 实际 Tracker；结果为模拟 |
| `--frames` | `60` | `--demo` 的帧数 |
| `--width`、`--height` | `1280×720` | 回放画布尺寸 |
| `--interval-ms` | `40` | 逐帧刷新间隔 |
| `--dropout-every` | `0` | 模拟检测器每 N 帧漏检一次，0 关闭 |
| `--noise-px` | `0.0` | 模拟检测框像素抖动幅度 |
| `--output <JSONL>` | 无 | 将 `--demo` 诊断记录逐帧写入 JSONL |
| `--headless` | 关 | 只打印逐帧摘要，不显示窗口 |

输入字段：

- 帧/行：`frame_id`；JSON 可用顶层列表，或 `{"frames": [...]}`。
- 每个目标：`track_id`、`robot_id`、`bbox_xyxy`（JSON 数组或 JSON 字符串）或 `x1,y1,x2,y2`。
- 可选诊断字段：`matched_this_frame`、`age`、`missed_time_s`、`association_cost`。
- 也支持行内嵌套 `tracks` 或 `detections` 列表。

示例：

```bash
./tool/tracker_test.sh --demo --frames 80 --dropout-every 15 --noise-px 2 --headless
./tool/tracker_test.sh --demo --frames 80 --output data/results/tracks-demo.jsonl
./tool/tracker_test.sh data/results/tracks.csv --headless
```

状态说明：

- `--demo` 使用 `camera.synthetic` 与 `SyntheticDetector`，并在每条记录中保留 `matched_this_frame`、`missed_time_s`、`association_cost`、`lifecycle` 等诊断字段；输出为明确的模拟结果。
- 文件模式可直接读取主流程写出的 `miniradar-trajectory.csv`，也可读取工具导出的 JSONL；文件模式没有源画面时在黑色背景上绘制并标注 `No source image attached`。
- 框颜色区分匹配/未匹配（绿/橙），标签显示 `track_id`、`robot_id`、丢失时间和关联代价。

### 5.3 卡尔曼调试：`kalman_debug.sh`

用途：生成带噪声、遮挡和异常值的二维模拟轨迹并运行实际 `WorldKalmanFilter`，绘制参考/原始/估计与诊断曲线；或读取已有 CSV 审阅，按需应用滤波并确认保存 Q/R/P0。

模式二选一：

- `--simulate`：生成确定性模拟 CSV；
- `--input <CSV>`：读取已有轨迹 CSV。

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--frames` | `300` | 模拟帧数（至少 2） |
| `--dt` | `0.05` | 帧间隔（秒） |
| `--noise-m` | `0.10` | 测量高斯噪声标准差（米） |
| `--outlier-every` | `0` | 每 N 帧注入异常值，0 关闭 |
| `--occlusion-every` | `0` | 每 N 帧注入两帧遮挡，0 关闭 |
| `--seed` | `2027` | 随机种子 |
| `--q-sigma-accel` | `2.0` | 世界滤波器加速度标准差（m/s²） |
| `--r-sigma-measurement` | `0.1` | 测量标准差（m） |
| `--p0-sigma-position` | `0.2` | 初始位置标准差（m） |
| `--output` | `data/results/kalman-debug.csv` | 模拟/滤波后 CSV 输出 |
| `--plot` | `data/results/kalman-debug.png` | 图表输出 |
| `--run-filter` | 关 | `--input` 模式下应用 WorldKalman；`--simulate` 默认已应用 |
| `--save-config <YAML>` | 无 | 保存 Q/R/P0 到指定 kalman 配置 |
| `--confirm` | 关 | 显式确认写入配置（缺少时拒绝保存） |

示例：

```bash
./tool/kalman_debug.sh --simulate --frames 300 --dt 0.05 \
  --noise-m 0.10 --outlier-every 40 --occlusion-every 50 \
  --output data/results/kalman-debug.csv \
  --plot data/results/kalman-debug.png
```

生成内容：

- CSV 字段：`frame_id`、`timestamp_s`、`reference_x_m`、`reference_y_m`、`raw_x_m`、`raw_y_m`（遮挡时为空）、`is_occluded`，以及 `estimated_x_m/y_m`、`velocity_x_mps/y_mps`、`gain_x/y`、`covariance_xx/yy`、`innovation_mahalanobis_sq`、`measurement_accepted`、`is_predicted`。
- 参数记录 `<output 同名>.parameters.json`，包含 `filter_applied: true`、WorldKalman 参数和接受/异常门控/缺测统计。
- 绘图库为 Matplotlib（Agg 后端），生成三联图：二维轨迹、测量误差、滤波器增益/协方差/创新马氏距离诊断。
- `--save-config` 必须配合 `--confirm` 才写入 YAML，并保留 `.bak`；不确认时不覆盖现有配置。

## 6. 数据与评估工具

### 6.1 视频录制：`video_recorder.sh`

用途：录制原始 BGR 帧为 MP4，同时保存每帧主机单调时间戳、UTC 时间和相机元数据。

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--source {mindvision,synthetic}` | `mindvision` | 输入源 |
| `--serial <SN>` | 无 | MindVision 序列号 |
| `--exposure-us` | `11000` | 曝光时间 |
| `--output <MP4>` | `data/videos/<UTC时间戳>.mp4` | 视频输出路径 |
| `--fps` | `30.0` | OpenCV 编码器标称帧率 |
| `--frames` | `0` | 录制帧数；`0` 表示按 `q`/`Esc` 或 `Ctrl+C` 结束 |
| `--headless` | 关 | 不显示预览窗口 |

输出：

- MP4 视频文件（`mp4v` 编码）；
- 同名 `.csv` sidecar，列为 `frame_id, timestamp_s, captured_at_utc, width, height, metadata_json`；
- `timestamp_s` 来自 `time.monotonic()`，`captured_at_utc` 来自 UTC 墙上时间；
- 模拟源会按 `--fps` 节流，真实相机不额外限速；按 `Ctrl+C` 返回 `130` 并释放文件。

注意：sidecar 的 `frame_id` 从 0 连续编号；视频文件本身的 PTS 取决于 OpenCV 编码器帧率，不应替代 sidecar 时间戳做运动学计算。

### 6.2 轨迹回放：`trajectory_replay.sh`

用途：读取轨迹 CSV/JSON/JSONL，输出记录摘要，保存二维轨迹图，或打开地图窗口逐帧回放。

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `input`（位置参数） | 必填 | CSV、JSON 或 JSONL |
| `--width-m` | `8.0` | 场地宽（米） |
| `--height-m` | `8.0` | 场地高（米） |
| `--plot <PNG>` | 无 | 保存 Matplotlib 轨迹图 |
| `--play` | 关 | 打开 OpenCV 窗口逐帧回放 |
| `--speed` | `1.0` | 回放速度倍率 |

识别的数据列：

| 系列 | 优先字段 | 备用字段 |
|---|---|---|
| 原始测量 | `raw_xy_m`（数组） | `raw_x_m`、`raw_y_m` |
| 估计轨迹 | `xy_m`、`estimated_xy_m` | `x_m`/`y_m`、`estimated_x_m`/`estimated_y_m` |
| 参考真值 | `reference_xy_m` | `reference_x_m`、`reference_y_m` |

另使用 `track_id` 分组、`timestamp_s` 控制回放节奏。JSON 顶层可为列表或包含 `rows` 的对象。

示例：

```bash
./tool/trajectory_replay.sh data/results/kalman-debug.csv --plot data/results/kalman-debug-replay.png
./tool/trajectory_replay.sh data/results/miniradar-trajectory.csv --play --speed 2.0
```

说明：

- 回放优先使用估计坐标，无估计时回退到原始测量；`Q`/`Esc` 退出。
- `--plot` 需要 Matplotlib；`--play` 需要 OpenCV 显示环境。
- 无真值时只绘图和显示，不计算绝对定位误差。

### 6.3 性能基准：`benchmark.sh`

用途：对视频解码、MindVision 采集或显式模拟输入做固定帧数的吞吐量与延迟统计；或通过 `--trajectory` 对已有轨迹做离线指标评估。

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--source {video,mindvision,synthetic}` | `video` | 基准输入源 |
| `--input <PATH>` | 无 | `--source video` 必填 |
| `--trajectory <PATH>` | 无 | 离线轨迹 CSV/JSON/JSONL；提供时执行指标评估而非采集基准 |
| `--serial <SN>` | 无 | MindVision 序列号 |
| `--exposure-us` | `11000` | 曝光时间 |
| `--frames` | `300` | 目标读取帧数 |
| `--output <JSON>` | `data/results/benchmark.json` | JSON 报告 |
| `--csv <PATH>` | 无 | 逐帧耗时 CSV（`frame_id, latency_ms`） |

示例：

```bash
./tool/benchmark.sh --source synthetic --frames 120 --output data/results/benchmark-synthetic.json
./tool/benchmark.sh --source video --input data/videos/test.mp4 --frames 300 --csv data/results/benchmark-frames.csv
./tool/benchmark.sh --source mindvision --serial <SN> --frames 300
./tool/benchmark.sh --trajectory data/results/miniradar-trajectory.csv --output data/results/trajectory-evaluation.json
```

JSON 报告字段：

```text
schema, created_at_utc, source, metadata, frame_count, elapsed_s,
throughput_fps, latency_ms_mean, latency_ms_p50, latency_ms_p95,
latency_ms_max, measurement_scope
```

采集基准的 `measurement_scope` 明确为“图像采集/视频解码；未包含检测、跟踪或定位算法”，不要把该 FPS 当作端到端系统帧率。`--trajectory` 模式输出 `miniradar.offline_evaluation.v1` 报告，包含定位（有真值时）、抖动、速度（有真值时）、遮挡恢复、ID 切换和性能统计；没有参考真值时绝对定位 RMSE/MAE/P95 保持空值。

## 7. 组合使用建议

1. 无相机时先用 `camera_test.sh --source synthetic` 和 `video_recorder.sh --source synthetic` 验证取流与文件写入。
2. 真实相机首次接入先跑 `camera_test.sh --list` 和短帧取流，再做内参标定。
3. 内参生成后先用 `camera_undistort.sh --grid` 人工检查，再进行地图选点。
4. 选点后运行 `homography_test.sh --intrinsics ... --point ... --confirm`，确认独立点误差后再进入主流程。
5. 模型推理单独用 `detector_test.sh` 验证，记录实际设备、图片/视频、类别和耗时。
6. 用 `./run.sh` 跑模拟或现场链路后，用 `tracker_test.sh` 回放轨迹、用 `trajectory_replay.sh` 查看轨迹，用 `benchmark.sh --trajectory` 做离线统计，形成“采集 → 检测 → 跟踪 → 定位 → 滤波 → 回放/评估”的闭环。

## 8. 当前验证边界

- `tracker_test.sh --demo`、`detector/synthetic.py`、`kalman_debug.sh --simulate` 和 `run.sh --source synthetic` 均有明确的模拟性质，不能作为实机识别或实地定位精度结论。
- 真实相机枚举、棋盘格标定、去畸变实图检查、场地选点、真实模型检测效果、实车定位/速度/遮挡恢复/FPS 需要现场使用真实设备和数据验证；工具不会代填或虚构这些实测值。
- `./run.sh` 是端到端定位主程序；`./tool/launch.sh` 是独立工具菜单，两者用途不同。
