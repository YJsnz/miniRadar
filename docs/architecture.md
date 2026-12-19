# MiniRadar 工程架构

本文说明 MiniRadar 的分层结构、数据流、模块边界、配置约定和当前实现状态。设计边界以 [MiniRadar_开发实施规范.md](MiniRadar_开发实施规范.md) 为准；实际接口和文件以仓库代码为准。

## 1. 系统目标与边界

MiniRadar 是一套固定相机、单平面场地的纯视觉定位系统：

- 输入支持迈德威视工业相机、普通 USB 相机、视频文件和确定性模拟源。
- 处理链完成畸变矫正、车辆检测、车辆 ROI 内装甲板与身份识别、多目标跟踪、落地点提取、图像到世界坐标映射、世界坐标卡尔曼滤波和结果记录。
- 输出相机画面叠加显示、8 m × 8 m 俯视地图、目标位置/速度/轨迹以及运行状态。
- 系统不负责无线电、裁判系统、ROS2、机器人控制或比赛策略。
- 定位默认假设车辆与标定地面处于同一平面，不承诺坡面、悬空或多高度目标定位。

## 2. 总体数据流

```mermaid
flowchart LR
    A[相机 / 视频 / 模拟输入] --> B[畸变矫正]
    B --> C[第一层车辆检测]
    C --> D[车辆 ROI 裁剪与 letterbox]
    D --> E[第二层装甲板与身份检测]
    E --> F[全图像素坐标还原]
    F --> G[Box Kalman 预测 + 匈牙利关联]
    G --> H[轨迹生命周期与身份管理]
    H --> I[车辆落地点提取]
    I --> J[单应性变换到世界坐标]
    J --> K[World Kalman 预测与更新]
    K --> L[目标状态管理与可视化]
    K --> M[轨迹记录、回放与评估]
```

实时模式采用“有界队列/最新帧”策略，避免推理慢于采集造成延迟累积；离线回放模式按顺序处理全部帧，不主动丢帧。每个处理帧携带单调递增的时间戳和 `frame_id`，运动时间必须来自源时间戳，不能用处理速度推算。

## 3. 分层与模块职责

```text
输入适配        camera/
感知与跟踪      detector/ -> tracking/ -> management/
定位与估计      localization/ -> estimation/
应用与展示      core/ -> visualization/ -> evaluation/ -> main.py
离线工具        tool/
配置与数据      config/、assets/、data/、logs/、tests/
```

### 3.1 各模块职责与当前状态

| 模块/文件 | 职责 | 关键接口或类型 | 当前状态 |
|---|---|---|---|
| `camera/base.py` | 相机抽象与异常体系 | `Camera.open/read/close/get_metadata`，统一返回 BGR `uint8` 图像 | 已实现 |
| `camera/synthetic.py` | 确定性模拟画面与帧时间 | `SyntheticCamera`、`synthetic_frame` | 已实现 |
| `camera/video.py` | 视频文件解码、源 PTS、循环和定位 | `VideoCamera` | 已实现 |
| `camera/webcam.py` | OpenCV USB/UVC 摄像头 | `WebcamCamera` | 已实现 |
| `camera/industrial.py` | MV-SUA133GC-T / MindVision 封装 | `MindVisionCamera`、`enumerate_mindvision_devices`，可加载官方 `mvsdk` 或 `camera/mindvision_ctypes.py` | 已实现，真实取流依赖厂商 SDK 与设备 |
| `detector/roi.py` | 车辆 ROI 裁剪、letterbox 和逆变换 | `make_vehicle_roi`、`LetterboxTransform`、`restore_roi_boxes` | 已实现 |
| `detector/vehicle.py` | 旧版 YOLOv5 `.pt` 加载、预处理、NMS 和车辆过滤 | `YOLOv5Detector`、`VehicleDetector`、`VehicleDetection` | 已实现，需 PyTorch/Ultralytics |
| `detector/armor.py` | 车辆 ROI 内装甲板检测与身份类别解析 | `ArmorDetector`、`ArmorDetection` | 已实现 |
| `detector/detector.py` | 两级检测调度、ROI 结果还原和绘制 | `Detector`、`DetectionResult` | 已实现 |
| `detector/synthetic.py` | 不依赖权重的确定性模拟检测 | `SyntheticDetector` | 已实现 |
| `tracking/box_kalman.py` | 车辆框 8 维卡尔曼滤波 | `BoxKalmanFilter`、`BoxKalmanConfig` | 已实现 |
| `tracking/association.py`、`hungarian.py` | IoU 代价、门控和匈牙利匹配 | `associate_tracks`、`solve_assignment` | 已实现，覆盖空矩阵/矩形矩阵/全门控失败 |
| `tracking/tracker.py`、`identity.py` | 多目标轨迹、生命周期、身份稳定 | `Tracker`、`TrackerConfig`、`IdentityManager` | 已实现 |
| `localization/calibration.py`、`undistort.py` | 内参加载、`geometry_id` 校验、去畸变映射 | `CameraIntrinsics`、`Undistorter` | 已实现 |
| `localization/ground_point.py` | 从匹配检测提取落地点 | `extract_ground_point`、`GroundPointConfig` | 已实现，支持固定像素偏移 |
| `localization/perspective.py`、`coordinate.py` | 单应性拟合/验证/投影、像素与世界坐标转换 | `Homography`、`fit_homography`、`MapCoordinateTransformer` | 已实现 |
| `estimation/world_kalman.py`、`estimator.py` | 4 维世界坐标卡尔曼、门控和预测管理 | `WorldKalmanFilter`、`WorldEstimator` | 已实现 |
| `management/target.py`、`lifecycle.py`、`occlusion.py` | 目标状态、生命周期和遮挡管理 | `TargetManager`、`LifecyclePolicy`、`OcclusionManager` | 已实现 |
| `visualization/` | 相机叠加、地图、轨迹和状态面板 | `CameraViewRenderer`、`MapViewRenderer`、`compose_dashboard` | 已实现；交互窗口需显示环境 |
| `evaluation/` | 记录、指标和基准 | `TrajectoryRecorder`、`compute_metrics`、`evaluate_trajectory_file` | 已实现 |
| `core/config.py`、`types.py`、`pipeline.py` | 配置校验、统一数据类型和主流水线 | `ConfigBundle`、`FramePacket`、`MiniRadarPipeline` | 已实现 |
| `main.py`、`run.sh` | 项目主入口 | `python -m main` / `./run.sh` | 已实现并可执行 |
| `tool/` | 12 个独立调试/标定/评估工具 | `tool/*.sh` 与 `tool/*/main.py` | 已实现并接通主体模块；真实硬件/模型/桌面项需现场验证 |

主流程已把相机输入、两级检测、跟踪、定位、World Kalman、记录和可选可视化按顺序装配为 `MiniRadarPipeline`。当前实现已通过确定性模拟和单元/集成测试；真实相机接入、实地标定参数、现场检测效果和实车精度仍属于现场验收内容，仓库没有代填或虚构这些结果。

## 4. 数据接口与坐标约定

### 4.1 已实现的数据类型

- `core.types`：`FramePacket`、`ArmorDetection`、`VehicleDetection`、`TrackState`、`WorldMeasurement`、`TargetState`，构造时校验字段形状、有限性和坐标单位。
- 检测模块输出 `DetectionResult`：`frame_size`、`vehicles`、`inference_ms`、`simulated`、`metadata`；`VehicleDetection` 提供中心点 `center_xy` 与底边中心 `ground_point_uv`。
- `BoxKalmanFilter` 状态：`[cx, cy, w, h, vx, vy, vw, vh]`，位置和尺寸单位为像素，速度单位为像素/秒。
- `WorldKalmanFilter` 状态：`[X, Y, Vx, Vy]`，位置单位为米，速度单位为米/秒，提供 `state`、`covariance`、`position`、`velocity`。

### 4.2 主流程统一数据契约

以下类型定义在 `core/types.py`，是主流程统一契约：

| 类型 | 必需字段 |
|---|---|
| `FramePacket` | `frame_id`、`timestamp_s`、`image`（BGR `uint8`，H×W×3）、`source_id`、`geometry_id` |
| `VehicleDetection` | `bbox_xyxy`、`confidence`、`armor_candidates` |
| `ArmorDetection` | `bbox_xyxy`（全图）、`robot_id`（可空）、`confidence` |
| `TrackState` | `track_id`、`bbox_xyxy`、`robot_id`（可空）、`matched_this_frame`、`age`、`missed_time_s` |
| `WorldMeasurement` | `track_id`、`timestamp_s`、`ground_uv`、`xy_m`、`valid`、`reject_reason` |
| `TargetState` | `track_id`、`robot_id`、`bbox_xyxy`、`raw_xy_m`、`xy_m`、`velocity_mps`、`covariance`、`timestamp_s`、`is_predicted`、`lifecycle` |

`track_id` 是跟踪器维护的稳定编号，`robot_id` 是模型识别出的装甲板身份，两者不得混用。原始测量缺失时写 `null`，不能用预测位置伪装测量。

### 4.3 时间戳来源

- 模拟源：`timestamp_s = frame_id / fps`，与主机处理速度无关。
- 视频文件：优先使用 `CAP_PROP_POS_MSEC` 作为源 PTS，缺失时按声明帧率回退。
- USB 相机：采集完成时刻的 `time.monotonic()`。
- 工业相机：接口返回 BGR 图像，主流水线采集时补充单调时间戳和 `frame_id`。
- 主流程要求 `timestamp_s` 单调不减；卡尔曼滤波收到非正 `dt` 时必须拒绝或安全跳过，不能重复预测同一帧。

### 4.4 世界坐标与图像坐标

- 相机图像像素：原点在左上角，`u` 向右、`v` 向下；`bbox_xyxy = (x1, y1, x2, y2)`。
- 世界坐标：单位米，默认原点在场地左下角，`X` 向右、`Y` 向上，范围 `X ∈ [0, 8]`、`Y ∈ [0, 8]`。
- 地图显示：图像原点在左上角，显示换算为 `px = X * s`、`py = (L_y - Y) * s`，默认 `s = 100 px/m`。
- 计算、滤波和日志中的位置/速度一律使用米和米/秒，不把显示像素当物理坐标。

## 5. 配置组织与几何一致性

主配置入口为 `config/system.yaml`，它引用其余配置文件：

| 配置文件 | 作用 | 关键约束 |
|---|---|---|
| `config/system.yaml` | 输入源、队列、输出路径和配置索引 | 默认 `source: synthetic`，真实运行需显式选择设备或视频 |
| `config/camera.yaml` | 相机模式、分辨率、曝光、设备序列号、模拟/视频参数 | 初始化失败时不得静默切换到模拟源 |
| `config/camera_intrinsics.yaml` | 内参 `K`、畸变 `D`、`K_new`、尺寸和 `geometry_id` | 模板默认 `valid: false`；禁止用单位矩阵冒充已标定数据 |
| `config/homography.yaml` | 图像像素到世界米的 `H`、拟合点、验证点和几何 ID | 默认 `valid: false`；必须独立验证后才能确认有效 |
| `config/synthetic_camera_intrinsics.yaml`、`config/synthetic_homography.yaml` | 确定性模拟链路的内参与单应性 | 显式 `simulated: true`，不覆盖真实标定文件，不代表现场测量 |
| `config/map.yaml` | 场地尺寸、比例尺、原点和地图底图 | 物理尺寸与地图分辨率需一致 |
| `config/detector.yaml` | 两级模型路径、格式、输入尺寸、类别和阈值 | 当前仅支持 `yolov5_pt` |
| `config/tracker.yaml` | 多目标生命周期、关联和 `box_kalman` 噪声参数 | 轨迹参数需用真实轨迹调参 |
| `config/kalman.yaml` | 世界坐标卡尔曼的 Q/R/P0、门控与预测时限 | 参数为开发起点，不是实测值 |

几何一致性规则：

1. 内参文件必须记录 `image_size`、`K`、`D`、`K_new` 和由参数规范化哈希生成的 `geometry_id`。
2. 选点、去畸变和运行必须使用完全相同的图像坐标系、分辨率、ROI 和 `K_new`；不隐式裁剪或缩放。
3. 单应性配置文件必须携带与内参一致的 `geometry_id`。两者不匹配、任一文件 `valid` 非 `true` 时，定位环节必须拒绝输出世界坐标。
4. 更换镜头、焦距、对焦状态、分辨率或 ROI 后重新标定内参；移动相机后重新标定单应性。

## 6. 运行与资源生命周期

- 相机适配器都提供 `open/read/close`，并支持 `with` 上下文管理；主流程在 `finally` 中停止实时取流线程并释放相机、缓冲区、记录文件、视频写入器和 GUI 窗口。
- 模拟检测结果必须保留 `simulated: true` 标记；模拟链路只能验证接口与算法链路，不能作为真实识别或实测精度结果。
- MindVision/USB 实时输入默认通过 `LatestFrameRelay` 使用有界最新帧队列（`config/system.yaml` 中 `latest_frame_only`、`drop_stale_frames`、`queue_size`），覆盖旧帧时计入丢帧；模拟、视频与离线评估按顺序处理，不主动丢帧。
- 端到端延迟只在同一个单调时钟域内计算（实时设备采集完成到输出）；离线视频/模拟源的媒体时间不用于伪造端到端延迟。
- 核心算法与 GUI 解耦：`camera/`、`detector/`、`tracking/`、`localization/`、`estimation/` 不直接打开窗口，显示由 `visualization/` 或工具层负责。

## 7. 工具与核心模块的关系

工具层已复用主体算法，不再保留第二套实现：

- `detector_test` 通过 `Detector.from_config` 调用两级检测器，未显式给模型路径时读取 `config/detector.yaml`。
- `camera_undistort` 使用 `localization.Undistorter` 与 `load_intrinsics`。
- `map_point_selector` 和 `map_canvas` 复用 `localization.coordinate` 与 `localization.perspective`，选点达到 4 组时提供拟合预览。
- `homography_test` 复用 `fit_homography`、`project_points` 和 `validate_validation_points`，并支持读取上一次写回的验证结果。
- `tracker_test --demo` 在确定性模拟检测上运行实际 `tracking.Tracker`，记录预测框、关联代价、生命周期和丢失时间；输入文件模式仍用于回放导出记录。
- `kalman_debug` 直接调用实际 `WorldKalmanFilter`，记录估计/增益/协方差/创新马氏距离，支持 `--confirm` 后保存 Q/R/P0。
- `video_recorder`、`trajectory_replay`、`benchmark` 使用 `evaluation` 的记录、指标和离线报告实现；`benchmark --trajectory` 在无参考真值时不输出绝对误差。

## 8. 当前验证边界

软件实现和确定性模拟链路已完成，但以下内容必须由使用者在现场真实环境中验证并记录，仓库不预填、不虚构：

1. MindVision 相机实际枚举、取流、曝光/增益与相机参数。
2. 真实棋盘格内参、重投影误差和去畸变后的图像质量。
3. 场地实际对应点、独立验证点、单应性误差和场地坐标一致性。
4. 真实视频/场地画面中的车辆检测、装甲板识别、身份稳定性。
5. 实车运动下的定位精度、速度误差、遮挡恢复时间、ID 切换和整机 FPS。

在完成上述现场验证前，只能报告模拟链路和软件测试结果，不能把模拟指标表述为真实定位精度或帧率。
