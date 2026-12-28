# MiniRadar 工程架构

## 1. 目标与边界

MiniRadar 是一个固定相机视觉定位与算法验证平台。系统从相机、视频或显式模拟源
读取帧，依次执行去畸变、双层检测、多目标跟踪、落地点定位、世界坐标卡尔曼和
记录评估。输入设备、配置和算法模块之间通过 `core/types.py` 中的 dataclass 交互，
主算法不依赖 GUI 窗口。

当前范围：

- 输入：MindVision USB3 工业相机、确定性 synthetic 相机、显式 synthetic 工具输入。
- 视觉：YOLOv5 `.pt` 双层检测、Box Kalman 跟踪、身份证据融合。
- 定位：OpenCV 五参数去畸变、图像到 8×8 m 平面单应性。
- 估计：每条 `track_id` 一个 4 维世界坐标卡尔曼。
- 显示：相机/地图同屏、轨迹、速度箭头和运行状态。
- 数据：原始测量、估计/预测、耗时、配置版本、真值来源、离线指标。

当前不包含无线电、裁判系统、ROS2、坡面/多高度定位、多相机融合或控制系统。

## 2. 分层与目录

| 层 | 目录 | 职责 |
|---|---|---|
| 公共契约 | `core/` | dataclass、严格配置、路径、几何检查、队列、基础流水线 |
| 输入 | `camera/` | MindVision 工业相机与确定性 synthetic 相机 |
| 检测 | `detector/` | YOLOv5 加载/推理、ROI、全图坐标恢复、模拟检测器 |
| 跟踪 | `tracking/` | Box Kalman、IoU 门控、匈牙利匹配、身份池 |
| 管理 | `management/` | 生命周期、目标容器、遮挡判定 |
| 定位 | `localization/` | 内参模型、去畸变、单应性、落地点、边界和地图坐标 |
| 估计 | `estimation/` | 4 维 World Kalman、预测超时、恢复重初始化 |
| 显示 | `visualization/` | 相机叠加、地图、轨迹、状态面板、GUI 消费端 |
| 评估 | `evaluation/` | 原子记录、指标、离线基准 |
| 工具 | `tool/` | 标定、检测、跟踪、滤波、录像、回放、评估入口 |

## 3. 数据流

```mermaid
flowchart TD
    A[相机/模拟/视频] --> Q1[有界采集队列<br/>保留最新帧]
    Q1 --> B[帧封包与几何检查]
    B --> C[全图去畸变]
    C --> D[第一层车辆 YOLOv5]
    D --> E[车辆 ROI letterbox]
    E --> F[第二层装甲板 YOLOv5]
    F --> G[Box Kalman 预测 + IoU 门控 + Hungarian]
    G --> H[生命周期/身份/遮挡管理]
    H --> I[真实匹配框底边中心]
    I --> J[H: 像素→世界米 + 边界]
    J --> K[World Kalman]
    H --> K
    K --> L[TargetState]
    H --> M[记录器]
    J --> M
    K --> M
    L --> Q2[有界显示队列<br/>保留最新快照]
    Q2 --> N[GUI 刷新线程]
```

关键约束：

1. 仅当前帧真实关联到检测的跟踪目标才会生成 `WorldMeasurement`。
2. 跟踪预测框可以显示，但禁止投影后冒充当前世界测量。
3. `track_id` 是运动关联编号；`robot_id` 是装甲板身份，二者分开管理。
4. 光学标定和场地单应性通过 `geometry_id` 绑定；不一致时拒绝定位。
5. 无参考真值时，绝对定位 RMSE/MAE/P95 只返回 `null`。

## 4. 处理线程与有界最新帧策略

`core/runtime.py` 中 `AsyncPipelineRunner` 使用两个线程：

- 采集线程读取相机并写入 `capture_queue`。
- 推理线程从 `capture_queue` 取最新帧，执行检测、跟踪、定位、估计和记录，
  再把不可变 `DisplaySnapshot` 写入 `display_queue`。
- 主线程/GUI 只读取 `display_queue` 并渲染；它不调用推理模块。

两个队列都使用 `core.pipeline.BoundedLatestQueue`：

- 容量由 `system.yaml:queue_size` 控制，默认 2。
- 写入满队列时淘汰最旧项，不阻塞生产者。
- 读取时丢弃积压中间项，直接返回最新项。
- 丢弃数量在状态栏中显示。

因此即使模型推理变慢或窗口刷新变慢，也会丢失过时显示/输入，而不会产生随运行
时间增长的处理延迟。

## 5. 公共数据类型

`core/types.py` 定义：

| 类型 | 主要语义 |
|---|---|
| `FramePacket` | frame_id、单调时间戳、BGR uint8 图像、source/geometry |
| `VehicleDetection` | 全图车辆框、置信度、装甲板候选 |
| `ArmorDetection` | 全图装甲板框、可空 `robot_id`、置信度 |
| `TrackState` | track_id、框、身份、匹配、年龄、丢失时间、生命周期/代价 |
| `WorldMeasurement` | 当前真实测量的落地点像素和世界米坐标 |
| `TargetState` | 跟踪框、原始测量、世界估计、速度、协方差、预测/生命周期 |

坐标单位固定：

- 图像坐标：像素，原点左上。
- 世界坐标：米，原点场地左下，X 向右，Y 向上。
- 地图屏幕坐标：像素，原点左上，显示时翻转 Y 轴。

## 6. 配置与路径

`core/config.py` 使用安全 YAML 加载器并拒绝重复键、未知字段和不安全标签。
相对路径一律相对项目根目录解析。

主要配置：

- `system.yaml`：输入源、GUI/headless、记录开关、队列容量。
- `camera.yaml`：工业/USB 相机参数。
- `detector.yaml`：两层模型、类别、阈值、ROI 画布和边界。
- `tracker.yaml`、`kalman.yaml`：跟踪和滤波参数。
- `map.yaml`：场地米制尺寸、比例尺和坐标轴。
- `camera_intrinsics.yaml`、`homography.yaml`：真实标定，默认 `valid: false`。
- `synthetic.yaml`：独立合成几何和场景，全部显式 `simulated: true`。

配置版本由配置目录全部 YAML 内容计算 SHA-256，并写入每条记录。

## 7. 资源生命周期

- 相机在 `open()` 后必须由 `close()` 释放；运行时 `finally` 中关闭。
- 记录器先写同目录临时文件，正常退出 `flush + fsync + os.replace`，异常则删除
  临时文件，避免半写入 JSONL。
- 推理线程结束时关闭显示队列；GUI 等待队列关闭后自行退出。
- 轨迹删除时同时清理 Identity、WorldEstimator 和显示历史。
- GUI 按 `Q/ESC` 触发停止事件，采集、推理线程在超时范围内 join。

## 8. 当前运行模式

| 命令 | 模式 |
|---|---|
| `./run.sh --source synthetic --headless --frames 300` | 阶段 A 确定性采集/封包回归 |
| `./run.sh --source synthetic --headless --full-pipeline --frames 300` | 完整 synthetic 无窗口链路 |
| `./run.sh --source synthetic --frames 300` | 完整 synthetic GUI/异步队列 |
| `./run.sh --source industrial` | MindVision 实机 GUI；标定有效时自动启用定位 |
| `./run.sh --source industrial --headless --frames 30` | MindVision 基础采集/封包 |

真实内参和单应性未确认时，industrial GUI 明确显示 `uncalibrated`，不会把地图上
的猜测位置当作真实定位。
