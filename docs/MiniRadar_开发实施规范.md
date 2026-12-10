# MiniRadar 微型雷达站：工程架构与 Codex 实施规范

版本：v1.0 | 用途：燕鹰战队视觉算法培养与 Radar_2027 算法验证

## 1. 任务目标与交付边界

构建一个可独立运行的 Python 视觉定位系统，在暂定 8 m × 8 m 平面场地内，通过固定工业相机识别靶车、跟踪身份、映射世界坐标、估计位置和速度，并显示实时地图。既作为新生培养项目，也作为正式雷达站算法验证平台。

Codex 应创建完整工程、实现核心模块和独立工具、提供配置模板、模拟输入、测试和使用说明，而不是只创建空目录。参考仓库 https://github.com/YJsnz/Radar_2027 ，优先检查实际相机 SDK 封装、模型输入输出及内参模块，复用兼容接口；不得修改原仓库，除非另有授权。若无法访问参考仓库，明确记录并通过适配器隔离缺失部分，不虚构 SDK 接口或模型权重。

本期仅做视觉，不引入无线电、裁判系统、ROS2。状态估计仅采用卡尔曼滤波，不实现滑动窗口或混合滤波。保留原始测量用于对照。默认单平面、固定相机；不承诺坡面或多高度定位。场地尺寸、相机参数、权重路径均可配置。

## 2. 技术栈

Python 3.10+（以实际 SDK 兼容性为准）、NumPy、OpenCV、SciPy、PyTorch、PyYAML、PySide6、PyQtGraph、pytest、Bash。Linux/Ubuntu 优先，支持普通 USB 相机、视频和模拟数据作为无硬件开发路径。工业相机优先适配现有 MV-SUA133GC-T 与 MindVision SDK，具体 API 以参考仓库和厂商 SDK 为准。GPU 可选，CPU 模式必须可测试；依赖按基础、推理、GUI、开发分组，避免强制安装不兼容 CUDA 版本。

## 3. 工程目录

```text
MiniRadar/
├── main.py
├── run.sh
├── pyproject.toml
├── requirements.txt
├── README.md
├── .gitignore
├── config/
│   ├── system.yaml
│   ├── camera.yaml
│   ├── camera_intrinsics.yaml
│   ├── map.yaml
│   ├── homography.yaml
│   ├── detector.yaml
│   ├── tracker.yaml
│   └── kalman.yaml
├── assets/
│   ├── weights/{vehicle,armor}/
│   ├── maps/
│   └── calibration/
├── core/{__init__.py,config.py,types.py,pipeline.py}
├── camera/{__init__.py,base.py,industrial.py,webcam.py,video.py,synthetic.py}
├── detector/{__init__.py,vehicle.py,armor.py,roi.py,detector.py,synthetic.py}
├── tracking/{__init__.py,box_kalman.py,hungarian.py,association.py,tracker.py,identity.py}
├── localization/{__init__.py,calibration.py,undistort.py,ground_point.py,perspective.py,coordinate.py}
├── estimation/{__init__.py,world_kalman.py,estimator.py}
├── management/{__init__.py,target.py,lifecycle.py,occlusion.py}
├── visualization/{__init__.py,camera_view.py,map_view.py,trajectory.py,dashboard.py}
├── evaluation/{__init__.py,recorder.py,metrics.py,benchmark.py}
├── tool/
│   ├── launch.sh
│   ├── camera_test.sh
│   ├── camera_intrinsics.sh
│   ├── camera_undistort.sh
│   ├── map_generator.sh
│   ├── map_point_selector.sh
│   ├── homography_test.sh
│   ├── detector_test.sh
│   ├── tracker_test.sh
│   ├── kalman_debug.sh
│   ├── video_recorder.sh
│   ├── trajectory_replay.sh
│   ├── benchmark.sh
│   ├── common/{__init__.py,gui.py,paths.py}
│   ├── camera_test/{__init__.py,main.py,gui.py}
│   ├── camera_intrinsics/{__init__.py,main.py,capture.py,chessboard.py,gui.py}
│   ├── camera_undistort/{__init__.py,main.py,gui.py}
│   ├── map_generator/{__init__.py,main.py,gui.py}
│   ├── map_point_selector/{__init__.py,main.py,image_canvas.py,map_canvas.py,point_manager.py,gui.py}
│   ├── homography_test/{__init__.py,main.py,gui.py}
│   ├── detector_test/{__init__.py,main.py,gui.py}
│   ├── tracker_test/{__init__.py,main.py,gui.py}
│   ├── kalman_debug/{__init__.py,main.py,simulator.py,plotter.py,gui.py}
│   ├── video_recorder/{__init__.py,main.py}
│   ├── trajectory_replay/{__init__.py,main.py,gui.py}
│   └── benchmark/{__init__.py,main.py}
├── data/{calibration,videos,trajectories,ground_truth,results}/
├── logs/
├── tests/
└── docs/{architecture.md,calibration.md,tool_manual.md,algorithm.md,deployment.md}
```

花括号为目录简写，实际创建独立文件。工具目录另加 `tool/__init__.py`。核心算法只在主模块实现，工具复用它们，不复制实现。运行生成物、大模型和私人设备配置不提交 Git；空目录可用 .gitkeep。

## 4. 实时处理链路

```mermaid
flowchart TD
 A[相机或视频取流] --> B[畸变矫正]
 B --> C[第一层车辆检测]
 C --> D[ROI 裁剪与第二层装甲板识别]
 D --> E[Box Kalman 预测与匈牙利关联]
 E --> F[身份管理与轨迹生命周期]
 F --> G[车辆落地点提取]
 G --> H[单应性变换至世界坐标]
 H --> I[World Kalman 预测与测量更新]
 I --> J[目标状态管理]
 J --> K[实时地图与相机画面]
 J --> L[轨迹记录与性能统计]
```

每帧携带单调时间戳（秒）及 frame_id；视频使用源时间戳而非处理速度推算运动时间。实时模式采用有界队列或最新帧策略，避免延迟累积；离线评估模式不主动丢帧。所有模块可独立测试，主流程不得把 GUI 与核心算法耦合。退出时释放相机、线程、文件与 GUI。

## 5. 数据接口

统一使用 dataclass 与类型注解，数组明确形状，坐标明确单位。

| 类型 | 必需字段 |
|---|---|
| FramePacket | frame_id, timestamp_s, image(BGR uint8 H×W×3), source_id, geometry_id |
| VehicleDetection | bbox_xyxy(像素), confidence, armor_candidates |
| ArmorDetection | bbox_xyxy(全图像素), robot_id(可空), confidence |
| TrackState | track_id, bbox_xyxy, robot_id(可空), matched_this_frame, age, missed_time_s |
| WorldMeasurement | track_id, timestamp_s, ground_uv, xy_m, valid, reject_reason |
| TargetState | track_id, robot_id, bbox_xyxy, raw_xy_m(可空), xy_m(可空), velocity_mps(可空), covariance(可空), timestamp_s, is_predicted, lifecycle |

track_id 是跟踪编号，robot_id 是装甲板身份，两者不可混用。世界滤波器按 track_id 管理。未检测到装甲板不等于车辆消失；身份采用跨帧置信度积累与冲突处理，避免单帧误识别导致身份跳变。原始测量缺失时写 null，不用预测值伪装测量。

## 6. 核心模块实现要求

### 6.1 相机与畸变矫正

Camera 接口：open/read/close/get_metadata；支持工业相机、USB、视频、模拟。记录序列号、分辨率、ROI、曝光、增益等可获取信息。工业相机 SDK 缺失时明确报错，不静默切换模拟。

内参 K 为 3×3，D 默认 OpenCV 五参数 [k1,k2,p1,p2,k3]。使用棋盘格多姿态采集、findChessboardCorners 或 SB、calibrateCamera；记录整体和逐图重投影 RMS、标定板内角点规格、格长、图像尺寸、相机标识。默认建议 20 张以上覆盖边缘和不同姿态的有效图像，实际质量以验证结果为准。

初始化 `cv2.initUndistortRectifyMap(K,D,None,K_new,size,cv2.CV_16SC2)`，每帧 `cv2.remap`。第一版采用全图矫正，再推理。标定选点和运行必须使用完全相同的矫正坐标系、K_new、分辨率、ROI；不隐式裁剪或缩放。内参配置与单应性配置保存 geometry_id（可由参数规范化哈希生成），不匹配时拒绝定位。更换镜头、焦距、ROI 等需重新验证内参；移动相机需重新地图标定。允许显式关闭矫正进行实验，但须使用对应原始图像坐标系的 H。

Radar_2027 已有 `vision/camera_intrinsics.py` 与 `vision/main.py` 工业相机去畸变接入，可参考其 bind/apply、设备校验和预计算映射表设计；本规范不假设正式赛季配置当前已启用。

### 6.2 双层网络

第一层输出车辆框；第二层对每个车辆 ROI 识别装甲板及身份。处理边界裁剪、空 ROI、letterbox 逆变换、局部坐标恢复到全图坐标。权重、类别映射、阈值、输入尺寸、设备可配置。模型适配器必须明确实际模型格式；缺少权重时给出错误及准备方法。提供 synthetic detector 用于独立验证链路，不将模拟结果称为真实识别。

### 6.3 多目标跟踪

Box Kalman 采用 8 维状态 `[cx,cy,w,h,v_cx,v_cy,v_w,v_h]`，观测为前四维，F 随 dt 更新。预测后计算 IoU 等关联代价，通过 scipy.optimize.linear_sum_assignment 求解；匹配前后执行门控，不接受无效关联。处理空检测、空轨迹、矩形代价矩阵和全部门控失败。未匹配检测初始化轨迹；未匹配轨迹仅预测；生命周期 tentative/confirmed/lost/deleted 按配置管理。限制宽高为正。记录关联代价和匹配结果供工具显示。第一版不强制实现 ByteTrack 两阶段关联，后续可扩展。

### 6.4 地图定位

车辆落地点默认 bbox 底边中心 `( (x1+x2)/2, y2 )`，可配置偏移并注明近似误差。仅对当前帧真实匹配的检测生成世界测量，不能把 Box Kalman 预测框投影后当成新测量。

使用至少四组非退化地面对应点求 H，推荐更多均匀分布点，采用 cv2.findHomography（多点可用 RANSAC，阈值单位为目标坐标单位）。图像像素到世界米：`[a,b,c]^T=H@[u,v,1]^T; X=a/c; Y=b/c`。检查矩阵有限性、秩、分母、场地范围及独立验证点误差。不要仅用参与拟合的四个点证明定位精度。

世界原点默认左下，X 向右、Y 向上；地图图像原点左上。地图显示转换 `px=X*s; py=(L_y-Y)*s`，绘制时处理边界像素。默认场地 8×8 m，比例尺 100 px/m；世界坐标始终用米，不与显示像素混用。

### 6.5 世界坐标状态估计（唯一状态估计算法）

每条轨迹一个 4 维卡尔曼滤波器：x=[X,Y,Vx,Vy]ᵀ，z=[Xm,Ym]ᵀ。

```text
F = [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]]
H = [[1,0,0,0],[0,1,0,0]]
G = [[dt²/2,0],[0,dt²/2],[dt,0],[0,dt]]
Q = G diag(sigma_ax²,sigma_ay²) Gᵀ
R = diag(sigma_x²,sigma_y²)
x_pred = F x
P_pred = F P Fᵀ + Q
y = z - H x_pred
S = H P_pred Hᵀ + R
K = P_pred Hᵀ S⁻¹
x = x_pred + K y
P = (I-KH) P_pred (I-KH)ᵀ + K R Kᵀ
```

采用每步独立随机加速度模型；Q 与 dt 关联。计算 K 使用线性方程求解而非显式求逆；P 使用 Joseph 形式并对称化。初始化位置为首次有效测量、速度为零且速度协方差较大。创新马氏距离 `yᵀ S⁻¹ y` 可用于异常测量门控（二维 99% 卡方阈值约 9.21，初始建议值）。异常或遮挡仅预测，超过可配置预测时限不再输出有效位置，轨迹删除时清理滤波器。恢复时正常关联更新；长时间丢失后重新初始化。处理 dt 非正、异常长间隔、非有限数值；不要重复预测同一帧。

Q、R、P0 为待实测参数。R 可用独立静止测量误差估计；Q 根据车辆运动与验证结果调整。不能用卡尔曼滤波掩盖地图系统性偏差。

## 7. 工具集详细规格

所有工具有独立目录、入口 main.py 和 tool 根目录对应 .sh；支持 `--help`。GUI 工具可退出、撤销或重置操作，保存前预览，配置原子写入并保留备份。共 12 个工具：

| 工具/脚本 | 功能 | 输入与输出 | 优先级 |
|---|---|---|---|
| camera_test.sh | 取流、曝光/增益/帧率、设备信息 | camera.yaml；保存参数 | P0 |
| camera_intrinsics.sh | 棋盘格采集、求 K/D、逐图误差、剔除重标 | data/calibration/ → camera_intrinsics.yaml | P0 |
| camera_undistort.sh | 原图/矫正图并排、网格和边缘检查 | 内参、相机/图片；验证截图 | P0 |
| map_generator.sh | 场地尺寸、比例尺、网格、障碍物绘制 | map.yaml、assets/maps/field.png | P0 |
| map_point_selector.sh | 左相机右地图、成对选点、撤销、编号、拟合预览 | 对应点、geometry_id → homography.yaml | P0 |
| homography_test.sh | 点击地面显示世界位置，输入独立参考点算误差 | H、参考点 → 验证报告 | P0 |
| detector_test.sh | 图片/视频/相机、单层/双层、ROI、耗时 | 模型配置；检测可视化 | P1 |
| tracker_test.sh | 预测框、匹配代价矩阵、ID、丢失时间 | 检测结果；关联调试记录 | P1 |
| kalman_debug.sh | Q/R/P0 调节、二维轨迹、遮挡/异常注入、增益与协方差曲线 | 模拟或 CSV；确认后保存 kalman.yaml | P1 |
| video_recorder.sh | 录制原始图像、时间戳和相机元数据 | 视频与 sidecar CSV/JSON | P1 |
| trajectory_replay.sh | 原始、估计、预测、参考轨迹回放 | CSV/JSONL；暂停、倍速、时间轴 | P2 |
| benchmark.sh | 固定输入离线评估，导出统计 | 视频/轨迹/参考数据 → CSV、JSON | P2 |

地图选点必须支持图像缩放和平移后恢复真实像素坐标，右侧地图点击转换为世界米，也允许直接输入精确坐标。标定点与验证点分开保存。卡尔曼工具复用实际 WorldKalman，不写第二套滤波实现。无参考真值时只显示抖动、延迟等可计算指标，不报告虚构定位 RMSE。

### 启动脚本约定

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python3}" -m tool.camera_intrinsics.main "$@"
```

其他工具替换模块名即可；根目录 run.sh 的 ROOT_DIR 为脚本所在目录。launch.sh 提供 1–12 工具菜单、0 退出，调用对应脚本并传递退出状态。所有脚本 chmod +x，不硬编码 Conda 环境；支持任意工作目录启动。

## 8. 配置约定与初始模板

配置使用安全 YAML 解析与字段校验，路径相对于项目根目录；真实内参和 H 不得以单位矩阵冒充已标定结果。以下数值为开发起点，不是实测值。

```yaml
# system.yaml
source: synthetic
headless: false
record: true
queue_size: 2
# map.yaml
width_m: 8.0
height_m: 8.0
pixels_per_meter: 100
origin: bottom_left
# camera_intrinsics.yaml
valid: false
K: null
D: null
K_new: null
image_size: null
geometry_id: null
# homography.yaml
valid: false
H: null
geometry_id: null
correspondences: []
validation_points: []
# tracker.yaml
min_hits: 3
max_lost_s: 1.0
min_iou: 0.2
# kalman.yaml
world:
  sigma_accel_mps2: [2.0, 2.0]
  sigma_measurement_m: [0.10, 0.10]
  initial_position_std_m: 0.2
  initial_velocity_std_mps: 2.0
  gate_mahalanobis_sq: 9.21
  max_predict_s: 0.5
```

另提供独立的 synthetic 标定与检测配置，显式标记 simulated，不覆盖真实标定文件。detector.yaml 定义模型路径、格式、类别表、设备和置信度；camera.yaml 定义 source、设备索引/序列号、分辨率、曝光、视频路径；box Kalman 噪声单独配置。配置字段不明或不兼容时给出可读错误。

## 9. 主界面与评估

主界面左侧相机画面（车辆框、装甲板、track_id、robot_id），右侧俯视地图（米制网格、当前位置、速度箭头、历史轨迹）。原始测量、估计、仅预测三种状态使用不同颜色或线型并附图例。显示采集 FPS、处理 FPS、端到端耗时（仅在同一时钟域可测）、各阶段耗时、丢帧数、目标数、标定状态。GUI 刷新与推理解耦。

记录 frame_id、时间戳、track_id、robot_id、原始位置、估计位置、速度、是否预测、测量是否被接受、阶段耗时、配置版本。参考真值须与时间和目标对齐，记录来源。评估定位 RMSE/MAE/P95、静止抖动、速度误差（有真值时）、遮挡恢复时间、ID 切换（有身份标注时）、FPS 和耗时分位数。无真值不报告绝对定位误差。保存原始数据便于复现。

## 10. 实施顺序与验收

| 阶段 | 实施内容 | 验收 |
|---|---|---|
| A | 工程骨架、配置、类型、模拟源、脚本 | 无相机无权重可运行模拟 headless 链路；所有脚本可执行 |
| B | 相机、内参、去畸变、地图工具 | 棋盘格标定、对应点保存、独立点误差报告；不匹配配置被拒绝 |
| C | 双层网络、ROI、跟踪 | 模拟与真实适配器分离；交叉轨迹、空帧、遮挡测试通过 |
| D | 世界定位与 Kalman | 合成已知 H 映射正确；匀速、异常值、遮挡、变 dt 测试通过 |
| E | GUI、工具、记录、回放 | 相机/地图界面正常；12 个工具入口可用；记录可回放 |
| F | 实机验证与文档 | 8×8 场地实测报告；明确未验证项，不伪造硬件测试结果 |

单元测试至少覆盖：ROI 坐标恢复、畸变映射尺寸与 geometry_id、单应性正逆映射与退化点、地图坐标轴、匈牙利空矩阵与门控、身份稳定性、两级 Kalman 预测更新、P 对称及半正定容差、遮挡不重复更新、生命周期清理、配置校验。集成测试使用确定随机种子的模拟双车运动，包含交叉、漏检、异常测量；输出轨迹和统计。硬件、模型、GUI 环境不足的测试明确标记 skipped 与原因。

建议 CLI：`./run.sh --source synthetic --headless --frames 300`、`./run.sh --source video --video data/videos/test.mp4`、`./run.sh --source industrial`、`./tool/launch.sh`、`python -m pytest -q`。Codex 应实际实现这些参数并验证，不仅写入 README。

## 11. Codex 最终交付要求

1. 创建完整目录、可运行实现、配置模板、全部启动脚本及 README。
2. 先实现可测试的模拟端到端链路，再接真实 SDK 与模型；不得用空函数冒充完成。
3. 核心数学代码使用 NumPy 手动实现卡尔曼，注释解释矩阵维度、物理含义及输入输出；匈牙利可使用 SciPy。
4. 工具复用主模块，所有配置生成流程可追溯；不静默覆盖标定文件。
5. 运行单元与集成测试，提供实际执行命令、结果、失败项和依赖说明。
6. 文档写明相机安装、内参采集、地图生成与选点、定位验证、模型准备、启动、调参、数据记录的完整操作步骤。
7. 最终汇报已完成模块、未完成模块、真实硬件验证状态、已知限制及下一步。不要宣称未经实测的定位精度或帧率。

本规范中的场地大小、GUI 框架、匀速模型、初始阈值和工具优先级属于设计默认值，可经团队验证后修改；真实相机标定数据、模型格式和实测验收阈值尚未提供。
