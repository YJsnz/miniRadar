# MiniRadar 工具手册

所有工具均位于 `tool/<name>/main.py`，由对应
`tool/<name>.sh` 启动；支持 `--help`，可从任意工作目录启动。

推荐激活虚拟环境：

```bash
source .venv/bin/activate
./tool/launch.sh
```

未激活时可统一设置：

```bash
PYTHON=.venv/bin/python ./tool/camera_test.sh ...
```

## 工具总览

| 编号 | 脚本 | 主体依赖 | 当前状态 |
|---:|---|---|---|
| 1 | `camera_test.sh` | `camera.MindVisionCamera` | 实机取流、曝光扫描、报告 |
| 2 | `camera_intrinsics.sh` | OpenCV calibrateCamera | 棋盘格采集/求解 |
| 3 | `camera_undistort.sh` | `localization.Undistorter` | 已接入主体 |
| 4 | `map_generator.sh` | OpenCV | 生成 8×8 m 地图 |
| 5 | `map_point_selector.sh` | `localization.coordinate` | 选择图像/世界对应点 |
| 6 | `homography_test.sh` | `localization.perspective` | 拟合、独立点验证 |
| 7 | `detector_test.sh` | `detector.Detector` | 真实双层模型推理 |
| 8 | `tracker_test.sh` | `tracking.MultiObjectTracker` | 实际跟踪/诊断回放 |
| 9 | `kalman_debug.sh` | `estimation.WorldTrackEstimator` | 实际世界滤波与曲线 |
| 10 | `video_recorder.sh` | `camera.MindVisionCamera` | 原视频 + sidecar 时间戳 |
| 11 | `trajectory_replay.sh` | `evaluation`、`visualization` | 回放、指标、报告 |
| 12 | `benchmark.sh` | `evaluation.benchmark` | 采集吞吐或轨迹评估 |

退出码：

- `0`：成功。
- `1`：标定质量检查未通过或缺少必要用户输入。
- `2`：参数、设备、文件、配置或算法失败。
- `130`：Ctrl+C/用户中断。

## 1. camera_test.sh

用途：MindVision 枚举、取流、帧率、曝光验证、可选保存相机配置。

```bash
PYTHON=.venv/bin/python ./tool/camera_test.sh --list

PYTHON=.venv/bin/python ./tool/camera_test.sh \
  --source mindvision --frames 30 --headless
```

多档曝光验收：

```bash
PYTHON=.venv/bin/python ./tool/camera_test.sh \
  --exposure-sweep 5000,11000,22000,30000,32400 \
  --frames 30 --headless \
  --report data/results/hardware-camera-acceptance.json
```

报告字段：

- requested/actual exposure、模拟增益。
- 每档 FPS、亮度均值/标准差、有效帧判断。
- SDK `iTotal/iCapture/iLost/iError`。
- 亮度骤降异常标记。

保存配置：

```bash
... --save-config config/camera.yaml
```

MindVision 会写为 `source: industrial`，与配置校验一致。

## 2. camera_intrinsics.sh

用途：采集棋盘格图片并求解 K/D、逐图 RMS、geometry_id。

子命令：

```text
camera_intrinsics.sh capture
camera_intrinsics.sh calibrate
```

采集：

```bash
PYTHON=.venv/bin/python ./tool/camera_intrinsics.sh capture \
  --serial 048170110020 \
  --columns 9 --rows 6 --square-mm 25.0 \
  --exposure-us 30000 \
  --max-samples 40 \
  --output data/calibration/intrinsics
```

窗口键：

- 空格：当前检测到完整棋盘格时保存。
- Q/ESC：结束。

求解：

```bash
PYTHON=.venv/bin/python ./tool/camera_intrinsics.sh calibrate \
  --images data/calibration/intrinsics \
  --columns 9 --rows 6 --square-mm 25.0 \
  --max-rms-px 2.0 \
  --output config/camera_intrinsics.yaml
```

输出 `camera_intrinsics.yaml` 和 `.report.json`。默认真实配置保持
`valid: false`，只有质量检查通过才为 `true`。

## 3. camera_undistort.sh

用途：原图/去畸变并排检查，复用 `localization.undistort.Undistorter`。

```bash
PYTHON=.venv/bin/python ./tool/camera_undistort.sh \
  --input data/calibration/intrinsics/view_0001.png \
  --intrinsics config/camera_intrinsics.yaml \
  --grid --headless \
  --output data/results/undistort-comparison.png
```

实时：

```bash
... --camera --serial 048170110020 --frames 60 --grid
```

严格失败：

- 内参 `valid != true`。
- 运行帧分辨率不等于内参 `image_size`。
- K/K_new/D 非有限或维度错误。

## 4. map_generator.sh

用途：生成米制网格地图。

```bash
PYTHON=.venv/bin/python ./tool/map_generator.sh \
  --width-m 8 --height-m 8 --pixels-per-meter 100 --grid-m 1 \
  --output assets/maps/field.png
```

`--write-config` 会原子更新 `config/map.yaml` 并保留 `.bak`。`--gui` 可预览尺寸。

## 5. map_point_selector.sh

用途：持续打开真实相机实时显示，在地图与实际相机画面间选择对应点并实时计算 H。

同一窗口同时运行真实双层 YOLOv5 检测和多目标跟踪。右侧实时相机画面显示车辆框、
`track_id`、`robot_id`；H 可用后，左侧地图显示车辆世界位置、速度箭头和轨迹。
不需要先退出本工具再运行另一个定位程序。

每次启动均从空白状态重新选点，不读取旧标定点或旧 H；仅在点击
`保存配置并退出` 时原子覆盖 `homography.yaml`。

```bash
PYTHON=.venv/bin/python ./tool/map_point_selector.sh \
  --camera --serial 048170110020 --exposure-us 30000 \
  --intrinsics config/camera_intrinsics.yaml \
  --map assets/maps/field.png \
  --ransac-threshold-m 0.05 \
  --output config/homography.yaml
```

交互：

- 选点期间 MindVision 相机持续打开；右侧实际相机画面逐帧刷新，并显示实时 FPS。
- 车辆检测在后台线程运行，较慢时只跳过旧待检测帧，不阻塞相机画面和按钮操作。
- 保存时把当前实时帧写为 `source_image`，相机在退出选择界面后关闭。
- 左上是地图，右上是实际相机观测；左键先点右侧相机画面的地面点，再点左侧
  地图对应世界点。
- 第 4 对标定点完成后立即拟合 H，并在地图显示投影预览。
- 滚轮：缩放；右键拖动：平移。
- 左侧地图下方显示并可点击 `计算/更新 H`、`进入独立验证`、`确认验证`、
  `撤销上一步`、`清空并重置`、`保存配置并退出`、`取消且不保存`。
- 鼠标移到按钮上会在左侧说明区显示该按钮的完整功能解释。
- 右侧实际相机画面下方显示带时间戳的实时日志；相机刷新期间每秒自动更新
  FPS、刷新帧数、标定点/验证点数量和 H 状态，不依赖用户点击。
- 坐标变换由 `tool.map_point_selector.image_canvas` 恢复真实像素；
  世界/地图像素转换复用 `localization.coordinate`。
- 提供有效 `--intrinsics` 时，每个实时帧都会先通过与运行时相同的 `Undistorter`。
- `--no-detection` 可关闭车辆模型，仅保留选点功能。

至少 4 对标定点，建议 8–12 对并均匀覆盖场地。`独立验证模式` 下新增的验证点不参与
H 拟合。保存时会写入 H、拟合内点/残差、验证误差、当前实时图像路径、相机元数据和
geometry_id。没有独立验证时 `valid` 保持 `false`；验证确认且 geometry_id 有效
时才写 `valid: true`。

## 6. homography_test.sh

用途：拟合 H、独立点误差、确认有效配置。

```bash
PYTHON=.venv/bin/python ./tool/homography_test.sh \
  --config config/homography.yaml \
  --intrinsics config/camera_intrinsics.yaml \
  --point 400 500 1.0 1.0 \
  --point 800 500 7.0 1.0 \
  --max-error-m 0.05 \
  --confirm \
  --report data/results/homography-validation.json \
  --output config/homography.yaml
```

行为：

- 恰好 4 点直接求解，多点 `cv2.findHomography + RANSAC`。
- 检查共线、重复、非有限点、H 秩/可逆、投影零分母。
- 验证点独立计算误差和场地边界。
- `--intrinsics` 检查 geometry_id 与分辨率。
- 无独立点或超误差阈值不设 `valid: true`。

## 7. detector_test.sh

用途：真实 YOLOv5 `.pt` 双层推理。

```bash
PYTHON=.venv/bin/python ./tool/detector_test.sh \
  --image path/to/frame.jpg \
  --headless --device cpu

PYTHON=.venv/bin/python ./tool/detector_test.sh \
  --camera --max-frames 10 --headless --device cpu
```

选项：

- `--vehicle-model`/`--armor-model` 可覆盖 `detector.yaml` 路径。
- `--view-only` 仅取图显示。
- `--device auto/cpu/cuda:0`。

输出 JSON 包含车辆框、置信度和每辆车 ROI 内的装甲板 robot_id/全图框。
不是只检查权重存在：工具会执行真实网络前向与后处理。

## 8. tracker_test.sh

用途：实际运行主体跟踪器或回放导出记录。

```bash
PYTHON=.venv/bin/python ./tool/tracker_test.sh \
  --demo --frames 60 --headless \
  --inject-miss-every 25 --miss-length 2
```

`--demo` 链路：

```text
SyntheticCamera → SyntheticDetector → MultiObjectTracker
```

每帧打印：

- track 数量、匹配数量。
- `track_id:lifecycle`。
- 有效关联 cost。

可注入漏检验证 lost/recovery。GUI 绘制框、track_id、robot_id、lost 时间、
association cost、lifecycle 和 OCC 标志。

回放记录：

```bash
... path/to/tracker.jsonl --headless
```

## 9. kalman_debug.sh

用途：World Kalman 参数调试、遮挡/异常注入、诊断图。

```bash
PYTHON=.venv/bin/python ./tool/kalman_debug.sh \
  --simulate --frames 120 --dt 0.05 \
  --noise-m 0.08 \
  --outlier-every 20 \
  --occlusion-every 35 --occlusion-length 12 \
  --q-sigma-accel 2 --r-sigma-measurement 0.1 \
  --p0-sigma-position 0.2 \
  --gate-mahalanobis-sq 9.21 --max-predict-s 0.5 \
  --output data/results/kalman-debug.csv \
  --plot data/results/kalman-debug.png
```

主体调用：`WorldTrackEstimator → WorldKalmanFilter`。

CSV 字段包括：

- reference/raw/estimated/velocity。
- measurement_accepted/gate_rejected/is_predicted/timedout/reinitialized。
- Mahalanobis d²、gain、P 对角。
- lifecycle、missed_time、reject_reason。

输入模式：

```bash
... --input existing.csv --run-filter
```

无真值时图仍显示估计/诊断，但不产生绝对误差结论。

## 10. video_recorder.sh

用途：录制原始视频与每帧时间戳/相机元数据 sidecar。

```bash
PYTHON=.venv/bin/python ./tool/video_recorder.sh \
  --source mindvision --serial 048170110020 \
  --frames 300 --fps 30 --output data/videos/raw.mp4 --headless
```

输出：

- `.mp4` 原始图像。
- `.csv`：frame_id、单调时间戳、UTC 时间、宽高、metadata_json。

模拟源可用 `--source synthetic`。

## 11. trajectory_replay.sh

用途：轨迹回放、静态图、评估摘要。

```bash
PYTHON=.venv/bin/python ./tool/trajectory_replay.sh \
  data/results/trace_synthetic.jsonl \
  --report data/results/evaluation.json \
  --plot data/results/trajectory.png \
  --play --speed 1.0
```

接入主体：

- `evaluation.load_recording_rows/evaluate_records` 解析与指标。
- `visualization.MapView/TrajectoryBuffer` 地图回放。
- 原始、估计、预测、参考状态使用不同颜色/标记。

无真值时：

- 可回放与显示耗时/轨迹。
- 明确打印未输出 RMSE。
- `--report` 中 `position_rmse_m: null`。

## 12. benchmark.sh

用途：

1. 视频/MindVision/模拟输入采集吞吐。
2. 轨迹 JSONL/CSV/JSON 离线评估。

采集：

```bash
PYTHON=.venv/bin/python ./tool/benchmark.sh \
  --source mindvision --serial 048170110020 \
  --frames 300 --output data/results/benchmark.json \
  --csv data/results/capture-latency.csv
```

评估：

```bash
PYTHON=.venv/bin/python ./tool/benchmark.sh \
  --records data/results/trace_synthetic.jsonl \
  --output data/results/evaluation.json
```

输出：

- RMSE/MAE/P95（仅可信真值）。
- 速度误差（有真值速度）。
- 静止抖动、ID 切换、遮挡恢复时间。
- 各阶段耗时 mean/P50/P95/P99/max。
- capture/processing FPS。
- 不可用原因。

## 13. 主体运行入口

```bash
# 完整 synthetic GUI
./run.sh --source synthetic --frames 300

# 完整 synthetic 无窗口
./run.sh --source synthetic --headless --full-pipeline --frames 90 --json

# MindVision GUI（标定无效时明确显示 uncalibrated）
./run.sh --source industrial

# 阶段 A 确定性基础回归
./run.sh --source synthetic --headless --frames 300 --no-record --json
```

## 14. 输出与安全

- 标定/配置写入使用临时文件原子替换并保留 `.bak`。
- `config/camera_intrinsics.yaml`、`config/homography.yaml` 初始 `valid: false`。
- 轨迹记录先写临时 JSONL，正常完成后替换正式文件。
- 模型 checkpoint 反序列化前校验 pickle 全局引用白名单。
- 实机未标定或真值来源不可信时，工具明确提示，不输出伪造精度。
