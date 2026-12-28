# MiniRadar 标定与实机验收

## 1. 原则

- 真实标定默认 `valid: false`，不得用单位矩阵、模拟单应性或估计内参冒充实测。
- 内参和单应性通过 `geometry_id`、`image_size` 绑定。
- 更换镜头、焦距、分辨率、ROI 或相机位置后，旧标定失效。
- 拟合点与独立验证点必须分开；只用参与拟合的四个点不能证明精度。
- 实机精度报告必须保留原始图和 JSON 报告；无真值时不报告定位 RMSE。

## 2. 当前设备

2026-12-27 实机枚举：

| 项目 | 值 |
|---|---|
| 型号 | MindVision MV-SUA133GC |
| 序列号 | `048170110020` |
| 接口 | USB 3.0 |
| SDK | 2.1.0.36 |
| 原始输出 | 1280×1024 BGR8 uint8 |
| 初始曝光 | 约 11001.68 μs |
| 初始模拟增益 | SDK 报告 64（2×） |

`Camera/Data/048170110020.mvdat` 是 824 字节私有数据，不含可供 OpenCV 使用的
K/D。SDK `CameraGetUndistortParams` 实测返回：

```text
enabled = 0
width = 0, height = 0
cameraMatrix = [0,0,0,0]
distCoeffs = [0,0,0,0,0]
```

因此不能从 SDK 获得真实内参。

## 3. 真实内参标定流程

### 3.1 准备

需要：

- 平整棋盘格（推荐 9×6 或 8×5 内角点，具体以实物为准）。
- 实测方格边长 `square_mm`。
- 相机固定焦距和分辨率不再变化。
- 至少 20 张有效图；覆盖画面中央、四角、不同距离和不同倾角。

### 3.2 采集

```bash
PYTHON=.venv/bin/python ./tool/camera_intrinsics.sh capture \
  --serial 048170110020 \
  --columns 9 --rows 6 --square-mm 25.0 \
  --exposure-us 30000 \
  --output data/calibration/intrinsics
```

采集窗口操作：

- 空格：检测到完整棋盘格后保存。
- Q/ESC：结束采集。

`camera_metadata.json` 记录设备、分辨率、SDK、镜头/对焦人工说明和棋盘规格。

### 3.3 求解

```bash
PYTHON=.venv/bin/python ./tool/camera_intrinsics.sh calibrate \
  --images data/calibration/intrinsics \
  --columns 9 --rows 6 --square-mm 25.0 \
  --max-rms-px 2.0 \
  --output config/camera_intrinsics.yaml
```

输出包括：

- K、D（五参数）、K_new、image_size。
- 整体 RMS、逐图 RMS、accepted/rejected 列表。
- `quality_check` 和 `valid`。
- 基于设备/分辨率/内参档案的 `geometry_id`。
- `config/camera_intrinsics.yaml.report.json`。

当前状态：`config/camera_intrinsics.yaml` 保持 `valid: false`，因为工作区没有
棋盘格实物规格、棋盘格实拍图或可执行的物理多姿态采集。

### 3.4 去畸变检查

```bash
PYTHON=.venv/bin/python ./tool/camera_undistort.sh \
  --input data/calibration/intrinsics/view_0001.png \
  --intrinsics config/camera_intrinsics.yaml \
  --grid --headless \
  --output data/results/undistort-comparison.png
```

对照图检查直线边缘是否恢复、四角是否缺失、分辨率是否一致。工具调用
`localization/undistort.py` 的 `Undistorter`，不复写 remap 算法。

## 4. 地图与单应性标定

### 4.1 地图

默认 8.0 m×8.0 m、100 px/m、原点左下、X 向右、Y 向上。

```bash
PYTHON=.venv/bin/python ./tool/map_generator.sh \
  --width-m 8 --height-m 8 --pixels-per-meter 100 --grid-m 1 \
  --output assets/maps/field.png
```

### 4.2 对应点

建议先完成内参标定。选点期间 MindVision 相机会保持打开，右侧实际相机画面逐帧
实时刷新。提供有效 `--intrinsics` 时每帧先执行与运行时相同的全图去畸变，保证
选点图和 H 使用同一 `K_new`、分辨率和矫正坐标系。

同一窗口已集成真实车辆检测和跟踪：后台线程运行两层 YOLOv5 与 Box Kalman，
右侧相机画面叠加车辆框、`track_id` 和 `robot_id`；H 一旦计算成功，左侧地图
立即显示真实检测框底边中心对应的车辆位置、速度箭头和历史轨迹。无需再切换到
另一个程序。`--no-detection` 可显式只做标定选点。

每次启动工具都从 0 对标定点开始，不自动载入 `config/homography.yaml` 中的
旧点或旧 H。只有点击 `保存配置并退出` 才会覆盖该文件；点击取消或直接关闭时，
旧配置保持不变。

```bash
PYTHON=.venv/bin/python ./tool/map_point_selector.sh \
  --camera --serial 048170110020 --exposure-us 30000 \
  --intrinsics config/camera_intrinsics.yaml \
  --map assets/maps/field.png \
  --ransac-threshold-m 0.05 \
  --output config/homography.yaml
```

操作：

- 左侧显示地图，右侧显示实际相机观测；先在右侧点击相机画面中的地面落地点，
  再在左侧点击对应米制位置。
- 每完成一对自动记录；满 4 对后立即拟合 H 并在地图显示投影预览。
- 滚轮缩放、右键拖动平移、Z 撤销、R 重置、F 重新拟合。
- 点击左侧地图下方的 `进入独立验证` 按钮进入独立验证模式；此时 H 固定，继续在图像
  和地图选择独立验证点。
- 点击 `确认验证` 按钮确认独立验证。
- 点击 `保存并退出` 保存并退出，`取消` 取消不写入。
- 左侧地图下方同时提供 `计算/更新 H`、`撤销上一步`、`清空并重置` 等可点击
  按钮，不要求记忆字母快捷键；鼠标悬停会显示按钮功能说明。
- 右侧实际相机画面下方持续显示带时间戳的实时日志：每秒自动更新 FPS、刷新
  帧数、标定点/验证点进度和 H 状态，无需先点击。
- 标定点至少 4 对且尽量均匀覆盖场地；验证点不能参与 H 拟合。

保存的 `homography.yaml` 会包含：

- 实时计算的 `H`、拟合内点和标定对应点。
- 拟合点残差（仅用于预览，不能作为独立精度）。
- 独立验证点逐点和 mean/max 误差。
- `source_image`（保存时当前实时/矫正帧）、`camera_source`、`camera_metadata`。
- 有有效内参时写入相同 `geometry_id`。

工具仍支持 `--image path` 离线回放选点。若没有有效内参，H 可以正常计算和保存，
写入 `raw:<width>x<height>` 几何标识；完成独立验证后会标记原始像素 H 已验证。
此后 `./run.sh --source industrial` 可在未去畸变的原始相机像素上用该 H 显示
实车地图位置，状态明确区分 `raw_homography_verified/unconfirmed`，不会冒充
完成了镜头内参标定。若未完成独立验证，H 仍可用于临时显示，但 `valid=false`。

### 4.3 拟合与独立验证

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

独立验证点建议：

- 至少 6–10 个，覆盖四角、中心、边缘和实际车辆活动区域。
- 每个点物理坐标由卷尺/场地标记独立获得，不能从 H 反推。
- 报告每点预测坐标、参考坐标、欧氏误差、是否在场地内。
- 超过误差限制时不设 `valid: true`。

当前状态：`config/homography.yaml` 保持 `valid: false`。缺少固定相机下的 8×8
场地实拍、实测地面点和独立验证点，因此没有虚构 H 或场地误差。

## 5. geometry_id 一致性

定位前会严格检查：

1. 内参 `valid=true`，K/K_new 可逆、D 五个有限参数。
2. 单应性 `valid=true`，H 有限、3×3、秩 3。
3. 两者 `geometry_id` 相同。
4. 两者 `image_size` 相同，并等于运行帧尺寸。
5. H 的 `map_size` 与 `map.yaml` 一致。

任何不一致都会抛出 `GeometryMismatchError` 并拒绝定位。

## 6. 实机帧率与曝光验收

`camera_test` 现在支持曝光扫描和 JSON 报告：

```bash
PYTHON=.venv/bin/python ./tool/camera_test.sh \
  --exposure-sweep 5000,11000,22000,30000,32400 \
  --frames 30 --headless \
  --report data/results/hardware-camera-acceptance.json
```

2026-12-27 在当前室内、1280×1024、增益 64 下的实测结果：

| 请求曝光 μs | SDK 实际曝光 μs | 实测 FPS | 平均亮度 | 亮度标准差 | 有效 | SDK 丢帧 |
|---:|---:|---:|---:|---:|---|---:|
| 5000 | 4994.39 | 82.38 | 9.51 | 9.16 | 是 | 0 |
| 11000 | 11001.68 | 87.03 | 18.65 | 19.67 | 是 | 0 |
| 22000 | 21995.57 | 45.17 | 35.20 | 37.58 | 是 | 0 |
| 30000 | 29997.51 | 33.13 | 46.90 | 48.60 | 是 | 0 |
| 32400 | 32397.31 | 30.58 | 3.31 | 1.99 | 否 | 0 |

结论：

- 5–30 ms 曝光随曝光时间增加亮度单调增加，均无 SDK 丢帧。
- 32.4 ms 实测画面异常变暗，`brightness_drop_anomaly=true`，当前固件/场景下
  不建议使用最大档。
- 当前室内暗光可使用 30000 μs、约 33 FPS；这只是当前照明下的验证，不是相机
  固定推荐曝光。现场照明变化后应重新执行扫描。
- 11000 μs 属开发起点；当前室内经实测后将 `camera.yaml` 配置为 30000 μs、
  gain 160，现场照明变化时仍需重新验证。

随后对暗光画面验证了 SDK 模拟增益（范围 64～256，实际增益步长 0.03125）：
30 ms 曝光下，增益 64/128/160/192 的平均亮度约为 25/49/72/87，稳定帧率约
33 FPS。当前 `camera.yaml` 已设为 `exposure_us: 30000`、`gain: 160`，避免仅用
软件滤镜提亮相机画面。不同照明环境仍需重新验证。

原始报告：

```text
data/results/hardware-camera-acceptance.json
data/results/hardware-acceptance.json
```

## 7. 实机验收状态清单

已验证：

- USB3 枚举、序列号和 SDK 版本。
- 1280×1024 BGR8 实帧捕获。
- 5/11/22/30/32.4 ms 曝光响应、吞吐与 SDK 丢帧。
- 两份 YOLOv5 权重真实 CPU 推理。
- MindVision 实帧进入 GUI 数据路径。

未验证，且禁止用模拟结果替代：

- 真实相机内参 K/D、重投影 RMS。
- 真实全图去畸变效果。
- 真实场地单应性矩阵。
- 独立场地参考点误差。
- 真实相机/车辆下的定位 RMSE、速度误差、ID 切换与遮挡恢复。
- 长时间运行温升、丢帧和运动目标稳定性。

上述缺项来自物理标定数据未提供。完成棋盘格采集和实地点对后才能把对应配置从
`valid: false` 改为 `true` 并重新生成实机报告。
