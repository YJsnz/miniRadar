# MiniRadar 算法说明

本文记录 MiniRadar 从图像像素到世界坐标位置、速度的数学定义、处理顺序、数值约束和当前实现状态。模块划分见 [architecture.md](architecture.md)，标定操作见 [calibration.md](calibration.md)。

## 1. 基本假设与符号

- 固定相机、单平面场地；车辆跟踪落地点位于标定平面上。
- 相机图像坐标：`u` 向右、`v` 向下，单位为像素。
- 世界坐标：`X` 向右、`Y` 向上，原点在场地左下角，单位为米。
- 默认场地：`8.0 m × 8.0 m`，地图比例尺 `100 px/m`。
- 时间戳 `t` 为单调时间，单位为秒；处理时间间隔 `dt = t_k - t_{k-1}`。
- 车辆框使用 `bbox_xyxy = (x1, y1, x2, y2)`；宽 `w = x2 - x1`，高 `h = y2 - y1`。

## 2. 相机畸变矫正

内参模型为针孔相机加 OpenCV 五参数畸变：

```text
K = [[fx, 0, cx],
     [0, fy, cy],
     [0,  0,  1]]
D = [k1, k2, p1, p2, k3]^T
```

实现顺序：

1. 读取 `camera_intrinsics.yaml`，校验 `valid == true`、`K/K_new` 为有限 3×3 矩阵、`D` 长度为 5、`image_size` 为 `[宽, 高]`。
2. 使用 `cv2.initUndistortRectifyMap(K, D, None, K_new, image_size, cv2.CV_16SC2)` 预计算映射表。
3. 每帧执行 `cv2.remap` 得到与输入同尺寸的矫正图。
4. 校验当前帧尺寸与内参 `image_size` 完全一致；不一致直接报错，不隐式缩放或裁剪。
5. 标定选点、单应性拟合、验证和主流程必须使用同一套 `K_new`、尺寸、ROI 和去畸变映射；`geometry_id` 不一致时拒绝定位。

当前 `tool/camera_undistort` 已实现上述检查与可视化；`localization/` 核心模块仍待封装。

## 3. 两级目标检测

### 3.1 第一层：车辆检测

1. 原始图像或去畸变图像经 letterbox 保持宽高比缩放到模型输入尺寸（车辆模型默认 `640×640`），空白区域以像素值 114 填充。
2. BGR 转 RGB，转 `NCHW` 浮点张量并除以 255；训练/推理均使用 PyTorch 设备（`auto` 优先 CUDA，其次 MPS，最后 CPU）。
3. 旧版 YOLOv5 整模型 `.pt` 通过兼容层注册 `models.common` / `models.yolo`，前向解码：

```text
decoded[:, :, 0:2] = ((sigmoid(pred_xy) * 2 - 0.5) + grid) * stride
decoded[:, :, 2:4] = (sigmoid(pred_wh) * 2)^2 * anchor_grid
score = objectness * class_score
class_id = argmax(class_scores)
```

4. 仅保留配置的 `target_classes`（默认 `car`），按置信度阈值过滤，执行逐类别贪心 NMS，再按 letterbox 逆变换恢复到原始图像像素坐标。
5. 输出 `VehicleDetection` 列表，包含 `bbox_xyxy`、`confidence`、`class_id`、`class_name`。

模型输出约定为 `[cx, cy, w, h, objectness, class_scores...]`；实现应校验类别数与配置一致，并丢弃非有限或宽高不大于 1 像素的框。

### 3.2 第二层：ROI 内装甲板与身份检测

对每个车辆框执行：

1. 将车辆框裁剪到全图范围；裁剪后宽或高不足 1 像素的贴边框跳过装甲板检测，不中断整帧。
2. 对裁剪区域做 letterbox 到 `roi_canvas_size`（默认 `640×640`），得到 `VehicleRoi`。
3. 在 ROI 画布上运行装甲板检测模型（默认输入 `1280×1280`），类别名（如 `B1–B5`、`B7`、`R1–R5`、`R7`）作为 `robot_id` 候选。
4. 将 ROI 画布坐标反算回全图坐标：

```text
x_src = (x_canvas - pad_x) / scale_x + x1_crop
y_src = (y_canvas - pad_y) / scale_y + y1_crop
```

其中 `scale_x = resized_width / crop_width`，`scale_y = resized_height / crop_height`，最后裁剪到全图边界。

5. 输出 `ArmorDetection` 列表并挂到对应 `VehicleDetection.armor_candidates`。

当前 `detector/` 已实现两级调度、ROI 逆变换、NMS 和绘制；模拟检测器 `SyntheticDetector` 输出同样结构但显式标记 `simulated: true`。

## 4. 多目标跟踪

### 4.1 车辆框卡尔曼滤波（已实现：`tracking/box_kalman.py`）

每条轨迹使用 8 维状态和 4 维观测：

```text
x = [cx, cy, w, h, vx, vy, vw, vh]^T
z = [cx, cy, w, h]^T
```

单位：位置/尺寸为像素，速度为像素/秒。状态转移矩阵 `F` 随 `dt` 更新：

```text
F = [[I4, dt * I4],
     [0,      I4]]
H = [I4, 0]
```

设四维独立随机加速度为 `a`，`sigma_accel` 为加速度标准差：

```text
G = [[0.5 * dt^2 * I4],
     [dt * I4]]
Q = G * sigma_accel^2 * G^T
R = sigma_measurement^2 * I4
```

预测与更新：

```text
x_pred = F x
P_pred = F P F^T + Q
y = z - H x_pred
S = H P_pred H^T + R
K = P_pred H^T S^-1        （通过 np.linalg.solve 求解，不显式求逆）
x = x_pred + K y
P = (I - K H) P_pred (I - K H)^T + K R K^T    （Joseph 形式并对称化）
```

初始化与约束：

- 首次观测：位置与宽高取测量值，速度设为 0；位置协方差取 `R`，速度协方差取 `initial_velocity_std_px_s^2`。
- 预测/更新后将宽高限制为不小于 `min_width_px`、`min_height_px`；若因此被截断，对应负速度置为 0。
- `dt` 必须为有限正数；更新前检查测量维数、有限性以及宽高为正。
- `BoxKalmanFilter` 本身不做关联门控；门控应由关联层根据 `IoU` 和/或马氏距离完成。

### 4.2 关联与生命周期（已实现）

实现位于 `tracking/association.py`、`tracking/hungarian.py`、`tracking/tracker.py` 与 `management/lifecycle.py`：

1. 对预测框和当前帧真实车辆检测计算 `cost = 1 - IoU`；`association.py` 同时生成门控掩码。
2. 门控条件为 `IoU >= iou_gate` 且 `cost <= max_cost`。匹配前将非门控组合的代价置为大惩罚值，匹配后再逐一检查掩码与 `max_cost`，绝不接受无效关联。
3. 使用 `scipy.optimize.linear_sum_assignment` 求解矩形代价矩阵；空轨迹、空检测和全部门控失败均返回完整未匹配列表，`cost_matrix` 与 `gate_mask` 保留供工具诊断。
4. 未匹配检测在允许时初始化 tentative 轨迹，并作为当前帧匹配检测参与本帧落地点定位；未匹配轨迹只使用 Box Kalman 预测，不更新状态。
5. `LifecyclePolicy` 按 `tentative → confirmed → lost → deleted` 管理生命周期；确认需达到 `min_hits`，tentative 超过 `tentative_max_age_s` 删除，confirmed/lost 的丢失时长超过 `min(max_lost_s, confirmed_max_age_s)` 后删除。
6. 轨迹预测和更新后宽高保持正值；删除轨迹时同步清理身份证据、世界坐标滤波器和历史轨迹。

### 4.3 身份管理（已实现）

实现位于 `tracking/identity.py`：

- `track_id` 与模型输出的 `robot_id` 分离；一个轨迹可暂时没有 `robot_id`。
- 每条轨迹保存最近 `history_size` 次有效装甲板观测；对每个 `robot_id` 统计命中次数与每帧平均置信度。
- 只有命中次数达到 `confirmation_hits` 的身份才能被确认；已有身份只有在新身份的累计证据比当前身份高出 `switching_margin` 时才切换，单帧误识别不会立即导致身份跳变。
- 未检测到装甲板时不改变已确认身份，也不删除轨迹；轨迹仍由车辆框维持，超过丢失时限才清理。

## 5. 落地点与单应性定位

### 5.1 落地点提取

默认取车辆框底边中心：

```text
u_g = (x1 + x2) / 2
v_g = y2
```

`VehicleDetection.ground_point_uv` 已按此计算。该点只是二维平面上的近似接地点，存在车辆姿态、框抖动和透视误差；如需固定像素偏移，应配置化并记录假设。

只允许对当前帧真实匹配的车辆检测生成世界测量；不得把仅由 Box Kalman 预测的框投影后当作新测量。

### 5.2 单应性变换

图像像素 `[u, v, 1]^T` 到世界坐标 `[X, Y]^T`：

```text
[a, b, c]^T = H * [u, v, 1]^T
X = a / c
Y = b / c
```

约束：

- 至少 4 组非退化对应点；推荐 8–12 组均匀覆盖场地边缘和内部。
- 恰好 4 点时使用直接解；多于 4 点时使用 `cv2.findHomography(..., cv2.RANSAC, threshold)`，阈值单位为米（工具默认 `0.05 m`）。
- 校验 `H` 为有限 3×3、秩为 3、分母 `c` 不为 0，并检查结果是否落在场地范围内。
- 用独立于拟合点的验证点计算误差：

```text
e_i = || [X_pred, Y_pred] - [X_ref, Y_ref] ||_2
mean_error = mean(e_i)
max_error = max(e_i)
```

- 标准验证流程必须至少有一组独立验证点，且人工确认后才能设置 `validation_confirmed: true`；不能仅凭拟合内点证明精度。雷达控制台的四点快速外参标定走独立的显式模式：配置必须带 `calibration_method: field_four_point` 且 `validation_confirmed: false`，加载器才允许其作为现场快速映射使用；该模式不宣称独立验证精度。

实现位于 `localization/perspective.py`、雷达控制台与 `tool/homography_test`：`fit_homography`、`build_field_four_point_homography`、`project_points`、`validate_validation_points` 和 `Homography` 类统一完成拟合、RANSAC 内点、分母/秩/有限性检查、四点显式模式、独立验证误差和交互投影；主流程通过 `Homography.from_mapping`、`check_intrinsics` 强制校验 `valid`、验证状态/显式四点模式与 `geometry_id`。

## 6. 世界坐标状态估计

每条轨迹对应一个 4 维卡尔曼滤波器（已实现于 `estimation/world_kalman.py`）：

```text
x = [X, Y, Vx, Vy]^T
z = [X_m, Y_m]^T
```

连续时间匀速模型离散化：

```text
F = [[1, 0, dt, 0],
     [0, 1, 0, dt],
     [0, 0, 1, 0],
     [0, 0, 0, 1]]
H = [[1, 0, 0, 0],
     [0, 1, 0, 0]]
G = [[dt^2/2, 0],
     [0, dt^2/2],
     [dt, 0],
     [0, dt]]
Q = G diag(sigma_ax^2, sigma_ay^2) G^T
R = diag(sigma_x^2, sigma_y^2)
```

预测与更新与 Box Kalman 相同：

```text
x_pred = F x
P_pred = F P F^T + Q
y = z - H x_pred
S = H P_pred H^T + R
K = P_pred H^T S^-1        （用线性方程求解）
x = x_pred + K y
P = (I - K H) P_pred (I - K H)^T + K R K^T
```

初始化与门控：

- 首次有效测量：位置取 `z`，速度置 0；位置/速度初始标准差来自 `config/kalman.yaml`。
- 创新平方马氏距离 `d^2 = y^T S^{-1} y` 用于异常测量门控；二维 99% 卡方阈值初始值约 `9.21`。超门限测量拒绝更新，保留预测或标记异常。
- `dt <= 0`、异常长间隔或非有限值不得进入常规预测；`dt > max_dt_s` 或间隔超过 `reset_after_gap_s` 时按配置重置/重新初始化。
- 遮挡或异常只调用 `predict`，超过 `max_predict_s` 后不再输出有效位置；目标恢复后正常关联更新，长时间丢失则重新初始化。
- 每条轨迹只预测一次/帧，避免重复调用导致状态漂移。
- `P` 使用 Joseph 形式并强制对称化；测试中检查对称性与半正定容差。

配置起点见 `config/kalman.yaml`：

```text
sigma_accel_mps2: [2.0, 2.0]
sigma_measurement_m: [0.10, 0.10]
initial_position_std_m: 0.2
initial_velocity_std_mps: 2.0
gate_mahalanobis_sq: 9.21
max_predict_s: 0.5
min_dt_s: 1e-6
max_dt_s: 0.5
reset_after_gap_s: 0.5
```

这些值只是开发起点，必须通过真实场地静止/匀速/遮挡轨迹调整；不能用滤波器掩盖地图系统性偏差。`WorldEstimator` 负责每条轨迹的预测、异常测量门控、预测超时与长间隔重建，`TargetManager` 把结果封装为 `TargetState` 并保留原始测量与估计的区别。

## 7. 记录与评估

有参考真值时评估：

- 定位误差：RMSE、MAE、P95（按 `X/Y` 和欧氏距离分别统计）。
- 静止抖动：静止目标位置标准差或峰峰值。
- 速度误差：与时间对齐真值比较。
- 遮挡恢复时间、ID 切换次数、丢帧/预测占比。
- 采集/处理 FPS 和各阶段耗时（P50、P95、最大值）。

没有真值时只报告可计算的抖动、延迟、FPS、轨迹平滑度等指标，不报告绝对定位 RMSE。参考真值必须附带来源、采集时间和目标对齐方式。

## 8. 实现状态速查

| 算法环节 | 状态 | 位置 |
|---|---|---|
| 去畸变映射与校验 | 已实现 | `localization/undistort.py` / `tool/camera_undistort` |
| 两级 YOLOv5 检测与 ROI 还原 | 已实现 | `detector/` |
| 模拟检测 | 已实现 | `detector/synthetic.py` |
| 8 维 Box Kalman | 已实现 | `tracking/box_kalman.py` |
| IoU 关联、匈牙利、生命周期、身份 | 已实现 | `tracking/`、`management/lifecycle.py` |
| 落地点与单应性投影 | 已实现 | `localization/ground_point.py`、`localization/perspective.py` |
| 4 维 World Kalman 与异常门控 | 已实现 | `estimation/world_kalman.py`、`estimation/estimator.py` |
| 轨迹记录与指标 | 已实现 | `evaluation/`、`tool/` |

软件实现已通过确定性模拟和自动化测试。真实相机、实地标定、真实模型识别效果和实车定位/速度指标仍需现场验证，不能由模拟测试替代。
