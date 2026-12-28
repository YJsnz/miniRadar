# MiniRadar 核心算法

## 1. 双层 YOLOv5 检测

### 1.1 权重与网络

两份 27 赛季 `.pt` 是旧版 YOLOv5 checkpoint。`detector/yolov5.py` 内置推断所需的
`Conv/Bottleneck/C3/SPPF/Concat/Detect/Model`，反序列化前检查 pickle 引用的全局
对象白名单。车辆模型 5 类，装甲板模型 12 类，stride 为 `[8, 16, 32]`。

预处理：

1. BGR 图像 letterbox 到配置 `[height,width]`，填充灰度 114。
2. 保持纵横比，`ratio = min(new_h / old_h, new_w / old_w)`。
3. padding 左右/上下居中，再补齐到 stride 整数倍。
4. BGR→RGB、HWC→CHW、`float32 / 255`，增加 batch 维。

### 1.2 后处理

网络输出已解码为 `[cx,cy,w,h,objectness,class...]`。

```text
score = objectness × class_probability
```

仅保留配置目标类别和置信度阈值以上候选，转换到 `xyxy`，执行类别感知 NMS。
不同类别框加上类别编号偏移，避免跨类别互相抑制。最终最多保留配置上限数量。

### 1.3 ROI 第二层

1. 第一层只输出 `target_classes`，车辆配置为 `[car]`。
2. 对每个车辆框按 `roi_margin_ratio` 扩展并裁剪到图像。
3. ROI 先 letterbox 到 `roi_canvas_size`，再进入装甲板模型输入尺寸。
4. 装甲板模型输出在 ROI 局部坐标系。
5. 逆变换：

```text
s = ROI × ratio + padding
u = (s - padding) / ratio
```

6. 恢复 ROI 偏移并裁剪到车辆 crop 与全图边界，过滤零/负宽高。
7. 对重叠车辆 ROI 产生的重复装甲板执行全局 IoU 去重。

空 ROI、无交集框或裁剪后退化框直接跳过，不提交无效检测。

## 2. Box Kalman 跟踪

每条轨迹状态：

```text
x = [cx, cy, w, h, v_cx, v_cy, v_w, v_h]^T
z = [cx, cy, w, h]^T
```

其中位置/尺寸为像素，速度为像素/秒。状态转移矩阵：

```text
F(dt) =
[1 0 0 0 dt 0  0  0]
[0 1 0 0 0  dt 0  0]
[0 0 1 0 0  0  dt 0]
[0 0 0 1 0  0  0  dt]
[0 0 0 0 1  0  0  0]
[0 0 0 0 0  1  0  0]
[0 0 0 0 0  0  1  0]
[0 0 0 0 0  0  0  1]
```

`H=[I4 0]`。过程噪声采用离散白加速度 `Q=G diag(σ²) G^T`，测量噪声 `R` 对角。
更新使用 Joseph 形式并对称化：

```text
S = H P H^T + R
K = P H^T S^-1               # 代码用线性方程求解，不显式求逆
P = (I-KH)P(I-KH)^T + K R K^T
```

预测后宽高强制保持正值。无效 `dt`、非有限状态或奇异协方差直接报错。

## 3. IoU 门控与匈牙利关联

预测框与当前车辆检测的代价：

```text
IoU = intersection / union
cost = 1 - IoU
valid ⇔ IoU ≥ min_iou
```

低于 `min_iou` 的项设为禁止。`scipy.optimize.linear_sum_assignment` 对替换为
大惩罚的矩形矩阵求解，求解后再按原始有限代价和门控阈值过滤，绝不接受门控外
关联。空轨迹/空检测有专门处理。

未匹配检测创建新 `track_id`；未匹配轨迹仅预测。轨迹不把预测框当成新检测。

## 4. 生命周期

```text
tentative --命中 min_hits--> confirmed
tentative --漏检------------> deleted
confirmed --漏检------------> lost
lost --重新匹配-------------> confirmed
lost --missed_time > max_lost_s --> deleted
```

`age` 表示已处理帧数，`hits` 表示真实匹配次数，`missed_time_s` 只累计未匹配帧
间隔。tentative 单帧漏检立即清理，避免误检长期占用 ID。删除后不重用
`track_id`。

## 5. 身份管理与冲突处理

身份只来自 `ArmorDetection.robot_id`，不从 `track_id` 推导。

单轨迹 `IdentityAccumulator`：

- 每帧先把已有证据乘 `decay`。
- 同一帧同一 `robot_id` 只取最大置信度，避免多块装甲板重复加权。
- 低于 `min_confidence` 的观测忽略。
- 同帧前两名置信度差小于 `conflict_margin` 时判为冲突，该帧不增加任何证据。
- 证据达到 `confirm_evidence` 且命中至少 `min_hits` 才确认。
- 已有身份切换给挑战者时，需要挑战者证据比当前身份高 `switch_margin`。
- 成功切换后清除旧身份主证据，避免逐帧来回跳变。

`IdentityManager` 在整帧结束后对活跃轨迹做全局抑制：同一 `robot_id` 只输出给
证据最强的一条活跃轨迹，其余轨迹该帧输出 `None`。遮挡/丢失期间证据自然衰减，
但不会因单帧类别误识别立即改变身份。

## 6. 遮挡

`OcclusionManager` 计算其他目标框覆盖漏检目标框的面积比例：

```text
cover = intersection_area / target_area
```

未匹配轨迹若被其他轨迹覆盖超过阈值，标记 `occluded=true`。该轨迹仍只执行
Box Kalman 预测，不执行测量更新，`hits` 不增加。重新匹配后清除遮挡标志并恢复
`confirmed`。

## 7. 相机去畸变

内参模型：

- `K`：3×3 相机矩阵。
- `D`：OpenCV 五参数 `[k1,k2,p1,p2,k3]`。
- `K_new`：矫正后的相机矩阵。
- `image_size`：`[width,height]`。

构造 `Undistorter` 时预计算：

```python
cv2.initUndistortRectifyMap(K, D, None, K_new, image_size, cv2.CV_16SC2)
```

每帧完整执行 `cv2.remap`。帧分辨率与标定尺寸不一致时直接拒绝，不做隐式缩放。

## 8. 单应性与落地点

默认落地点为车辆框底边中心：

```text
ground_uv = ((x1+x2)/2, y2) + configured_offset
```

这是单平面接触点近似，误差会受车辆姿态、框底边和视角影响。

图像像素到世界米：

```text
[a,b,c]^T = H [u,v,1]^T
X = a/c, Y = b/c
```

单应性要求：

- 至少 4 组非退化对应点；4 点直接求解，更多点使用 RANSAC，阈值单位为米。
- 拟合前检查重复点、共线/退化点、非有限输入。
- H 必须有限、3×3、满秩、可逆。
- 投影逐点检查分母相对尺度；分母接近零时拒绝。
- 世界坐标必须在 `X∈[0,width_m], Y∈[0,height_m]` 内。
- 独立验证点不得参与拟合，并保存每点误差、平均/最大误差。

`geometry_id` 绑定 K/D/K_new、分辨率等几何字段；内参和单应性的 ID、分辨率不
匹配时拒绝定位。

## 9. 世界坐标卡尔曼

每 `track_id` 状态：

```text
x = [X, Y, Vx, Vy]^T
z = [Xm, Ym]^T
```

```text
F = [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]]
H = [[1,0,0,0],[0,1,0,0]]
G = [[dt²/2,0],[0,dt²/2],[dt,0],[0,dt]]
Q = G diag(sigma_ax²,sigma_ay²) G^T
R = diag(sigma_x²,sigma_y²)
```

初始化使用首次有效测量，速度 0，位置/速度协方差分别按 P0。预测、更新严格按
变 `dt` 执行；增益通过 `np.linalg.solve` 求解，协方差使用 Joseph 形式并
`P=(P+P^T)/2`。

创新马氏距离：

```text
d² = y^T S^-1 y
```

超过 `gate_mahalanobis_sq` 时拒绝更新，状态/协方差保持预测值。连续未接受测量
累计 `missed_time_s`；超过 `max_predict_s` 后 `TargetState.xy_m` 输出 `null`。
恢复时若距上次接受测量超过 `max_predict_s`，以恢复测量重新初始化位置、速度
归零并恢复 P0。删除轨迹时同步移除滤波器。

## 10. 评估指标

`evaluation/metrics.py` 定义：

- 位置误差：欧氏距离 RMSE、MAE、P95。
- 速度误差：有真值速度时计算 RMSE、MAE、P95。
- 静止抖动：静止真值段内，估计点相对该段均值的径向 RMS。
- ID 切换：按 `truth_id` 对齐，相邻出现之间 `track_id` 变化次数。
- 遮挡恢复时间：从连续 `truth_occluded=true` 开始，到重新可见并获得有效估计
  的时间。
- FPS 与耗时：capture/processing FPS，各阶段 mean/P50/P95/P99/max。

绝对位置指标必须同时满足：

1. 存在非空 `truth_x_m/truth_y_m`（或 reference 坐标）。
2. `truth_source` 明确且不是 `none/unknown/unavailable`。

否则 `absolute_position_metrics_available=false`，RMSE/MAE/P95 均为 `null`。
Synthetic 真值只用于算法回归，不能作为实机定位精度。
