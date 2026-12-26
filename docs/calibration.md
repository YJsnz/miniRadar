# MiniRadar 标定指南

本文给出从相机内参标定、去畸变验证、地图准备到单应性选点与独立验证的完整操作流程。所有命令都在项目根目录执行；工具支持任意工作目录启动，但为便于路径核对，下面使用相对项目根目录的示例。

## 1. 标定对象与几何一致性

MiniRadar 需要两类几何标定：

1. **相机内参**：`config/camera_intrinsics.yaml`，保存 `K`、`D`、`K_new`、图像尺寸、棋盘格参数、重投影误差和 `geometry_id`。
2. **平面单应性**：`config/homography.yaml`，保存图像像素到世界米的 `H`、拟合对应点、独立验证点、误差统计和 `geometry_id`。

几何一致性要求：

- 标定与运行时必须使用完全相同的图像分辨率、ROI、去畸变映射 `K_new` 和坐标系；不隐式裁剪或缩放。
- `camera_intrinsics.yaml` 的 `geometry_id` 由相机模式、设备信息、分辨率、图像尺寸、`K`、`D`、`K_new`、镜头和对焦信息规范化后计算 SHA-256。
- 单应性文件的 `geometry_id` 必须与内参文件一致；不匹配、文件 `valid` 非 `true` 或尺寸不一致时，定位流程应拒绝输出世界坐标。
- 模板中的 `valid: false` 和 `null` 表示“未标定”，不得用单位矩阵或近似值冒充真实标定。
- `config/synthetic_camera_intrinsics.yaml` 与 `config/synthetic_homography.yaml` 是确定性模拟链路专用文件，显式标记 `simulated: true`，不属于真实标定结果。

## 2. 标定前准备

1. 固定相机支架，锁紧相机与镜头；标定后不要改变相机位置、角度、焦距、对焦环或分辨率。
2. 清洁镜头，避免逆光和严重过曝；测量棋盘格方格真实边长（单位 mm）并记录棋盘格内角点数（横向、纵向，不含外边框角点）。
3. 确认相机工作正常：

```bash
./tool/camera_test.sh --list
./tool/camera_test.sh --serial <相机序列号> --exposure-us 11000 --frames 150
```

多台相机时必须提供 `--serial`；单台相机可省略。若需要对固定曝光/序列号留档，可加：

```bash
./tool/camera_test.sh \
  --serial <相机序列号> \
  --exposure-us 11000 \
  --frames 60 \
  --headless \
  --save-config data/calibration/camera-setting.yaml
```

## 3. 相机内参标定

### 3.1 采集棋盘格图像

命令格式：

```bash
./tool/camera_intrinsics.sh capture \
  --output data/calibration/intrinsics \
  --columns 8 \
  --rows 6 \
  --square-mm 25.0 \
  --max-samples 40 \
  --exposure-us 11000 \
  --serial <相机序列号> \
  --lens "<镜头型号>" \
  --focus "<对焦状态或刻度>"
```

参数说明：

- `--columns`、`--rows`：棋盘格横/纵向**内角点**数量，必须按实际标定板填写，示例值不是通用值。
- `--square-mm`：实测方格边长，单位毫米。
- `--max-samples`：最多保存图片数；建议至少采集 20 张有效图像。
- `--lens`、`--focus`：人工留档字段，会写入采集元数据。

操作方式：

- 预览窗口检测到完整棋盘格后会绘制角点。
- 按 `Space` 保存当前帧；未检测到完整棋盘格时不会保存。
- 按 `Q` 或 `Esc` 结束采集。
- 图像保存为 `data/calibration/intrinsics/view_0001.png` 等，元数据保存为 `camera_metadata.json`。

采样建议：

- 覆盖画面中心、四角、上下左右边缘。
- 包含不同倾角、旋转角和透视变化，但不使用模糊、反光或角点不完整的图像。
- 标定板在每个姿态下占据画面足够面积，同时保证完整可见。

### 3.2 求解内参

命令格式：

```bash
./tool/camera_intrinsics.sh calibrate \
  --images data/calibration/intrinsics \
  --columns 8 \
  --rows 6 \
  --square-mm 25.0 \
  --output config/camera_intrinsics.yaml \
  --max-rms-px 2.0
```

处理逻辑：

1. 读取目录下 `.png/.jpg/.jpeg/.bmp/.tif/.tiff` 图像。
2. 使用棋盘格角点检测（`findChessboardCorners`，失败时尝试 `findChessboardCornersSB`）和亚像素细化。
3. 自动剔除无法读取、分辨率不一致或未检测到完整棋盘格的图片，并写入 `rejected_images`。
4. 至少需要 3 张有效图像；建议 20 张以上。调用 `cv2.calibrateCamera` 求 `K`、`D`，默认 `K_new = K`，并计算整体 RMS 和逐图重投影误差。
5. 写入内参 YAML 与同名报告 `config/camera_intrinsics.report.json`，已有 YAML 会先备份为 `.bak`。
6. 当整体 RMS 不超过 `--max-rms-px` 时设置 `quality_check.passed: true` 和 `valid: true`，进程返回 `0`；RMS 超限时返回 `1`，需重新采集图像或调整阈值后复检。

输出字段重点检查：

- `image_size`：`[宽, 高]`，必须与运行分辨率一致。
- `K`、`D`、`K_new`：均为有限数值；`D` 为 OpenCV 五参数 `[k1, k2, p1, p2, k3]`。
- `rms_px`、`reprojection_rms_px`：整体与全部角点加权重投影误差，单位像素。
- `accepted_images` / `rejected_images`：有效与剔除图像清单及原因。
- `geometry_id`：后续单应性标定绑定的几何档案 ID。
- `physical_validation_confirmed`：工具默认写 `false`；RMS 达标只代表数值解算通过，完成去畸变实图检查后可人工确认并记录。

## 4. 去畸变检查

使用静态图片检查：

```bash
./tool/camera_undistort.sh \
  --input data/calibration/intrinsics/view_0001.png \
  --intrinsics config/camera_intrinsics.yaml \
  --grid \
  --output data/results/undistort-comparison.png
```

或使用实时相机：

```bash
./tool/camera_undistort.sh \
  --camera \
  --serial <相机序列号> \
  --intrinsics config/camera_intrinsics.yaml \
  --frames 5 \
  --grid \
  --output data/results/undistort-live.png
```

检查项：

- 左侧原图、右侧去畸变图并排显示；叠加网格后观察直线是否明显弯曲。
- 观察画面边缘和四角，确认没有严重拉伸、黑边异常或裁切。
- 确认运行时帧尺寸与 `image_size` 一致；尺寸不一致时工具会直接报错。
- 若内参文件 `valid` 非 `true`、矩阵形状错误、`D` 不是 5 参数或包含非有限值，工具会拒绝处理。
- 实时模式多帧会重复覆盖同一输出路径；如需保留某一帧，应在检查后单独复制结果。

## 5. 地图准备

项目已提供 `config/map.yaml` 和 `assets/maps/field.png`（1254×1254，按横纵各 8 格、每格 1 m 解释）。如需重新生成米制网格地图：

```bash
./tool/map_generator.sh \
  --width-m 8.0 \
  --height-m 8.0 \
  --pixels-per-meter 100 \
  --grid-m 1.0 \
  --output assets/maps/field.png
```

可选参数：

- `--gui`：打开滑块预览窗口，调节场地宽高、比例尺和网格间距，按 `S` 确认、`Q`/`Esc` 取消。
- `--write-config`：同时重写 `config/map.yaml`（保留 `.bak`）。

注意：`assets/maps/field.png` 是项目已有的科技网格底图，直接运行默认命令会覆盖它；如需保留原图，请先输出到其他路径并核对后再替换。`--write-config` 会原子写入包含 `schema`、`image`、`width_m`、`height_m`、`grid_cells`、`pixels_per_meter`、`grid_m`、`origin`、`x_axis`、`y_axis` 的完整地图配置，并保留 `.bak` 备份。

## 6. 单应性对应点采集

### 6.1 准备输入图像与地图

- 相机图像应来自**已确认的去畸变输出坐标系**；如果去畸变关闭，则必须用同一原始图像坐标系进行选点和运行。
- 推荐在图像中放置或识别场地上的固定地面特征点（角点、边界交点、标记块等），并实际测量其世界坐标 `(X, Y)`（单位米）。
- 使用 `assets/maps/field.png` 作为右侧地图，或使用与 `config/map.yaml` 一致的生成地图。

### 6.2 启动选点工具

```bash
./tool/map_point_selector.sh \
  --image data/calibration/homography/reference.png \
  --map assets/maps/field.png \
  --width-m 8.0 \
  --height-m 8.0 \
  --geometry-id <camera_intrinsics.yaml 中的 geometry_id> \
  --output config/homography.yaml
```

操作方式：

1. 在左侧相机图像单击一个地面点。
2. 在右侧地图单击对应位置；工具把地图像素转换为左下角原点世界坐标并完成配对。
3. 鼠标滚轮缩放当前侧视图；按住右键拖动平移；`Z` 撤销上一点；`R` 清空全部点。
4. 按 `S` 结束并保存（界面提示 `S/Q: save and quit`）。
5. 至少需要 4 组对应点才会写入文件，否则返回 `1` 且不覆盖现有标定。
6. 选点达到 4 组后，界面会显示当前 H 拟合预览和内点平均误差，供现场核对；预览不会替代后续的独立验证点报告。

点位布局建议：

- 拟合点建议 8–12 组，覆盖场地四角、边缘和中部，避免所有点共线或集中在狭小区域。
- 另外准备至少 4–6 个**独立验证点**；验证点不能参与拟合，且应实际测量世界坐标。
- 地图侧点击位置要尽量对准，必要时放大后再点。

工具输出说明：

- `config/homography.yaml` 中保存 `image_size`、`map_size`、`correspondences`、`geometry_id` 等，初始 `valid: false`、`H: null`，表示只完成了选点，尚未拟合验证。
- `--geometry-id` 留空会写入 `null`，容易遗漏几何绑定检查；建议始终显式传入内参 `geometry_id`。

### 6.3 雷达控制台四点外参标定

`./radar_ui.sh` 的左下控制台提供“四点外参标定”入口，适合现场快速完成图像到 8×8 m 地图的外参映射：

1. 先点击“开始运行”，等待真实相机首帧、有效内参和匹配的画面分辨率就绪；“四点外参标定”按钮会自动启用。
2. 点击“四点外参标定”，控制台冻结当前去畸变后的相机画面，并同时显示相机画面和 `assets/maps/field.png` 场地地图。
3. 在左侧相机画面点击一个清晰的地面参照点，再在右侧地图点击它的对应位置，完成第 1 组配对；重复 4 次。支持滚轮缩放、右键拖动平移、撤销上一点和清空全部点。
4. 第 4 组完成后会立即校验四点是否重复/共线或越界，并显示拟合残差；点击“保存并启用”后，会备份原文件并将结果原子写入 `config/homography.yaml`，同时热加载到当前运行引擎。

输出文件会显式记录 `calibration_method: field_four_point`、`valid: true`、`validation_confirmed: false`、4 组 `correspondences`、`geometry_id`、`image_size`、`map_size`、`H` 和四点拟合残差。该模式不包含独立验证点，因此控制台显示的残差只能说明数值拟合成功，不能当作实地定位精度；需要严格验收时，应继续用未参与拟合的地面点运行 `homography_test` 复核。

## 7. 单应性拟合与独立验证

### 7.1 推荐命令

将独立验证点通过重复的 `--point U V X Y` 传入（`U V` 为图像像素，`X Y` 为实测世界米）：

```bash
./tool/homography_test.sh \
  --config config/homography.yaml \
  --intrinsics config/camera_intrinsics.yaml \
  --point 180 610 0.5 0.5 \
  --point 1080 640 7.5 0.5 \
  --point 960 210 6.5 7.5 \
  --point 260 190 1.0 7.5 \
  --ransac-threshold-m 0.05 \
  --max-error-m 0.08 \
  --confirm \
  --report data/results/homography-validation.json \
  --output config/homography.yaml
```

上述验证点仅为命令格式示例，必须替换为实际像素与实测米制坐标。

### 7.2 工具行为

1. 读取对应点；只有 4 点时直接求解，多于 4 点时使用 RANSAC，阈值为 `--ransac-threshold-m`（单位米，默认 `0.05`）。
2. 检查 `H` 为有限 3×3 矩阵、满秩且至少保留 4 个内点；退化点集报错退出（返回 `2`）。
3. 若提供 `--intrinsics`，要求内参文件有效；若单应性文件已带 `geometry_id` 且与内参不一致则拒绝；若未填写则补为内参 ID。
4. 使用独立验证点计算投影误差，输出 `error_m`、`inside_map`、`validation_mean_error_m`、`validation_max_error_m` 到 YAML 和 JSON 报告。
5. 仅当存在验证点、指定 `--confirm`，且未超过 `--max-error-m`（若指定）时，才写入 `valid: true` 和 `validation_confirmed: true`。
6. 没有独立验证点时即使指定 `--confirm` 也保持 `valid: false`。
7. 可选 `--image <图片>` 打开交互窗口，左键点击地面显示投影世界坐标，`Q`/`Esc` 退出。
8. 写回的验证结果使用 `reference_xy_m` 字段；再次以该文件作为 `--config` 运行时，工具会正确读取已有验证结果，不会把它误当原始 `world_xy_m` 输入。

### 7.3 结果审阅

验收时必须检查：

- `validation_mean_error_m` 与 `validation_max_error_m` 是否满足项目验收要求；不要把仅参与拟合的 RANSAC 内点误差当作独立定位精度。
- 验证点的 `inside_map` 是否全部为 `true`，投影点是否有明显越界或翻转。
- 相机移动、镜头/对焦调整或视场变化后，旧 `H` 立即失效并重新标定。
- 将实际误差、日期、相机/镜头配置和场地图版本记录到实测报告中；未实测前不宣称精度指标。

## 8. 重新标定触发条件

| 变更 | 需要重新内参 | 需要重新单应性 |
|---|---|---|
| 移动或旋转相机支架 | 视情况验证，建议重做 | 必须 |
| 更换镜头、调整焦距或对焦环 | 必须 | 必须 |
| 修改分辨率、裁剪 ROI、开/关软件缩放 | 必须 | 必须 |
| 仅调整曝光/增益且几何不变 | 通常不需要 | 通常不需要 |
| 修改地图尺寸/比例尺 | 不需要 | 必须 |

## 9. 当前实现边界与注意事项

- 相机内参采集、解算、去畸变对照、地图生成、地图选点、单应性拟合与验证，以及 `localization/` 主体模块均已实现；主程序会自动加载配置，并在内参/单应性无效、尺寸不一致或 `geometry_id` 不匹配时拒绝定位。
- `map_point_selector` 只保存对应点，固定写 `valid: false`，不会自动生成 `H`；必须再运行 `homography_test`。
- 雷达控制台“四点外参标定”会直接用 4 组点拟合、保存并热加载 `H`；配置显式标记 `calibration_method: field_four_point` 和 `validation_confirmed: false`，加载器仅在存在该显式模式时放行，其他缺少独立验证的 `valid: true` 配置仍会被拒绝。
- `homography_test` 会把带误差的验证结果写回 `validation_points` 并支持再次读取；为便于审计和复现，仍建议把拟合点与独立验证点分别归档，不只保留被写回后的结果文件。
- 仓库里的 `config/camera_intrinsics.yaml`、`config/homography.yaml` 仍是未标定模板。真实内参、实地对应点、独立验证误差和实际精度必须由使用者现场采集；本仓库不提供也不虚构这些实测值。
- 工具会在写入配置前保留 `.bak` 备份，但不会自动恢复备份；标定数据应纳入版本记录或单独归档。

## 10. 常见问题

- **内参工具提示图片不足**：检查棋盘格内角点数量是否填反、图片是否模糊或分辨率不一致；至少保留 3 张，建议 20 张以上。
- **RMS 超限**：优先重采覆盖边缘、更多姿态的图像，排查反光、运动模糊或标定板不平；不要仅靠放宽阈值掩盖问题。
- **去畸变工具拒绝内参**：确认 `valid: true`、`K`/`K_new` 为 3×3、`D` 为 5 个有限数、`image_size` 为 `[宽, 高]`。
- **单应性矩阵无法求出**：对应点数量不足、近似共线或地图点击严重偏差；增加分散点位并放大图像重新选点。
- **验证通过但定位偏差大**：检查落地点选取、车辆框底边是否对准实际接地点、地图比例尺、拟合/验证点是否独立，以及运行分辨率是否与标定一致。
