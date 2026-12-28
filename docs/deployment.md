# MiniRadar 部署与运行

## 1. 环境

- 推荐 Ubuntu Linux、Python 3.10+。
- 仓库当前虚拟环境：`.venv`。
- CPU 可运行；GPU 可使用兼容 CUDA 的 PyTorch。
- MindVision 工业相机需要厂商 SDK 与 `libMVSDK.so`。

依赖分组见 `pyproject.toml`：

```text
dependencies : 基础计算/视觉/YAML
inference    : PyTorch、TorchVision、YOLOv5 推理辅助
gui          : PySide6、pyqtgraph、matplotlib
dev          : pytest
```

安装：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` 固定当前 CPU 开发环境版本；CUDA 环境应按实际驱动安装对应
PyTorch/TorchVision 轮子。

## 2. MindVision SDK

环境变量：

```bash
export MINDVISION_SDK_ROOT=/path/to/linuxSDK_V2.1.0.36
```

也可写入：

```text
~/.config/shark-radar/mindvision.env
```

工具脚本和根目录 `run.sh` 会调用 `tool/common/mindvision_env.sh`：

- 查找 `mvsdk.py` 并加入 `PYTHONPATH`。
- 按主机架构选择 `lib/x64`、`lib/arm64` 等目录。
- 将 `libMVSDK.so` 目录加入 `LD_LIBRARY_PATH`。

检查设备：

```bash
PYTHON=.venv/bin/python ./tool/camera_test.sh --list
```

SDK 缺失、无设备或多台相机未指定序列号时明确失败，不会静默切换模拟源。

## 3. 启动方式

### 3.1 完整 synthetic GUI

```bash
./run.sh --source synthetic --frames 300
```

- 使用 `SyntheticCamera → SyntheticDetector → MultiObjectTracker → H →
  WorldEstimator`。
- 左侧相机，右侧地图，底部状态面板。
- Q/ESC 退出。
- 默认写 `data/results/trace_synthetic.jsonl`。

### 3.2 完整 synthetic 无窗口

```bash
./run.sh --source synthetic --headless --full-pipeline --frames 90 \
  --record-output data/results/trace_synthetic.jsonl --json
```

JSON 摘要包含行数、帧数、真值来源、RMSE/MAE/P95、速度误差、ID 切换和耗时。

### 3.3 阶段 A 确定性基础链路

```bash
./run.sh --source synthetic --headless --frames 300
```

用于验证帧封包、几何 ID、时间戳和逐帧哈希，不执行检测/定位，保留该模式是为了
回归测试兼容。

### 3.4 MindVision 工业相机 GUI

```bash
./run.sh --source industrial
```

- `--frames` 省略时为持续取流，Q/ESC 退出。
- 真实内参/单应性有效时运行完整检测、跟踪、定位和世界估计。
- 只保存了原始相机 H、尚无有效内参时，可运行 raw homography 模式：相机画面
  显示真实检测/跟踪，车框底边中心经 H 转换后显示在地图上，状态明确标记
  `raw_homography_verified/unconfirmed`。
- 完全未保存 H 时显示 `uncalibrated`，相机画面仍显示检测/跟踪，地图无伪造目标。
- 真实模型权重路径来自 `config/detector.yaml`。

也可直接运行集成选点窗口；它会在同一窗口同时进行实时车辆检测/跟踪和相机-
地图选点，并在 H 可用后立即显示车辆世界位置，无需退出后再启动另一程序：

```bash
PYTHON=.venv/bin/python ./tool/map_point_selector.sh \
  --camera --serial 048170110020 --exposure-us 30000 \
  --map assets/maps/field.png --output config/homography.yaml
```

### 3.5 MindVision headless 基础采集

```bash
./run.sh --source industrial --headless --frames 30 --no-record --json
```

## 4. 队列与性能

在线链路有两条容量为 `system.yaml:queue_size` 的 `BoundedLatestQueue`：

1. 相机采集 → 推理。
2. 推理快照 → GUI。

策略：

- 生产者永不等待慢消费者。
- 满时淘汰最旧项。
- 消费者直接获取最新项。
- 丢弃数量累计到状态栏 `dropped`。

这保证 GUI 卡顿不会反压检测/跟踪，但也意味着过时显示帧会丢失；离线评估必须
使用记录文件或关闭 GUI，不能把 GUI 显示帧数当作全部处理帧数。

## 5. 记录、回放和评估

记录为 JSONL，每行包含：

- schema/frame_id/timestamp/track_id/robot_id/bbox。
- raw_x/y、estimated_x/y、velocity、covariance。
- is_predicted、measurement_accepted、prediction_timed_out、lifecycle。
- 各阶段耗时字段、config_version。
- truth_x/y、truth_vx/vy、truth_id、truth_source、truth_occluded。

回放：

```bash
PYTHON=.venv/bin/python ./tool/trajectory_replay.sh \
  data/results/trace_synthetic.jsonl \
  --report data/results/evaluation.json \
  --plot data/results/trajectory.png
```

加 `--play` 打开地图回放窗口。回放复用 `evaluation` 坐标读取和
`visualization.MapView/TrajectoryBuffer`。

评估：

```bash
PYTHON=.venv/bin/python ./tool/benchmark.sh \
  --records data/results/trace_synthetic.jsonl \
  --output data/results/evaluation.json
```

无真值规则：

- `truth_source` 必须明确且非 `none/unknown/unavailable`。
- 无真值时 `absolute_position_metrics_available=false`。
- RMSE/MAE/P95 输出 `null`，CLI 明确打印“未输出 RMSE”。

## 6. 工具启动

工具菜单：

```bash
./tool/launch.sh
./tool/launch.sh 7 --help
```

直接使用脚本时若不激活 `.venv`，可设置：

```bash
PYTHON=.venv/bin/python ./tool/detector_test.sh ...
```

## 7. 资源与日志

- 相机：`open/read/close` 在上下文/`finally` 中执行。
- 记录器：临时文件 + `fsync` + `os.replace` 原子提交。
- GUI：Q/ESC 设置停止事件，关闭队列并等待线程 join。
- 日志目录：`logs/`。
- 运行生成物：`data/results/`、`data/videos/`、`data/trajectories/`，由
  `.gitignore` 排除。

## 8. 当前实机状态

已验证：

- MindVision MV-SUA133GC，序列号 `048170110020`，USB3。
- 1280×1024 BGR8 实帧。
- 5–30 ms 正常曝光响应，SDK 丢帧 0；当前室内 30 ms 约 33 FPS。
- 32.4 ms 曝光异常变暗，报告已标记。
- 两份 YOLOv5 权重真实 CPU 推理。
- 实机画面进入 GUI 渲染数据路径。

未验证：

- 真实棋盘格内参。
- 真实去畸变效果。
- 真实场地单应性。
- 实机定位/速度/ID/遮挡精度。
- 真实标定与权重在目标场景下的精度阈值。

详细数据见 `docs/calibration.md` 和
`data/results/hardware-acceptance.json`。

## 9. 常见问题

### 找不到 mvsdk

确认已设置 `MINDVISION_SDK_ROOT`，使用工具脚本或 `run.sh` 启动；直接运行 Python
时需先 `source tool/common/mindvision_env.sh`。

### 无显示环境 GUI 失败

使用 `--headless`，或 `--headless --full-pipeline` 运行完整 synthetic 链路。

### 标定配置被拒绝

检查 `valid`、K/D/K_new 维度、H 秩、`geometry_id`、`image_size` 与 `map_size`。
错误信息会指出具体不一致字段。

### 真实相机不产生世界目标

`camera_intrinsics.yaml` 和 `homography.yaml` 必须同时 `valid: true` 且
`geometry_id` 一致。未完成标定时这是预期保护，不是漏检。

### 无真值但需要评估

仍可查看耗时、FPS、估计平滑性、丢失/预测比例；不会给出绝对定位 RMSE。

## 10. GPU 推理

推理设备由 `detector.yaml:device` 或工具 `--device` 控制：

- `auto`：存在可用 CUDA 时选择 `cuda:0`，否则回退 CPU。
- `cpu`：强制 CPU。
- `cuda:0`：强制 GPU；CUDA 不可用时立即报错，不静默回退。

本机 2026-12-28 检查结果：

- PCI 检测到 NVIDIA 独立显卡 `10de:2d59`（Blackwell / RTX 50 系列）。
- 系统只加载了 `nouveau`，内核日志报 `unknown chipset`。
- 没有 `nvidia-smi`、`/dev/nvidia*` 或 NVIDIA 内核模块。
- 当前 `.venv` 是 `torch 2.5.1+cpu`，`torch.cuda.is_available() == False`。

因此当前无法实际执行 GPU 推理。需要先在宿主机终端安装驱动并重启：

```bash
sudo ubuntu-drivers install
sudo reboot
```

重启后确认：

```bash
nvidia-smi
```

再安装 CUDA 12.8 GPU 环境：

```bash
cd ~/rm/miniRadar
chmod +x install_gpu_env.sh
./install_gpu_env.sh
```

`requirements-gpu.txt` 固定：

```text
torch==2.7.1+cu128
torchvision==0.22.1+cu128
```

PyTorch 2.7.1 CUDA 12.8 开始支持 RTX 50 / Blackwell；不要安装旧的
`2.5.1+cu121/cu124` 轮子。

安装脚本会验证 `torch.cuda.is_available()` 并执行一次 GPU 矩阵乘法。之后可用：

```bash
./.venv/bin/python -c "import torch; print(torch.cuda.get_device_name(0))"

PYTHON=.venv/bin/python ./tool/detector_test.sh \
  --image path/to/frame.jpg --headless --device cuda:0

PYTHON=.venv/bin/python ./tool/map_point_selector.sh \
  --camera --serial 048170110020 --exposure-us 30000 --gain 160 \
  --device cuda:0 --map assets/maps/field.png \
  --output config/homography.yaml

./run.sh --source industrial --device cuda:0
```

选点窗口和检测工具的日志会显示实际推理设备。GPU 模式不会改变相机采集、
标定、跟踪或坐标算法，只替换 YOLOv5 前向和 NMS 的计算设备。
