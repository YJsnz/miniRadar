#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    cat >&2 <<'EOF'
未检测到 nvidia-smi，当前不能启用 GPU。
请先在宿主机安装 NVIDIA 官方驱动并重启：
  sudo ubuntu-drivers install
  sudo reboot
重启后运行：
  nvidia-smi
  ./install_gpu_env.sh
EOF
    exit 2
fi

nvidia-smi

if [[ ! -x "$ROOT_DIR/.venv/bin/python" ]]; then
    python3 -m venv "$ROOT_DIR/.venv"
fi

"$ROOT_DIR/.venv/bin/python" -m pip install --upgrade pip
"$ROOT_DIR/.venv/bin/python" -m pip install -r requirements-gpu.txt

"$ROOT_DIR/.venv/bin/python" - <<'PY'
import torch
import torchvision

print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA 仍不可用，请检查驱动和 nvidia-smi")
print("GPU:", torch.cuda.get_device_name(0))
x = torch.randn((1024, 1024), device="cuda")
print("GPU matmul:", float((x @ x).mean().cpu()))
PY
