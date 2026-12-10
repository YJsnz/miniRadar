#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
用法：
  ./tool/launch.sh                 打开工具菜单
  ./tool/launch.sh <1-12> [参数…]  直接运行工具并转发参数
  ./tool/launch.sh --help          显示此帮助

工具编号见交互菜单。每个工具也支持 --help。
EOF
}

tool_script() {
    case "$1" in
        1) echo "$ROOT_DIR/tool/camera_test.sh" ;;
        2) echo "$ROOT_DIR/tool/camera_intrinsics.sh" ;;
        3) echo "$ROOT_DIR/tool/camera_undistort.sh" ;;
        4) echo "$ROOT_DIR/tool/map_generator.sh" ;;
        5) echo "$ROOT_DIR/tool/map_point_selector.sh" ;;
        6) echo "$ROOT_DIR/tool/homography_test.sh" ;;
        7) echo "$ROOT_DIR/tool/detector_test.sh" ;;
        8) echo "$ROOT_DIR/tool/tracker_test.sh" ;;
        9) echo "$ROOT_DIR/tool/kalman_debug.sh" ;;
        10) echo "$ROOT_DIR/tool/video_recorder.sh" ;;
        11) echo "$ROOT_DIR/tool/trajectory_replay.sh" ;;
        12) echo "$ROOT_DIR/tool/benchmark.sh" ;;
        *) return 1 ;;
    esac
}

show_menu() {
    cat <<'EOF'
MiniRadar 工具菜单
  1. 相机取流测试
  2. 相机内参标定
  3. 相机去畸变检查
  4. 场地图生成
  5. 地图对应点选择
  6. 单应性验证
  7. 检测器测试
  8. 跟踪器测试
  9. 卡尔曼调试
 10. 视频录制
 11. 轨迹回放
 12. 性能基准测试
  0. 退出
EOF
}

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
    [1-9]|1[0-2])
        number="$1"
        shift
        exec "$(tool_script "$number")" "$@"
        ;;
    "")
        last_status=0
        while true; do
            show_menu
            if ! IFS= read -r -p "请选择工具编号：" choice; then
                exit "$last_status"
            fi
            case "$choice" in
                0) exit "$last_status" ;;
                [1-9]|1[0-2])
                    if "$(tool_script "$choice")"; then
                        last_status=0
                    else
                        last_status=$?
                    fi
                    ;;
                *)
                    echo "无效编号：$choice" >&2
                    last_status=2
                    ;;
            esac
        done
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
