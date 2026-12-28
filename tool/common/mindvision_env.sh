# Shared MindVision SDK discovery for tool launch scripts; source this file.
MINDVISION_ENV_FILE="${MINDVISION_ENV_FILE:-${XDG_CONFIG_HOME:-${HOME:-}/.config}/shark-radar/mindvision.env}"
if [[ -r "$MINDVISION_ENV_FILE" ]]; then
    set +u
    # shellcheck disable=SC1090
    . "$MINDVISION_ENV_FILE"
    set -u
fi

if [[ -n "${MINDVISION_SDK_ROOT:-}" && -d "$MINDVISION_SDK_ROOT" ]]; then
    mindvision_python_file="$(find "$MINDVISION_SDK_ROOT" -type f -name mvsdk.py -print -quit)"
    case "$(uname -m)" in
        x86_64|amd64) mindvision_arch_dir="x64" ;;
        aarch64|arm64) mindvision_arch_dir="arm64" ;;
        armv6*|armv7*|armv8l) mindvision_arch_dir="arm" ;;
        i386|i486|i586|i686) mindvision_arch_dir="x86" ;;
        *) mindvision_arch_dir="" ;;
    esac
    mindvision_library=""
    if [[ -n "$mindvision_arch_dir" && -d "$MINDVISION_SDK_ROOT/lib/$mindvision_arch_dir" ]]; then
        mindvision_library="$(find "$MINDVISION_SDK_ROOT/lib/$mindvision_arch_dir" -type f \
            \( -iname '*mvsdk*.so*' -o -iname '*mvcam*.so*' \) -print -quit)"
    fi
    if [[ -z "$mindvision_library" ]]; then
        mindvision_library="$(find "$MINDVISION_SDK_ROOT" -type f \
            \( -iname '*mvsdk*.so*' -o -iname '*mvcam*.so*' \) -print -quit)"
    fi
    if [[ -n "$mindvision_python_file" ]]; then
        mindvision_python_dir="$(dirname -- "$mindvision_python_file")"
        export PYTHONPATH="$mindvision_python_dir${PYTHONPATH:+:$PYTHONPATH}"
    fi
    if [[ -n "$mindvision_library" ]]; then
        mindvision_library_dir="$(dirname -- "$mindvision_library")"
        export LD_LIBRARY_PATH="$mindvision_library_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi
