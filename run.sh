#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -r "$ROOT_DIR/tool/common/mindvision_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT_DIR/tool/common/mindvision_env.sh"
fi
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

if [[ -n "${PYTHON:-}" ]]; then
    interpreter="$PYTHON"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    interpreter="$ROOT_DIR/.venv/bin/python"
else
    interpreter="python3"
fi

exec "$interpreter" "$ROOT_DIR/main.py" "$@"
