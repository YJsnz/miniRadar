#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$ROOT_DIR"
if [[ -r "$SCRIPT_DIR/common/mindvision_env.sh" ]]; then
    source "$SCRIPT_DIR/common/mindvision_env.sh"
fi
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python3}" -m tool.map_point_selector.main "$@"
