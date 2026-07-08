#!/bin/bash
# run_rknn_helmet_detect.sh — 一键启动安全帽实时检测
# Usage:
#   ./run_rknn_helmet_detect.sh                         # camera 0
#   ./run_rknn_helmet_detect.sh 2                        # camera 2
#   ./run_rknn_helmet_detect.sh 0 --save                 # 保存检测帧

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DEVICE="${1:-0}"
shift 2>/dev/null || true

python3 rknn_helmet_detect.py --device "$DEVICE" "$@"
