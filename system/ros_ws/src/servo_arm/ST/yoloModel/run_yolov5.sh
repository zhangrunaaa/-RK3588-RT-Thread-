#!/usr/bin/env bash
# run_yolov5.sh — Launch YOLOv5 detection on RK3588 NPU

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=========================================="
echo "  YOLOv5 Detection — RK3588 NPU"
echo "  conf = 0.65"
echo "=========================================="
echo ""

exec python3 "$SCRIPT_DIR/yolov5_detect.py" --model "$SCRIPT_DIR/yolov5s.rknn" "$@"
