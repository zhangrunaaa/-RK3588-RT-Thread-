#!/usr/bin/env bash
# run_yolo_detect.sh — Launch real-time YOLO detection on RK3588
#
# Usage:
#   ./run_yolo_detect.sh
#   ./run_yolo_detect.sh --device 2 --conf 0.3
#   ./run_yolo_detect.sh --no-display --save
#
# This script sets up the required library path and launches yolo_detect.py.

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="$SCRIPT_DIR"

# Path to librknnrt.so (from Orbbec_Doc/model/lib or system path)
export LD_LIBRARY_PATH="/usr/local/lib:$LD_LIBRARY_PATH"

# Check model exists
if [ ! -f "$MODEL_DIR/yolo11.rknn" ]; then
    echo "[ERROR] yolo11.rknn not found in $MODEL_DIR"
    echo "  Place the model file in the same directory as this script."
    exit 1
fi

echo "=========================================="
echo "  YOLO Real-time Detection on RK3588 NPU"
echo "=========================================="
echo "Model: $MODEL_DIR/yolo11.rknn"
echo ""

# Passthrough all args to the Python script
exec python3 "$MODEL_DIR/yolo_detect.py" --model "$MODEL_DIR/yolo11.rknn" "$@"
