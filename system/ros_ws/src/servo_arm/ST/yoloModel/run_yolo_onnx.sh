#!/usr/bin/env bash
# run_yolo_onnx.sh — Launch real-time YOLO detection using ONNX Runtime (CPU)

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=========================================="
echo "  YOLO Detection — ONNX Runtime (CPU)"
echo "=========================================="
echo "Model: $SCRIPT_DIR/best_model.onnx"
echo ""

exec python3 "$SCRIPT_DIR/yolo_onnx_detect.py" --model "$SCRIPT_DIR/best_model.onnx" "$@"
