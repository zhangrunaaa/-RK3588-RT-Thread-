#!/usr/bin/env bash
# run_taco.sh — 启动 TACO 垃圾分类检测（RK3588 NPU）
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# 自动激活虚拟环境（如果有的话）
if [ -z "$VIRTUAL_ENV" ]; then
    for VENV in ".venv" "../.venv" "../../.venv"; do
        if [ -f "$SCRIPT_DIR/$VENV/bin/activate" ]; then
            echo "[ENV] 激活虚拟环境: $VENV"
            source "$SCRIPT_DIR/$VENV/bin/activate"
            break
        fi
    done
fi

MODEL="${1:-rknn_models/taco_s_640_best_fp16.rknn}"
PYTHON="${PYTHON:-python3}"

if [ ! -f "$MODEL" ]; then
    echo "[ERROR] 模型不存在: $MODEL"
    echo "用法: $0 [模型路径] [-- 额外参数]"
    echo "示例:"
    echo "  $0                                          # 用 best 模型"
    echo "  $0 rknn_models/taco_s_640_last_fp16.rknn    # 用 last 模型"
    echo "  $0 best.rknn -- --device 2 --conf 0.5       # 指定摄像头 + 阈值"
    exit 1
fi

# 分离模型路径和额外参数
EXTRA_ARGS=()
if [ "$#" -gt 1 ] && [ "${2:-}" = "--" ]; then
    shift 2
    EXTRA_ARGS=("$@")
fi

echo "========================================="
echo " TACO 垃圾分类检测"
echo " 模型: $(basename "$MODEL")"
echo "========================================="

exec $PYTHON rknn_models/taco_detect.py --model "$MODEL" "${EXTRA_ARGS[@]}"
