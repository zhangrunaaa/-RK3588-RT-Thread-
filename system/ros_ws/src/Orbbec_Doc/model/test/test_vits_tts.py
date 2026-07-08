#!/usr/bin/env python3
"""
独立 VITS TTS 测试脚本
=====================
测试 vits-zh-hf-fanchen-C 模型的语音合成 + ALSA 直通播放。

用法:
    python3 test/test_vits_tts.py
    python3 test/test_vits_tts.py "自定义测试文本"
"""

import sys
import os

# ── 将 model 目录加入 Python 路径 ─────────────────────────────────
_MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_MODEL_DIR, "vits-zh-hf-fanchen-C"))

import vits_tts


def main():
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        text = "你好，欢迎使用智能语音导航助手。正在为您规划去食堂的路线。"

    print("=" * 50)
    print("  VITS TTS 离线语音合成测试")
    print("=" * 50)
    print(f"  播报文本: {text}")
    print()

    vits_tts.tts_speak(text, sid=0, speed=1.0)

    print()
    print("=" * 50)
    print("  测试完成")
    print("=" * 50)


if __name__ == "__main__":
    main()
