#!/usr/bin/env python3
"""
SmartNavi + VITS TTS 集成启动脚本
===============================
通过 monkey-patch 将 smart_navi 的讯飞 TTS 替换为 VITS 离线 TTS。
不修改原有文件的任何代码。

用法:
    source /opt/ros/foxy/setup.bash
    source .venv/bin/activate
    python3 test/run_vits_navi.py

前提:
    - 耳机已插入 ROCK 5B 3.5mm 音频孔
    - ASR 节点已运行 (asr_node.py)
"""

import sys
import os

# ── 将 model 目录加入 Python 路径 ─────────────────────────────────
_MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_MODEL_DIR, "vits-zh-hf-fanchen-C"))
sys.path.insert(0, _MODEL_DIR)

import vits_tts


# ── Monkey-patch: 替换 smart_navi.tts_speak 为 VITS 版本 ─────────
# smart_navi 是目录包，tts_speak 定义在 smart_navi/smart_navi.py 中
from smart_navi import smart_navi as _sn
_original_tts_speak = _sn.tts_speak  # 保存原函数引用（备用）


def _patched_tts_speak(text: str, **kwargs):
    """替换后的 TTS 函数：使用 VITS 模型合成并 ALSA 直播放。"""
    vits_tts.tts_speak(text, sid=0, speed=1.0)


_sn.tts_speak = _patched_tts_speak

print(f"[run_vits_navi] ✅ smart_navi.tts_speak 已替换为 VITS 版本")
print(f"[run_vits_navi] 📢 音频输出: 3.5mm 耳机孔 (ALSA hw:2,0)")
print(f"[run_vits_navi] 🚀 正在启动 SmartNaviBridge ...")
print()

# ── 启动 ROS 2 桥接节点 ────────────────────────────────────────────
import smart_navi_bridge
smart_navi_bridge.main()
