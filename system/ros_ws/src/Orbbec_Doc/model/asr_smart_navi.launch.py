#!/usr/bin/env python3
"""
ASR + SmartNavi 联合启动文件

同时启动:
  - asr_node.py          (语音识别: /asr/utterance)
  - smart_navi_bridge.py (智能导航: Coze + 高德)

用法:
    ros2 launch model/asr_smart_navi.launch.py

    # 带参数覆盖
    ros2 launch model/asr_smart_navi.launch.py \
        silence_timeout:=3.0 mode:=driving
"""

import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, LogInfo, DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    return LaunchDescription([

        # ── 参数声明 ─────────────────────────────────────────────
        DeclareLaunchArgument(
            "silence_timeout",
            default_value="2.0",
            description="ASR 静音超时秒数",
        ),
        DeclareLaunchArgument(
            "mode",
            default_value="walking",
            description="出行方式: walking/driving/biking/transit",
        ),
        DeclareLaunchArgument(
            "enable_tts",
            default_value="true",
            description="是否启用 TTS 语音合成",
        ),

        # ── ASR 语音识别节点 ─────────────────────────────────────
        ExecuteProcess(
            cmd=[
                "python3",
                os.path.join(_MODEL_DIR, "asr_node.py"),
                "--ros-args",
                "-p", ["silence_timeout:=", LaunchConfiguration("silence_timeout")],
            ],
            name="asr_node",
            output="screen",
            respawn=True,
            respawn_delay=3,
        ),

        # ── SmartNavi 桥接节点 ───────────────────────────────────
        ExecuteProcess(
            cmd=[
                "python3",
                os.path.join(_MODEL_DIR, "smart_navi", "smart_navi_bridge.py"),
                "--ros-args",
                "-p", ["mode:=", LaunchConfiguration("mode")],
                "-p", ["enable_tts:=", LaunchConfiguration("enable_tts")],
            ],
            name="smart_navi_bridge",
            output="screen",
            respawn=True,
            respawn_delay=3,
        ),

        LogInfo(msg="🚀 ASR + SmartNavi 已启动"),
    ])
