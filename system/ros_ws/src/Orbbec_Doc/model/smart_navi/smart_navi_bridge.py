#!/usr/bin/env python3
"""
智能导航 ROS 2 桥接节点 — Smart Navi Bridge for ROS 2 Foxy

将 ASR 语音识别、智能导航聊天助手和 GPS 位置信息集成到 ROS 2 话题体系。

节点工作流程:
  /asr/utterance (语音识别结果)
      ↓
  smart_navigate() (Coze 意图识别 + 高德路径规划)
      ↓
  /smart_navi/chat_reply      — 日常聊天回复
  /smart_navi/navi_destination — 导航目的地 (JSON)
  /smart_navi/speech           — 语音播报文本
  /smart_navi/status           — 状态信息

Parameters:
    mode            (str)  — 出行方式: walking/driving/biking/transit (默认 walking)
    enable_tts      (bool) — 是否启用 TTS 语音合成保存文件 (默认 false)
    speak_chat      (bool) — 聊天回复是否也 TTS (默认 false)
    default_lng     (float)— 默认经度 (GPS 不可用时使用)
    default_lat     (float)— 默认纬度

订阅 GPS 位置: /gps/upload_node/fix (sensor_msgs/NavSatFix) — 实时起点坐标

TODO:
  - 发布导航目的地到 /plan_goal 等规划话题

用法:
    source /opt/ros/foxy/setup.bash
    python3 smart_navi_bridge.py

    # 指定出行方式
    python3 smart_navi_bridge.py --ros-args -p mode:=driving
"""

import sys
import os
import json
import queue
import threading
import time

# ── Auto-load dependencies from model/.venv ─────────────────────────
_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
_VENV_SITE = os.path.join(
    _MODEL_DIR, ".venv", "lib",
    f"python{sys.version_info.major}.{sys.version_info.minor}",
    "site-packages",
)
if os.path.isdir(_VENV_SITE) and _VENV_SITE not in sys.path:
    sys.path.insert(0, _VENV_SITE)

# 抑制 RKNN 的 GLOG 警告 (可能会被传入)
os.environ.setdefault("GLOG_minloglevel", "2")

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from sensor_msgs.msg import NavSatFix

# ── 导入智能导航模块 ────────────────────────────────────────────────
sys.path.insert(0, _MODEL_DIR)
from smart_navi import (
    smart_navigate,
    set_navi_destination_callback,
    set_chat_reply_callback,
    DEFAULT_LOCATION,
    MODE_LABELS,
)


class SmartNaviBridge(Node):
    """智能导航 ROS 2 桥接节点

    订阅 ASR 语音识别结果，调用智能导航处理，将结果发布到 ROS 2 话题。
    """

    def __init__(self):
        super().__init__("smart_navi_bridge")

        # ── 声明参数 ──────────────────────────────────────────────
        self.declare_parameter("mode", "walking")
        self.declare_parameter("enable_tts", True)
        self.declare_parameter("speak_chat", True)
        self.declare_parameter("default_lng", DEFAULT_LOCATION["lng"])
        self.declare_parameter("default_lat", DEFAULT_LOCATION["lat"])

        self._mode = self.get_parameter("mode").value
        self._enable_tts = self.get_parameter("enable_tts").value
        self._speak_chat = self.get_parameter("speak_chat").value
        self._default_lng = self.get_parameter("default_lng").value
        self._default_lat = self.get_parameter("default_lat").value

        # 验证出行方式
        if self._mode not in MODE_LABELS:
            self.get_logger().warn(
                f"不支持的出行方式: {self._mode}，使用 walking"
            )
            self._mode = "walking"

        # ── GPS (实时位置, 订阅 /gps/upload_node/fix) ──────────────
        self._current_lng = None
        self._current_lat = None
        self._gps_sub = self.create_subscription(
            NavSatFix, "/gps/upload_node/fix",
            self._on_gps_fix, qos_profile_sensor_data
        )

        # ── 话题发布器 ────────────────────────────────────────────
        self._pub_chat_reply = self.create_publisher(
            String, "/smart_navi/chat_reply", 10
        )
        self._pub_navi_dest = self.create_publisher(
            String, "/smart_navi/navi_destination", 10
        )
        self._pub_speech = self.create_publisher(
            String, "/smart_navi/speech", 10
        )
        self._pub_status = self.create_publisher(
            String, "/smart_navi/status", 10
        )

        # ── 订阅 ASR 语音识别结果 ─────────────────────────────────
        self._asr_queue = queue.Queue()
        self.create_subscription(
            String, "/asr/utterance", self._on_asr_utterance, 10
        )

        # ── 注册 smart_navi 回调 ──────────────────────────────────
        set_navi_destination_callback(self._on_navi_destination)
        set_chat_reply_callback(self._on_chat_reply)

        # ── 后台处理线程 ──────────────────────────────────────────
        self._processing = False
        self._thread = threading.Thread(target=self._process_loop, daemon=True)
        self._thread.start()

        self.get_logger().info(
            f"✅ SmartNaviBridge 已启动 | mode={self._mode} "
            f"等待 GPS 定位中 (fallback: {self._default_lat}, {self._default_lng})"
        )
        self._publish_status("桥接节点已启动，等待 GPS 定位")

    # ───────────────────────── 回调 ─────────────────────────────────

    def _on_asr_utterance(self, msg):
        """收到 ASR 语音识别结果，入队等待处理"""
        text = msg.data.strip()
        if text:
            self.get_logger().info(f"🗣 收到语音: {text}")
            self._asr_queue.put(text)
            self._publish_status(f"收到语音: {text[:30]}...")

    def _on_gps_fix(self, msg):
        """收到 GPS 位置更新 (sensor_msgs/NavSatFix)"""
        # 检查定位质量 (status.status: -1=无定位, 0=GPS, >=1=增强)
        if msg.status.status < 0:
            return
        old_lng, old_lat = self._current_lng, self._current_lat
        self._current_lng = msg.longitude
        self._current_lat = msg.latitude
        if old_lng is None:
            self.get_logger().info(
                f"📍 已获取 GPS 定位: ({self._current_lat:.6f}, {self._current_lng:.6f})"
            )
            self._publish_status("GPS 定位已获取")

    def _on_navi_destination(self, dest_name: str, lat: float, lon: float):
        """smart_navi 检测到导航意图时调用"""
        self.get_logger().info(f"🧭 导航目的地: {dest_name} ({lat}, {lon})")
        msg = String()
        msg.data = json.dumps({
            "destination": dest_name,
            "latitude": lat,
            "longitude": lon,
            "mode": self._mode,
            "timestamp": time.time(),
        }, ensure_ascii=False)
        self._pub_navi_dest.publish(msg)
        self._publish_status(f"导航目的地: {dest_name}")

    def _on_chat_reply(self, reply_text: str):
        """smart_navi 检测到聊天意图时调用"""
        msg = String()
        msg.data = reply_text
        self._pub_chat_reply.publish(msg)
        self._publish_status("已收到聊天回复")

    # ───────────────────────── 发布辅助 ─────────────────────────────

    def _publish_status(self, text: str):
        msg = String()
        msg.data = f"[{time.strftime('%H:%M:%S')}] {text}"
        self._pub_status.publish(msg)

    # ───────────────────────── 后台处理 ─────────────────────────────

    def _process_loop(self):
        """后台线程：逐个处理 ASR 识别结果"""
        while rclpy.ok():
            try:
                text = self._asr_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if self._processing:
                self.get_logger().warn("正在处理上一条，请稍候...")
                continue

            # 检查 GPS 是否就绪 (尚未收到有效定位时使用默认坐标 fallback)
            lng = self._current_lng if self._current_lng is not None else self._default_lng
            lat = self._current_lat if self._current_lat is not None else self._default_lat
            if self._current_lng is None:
                self.get_logger().warn(
                    f"⚠️ GPS 尚未定位，使用默认坐标 ({lat}, {lng}) 作为起点"
                )
                self._publish_status("GPS 未定位，使用默认坐标")

            self._processing = True
            try:
                speech = smart_navigate(
                    user_input=text,
                    current_lng=lng,
                    current_lat=lat,
                    mode=self._mode,
                    enable_tts=self._enable_tts,
                    speak_chat=self._speak_chat,
                )

                # 发布语音播报文本
                if speech:
                    msg = String()
                    msg.data = speech
                    self._pub_speech.publish(msg)

                self._publish_status("处理完成")

            except Exception as e:
                self.get_logger().error(f"处理异常: {e}")
                self._publish_status(f"处理异常: {e}")
            finally:
                self._processing = False

    # ───────────────────────── 生命周期 ─────────────────────────────

    def stop(self):
        self._publish_status("桥接节点已停止")


def main(args=None):
    rclpy.init(args=args)
    node = SmartNaviBridge()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("用户中断")

    node.stop()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
