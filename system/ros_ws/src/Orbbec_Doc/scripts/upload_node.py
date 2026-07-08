#!/usr/bin/env python3
"""
Orbbec Astra Pro 相机帧上传 — ROS 2 节点版
==============================================
可作为 ROS 2 节点运行，与现有启动系统集成。

用法:
  ros2 run astra_upload upload_node
  ros2 launch astra_upload upload.launch.py

或直接运行（不依赖 ROS 2）:
  python3 camera_upload.py
"""

import rclpy
from rclpy.node import Node
import cv2
import requests
import urllib3


class AstraUploadNode(Node):
    """订阅相机 RGB 话题并上传到服务器的 ROS 2 节点。"""

    def __init__(self):
        super().__init__('astra_upload_node')

        # ── 参数 ──
        self.declare_parameter('server_url', 'https://39.96.8.220:13326/upload')
        self.declare_parameter('camera_index', 0)
        self.declare_parameter('fps', 1.0)
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('jpeg_quality', 80)
        self.declare_parameter('verify_ssl', False)

        server_url = self.get_parameter('server_url').value
        camera_idx = self.get_parameter('camera_index').value
        fps = self.get_parameter('fps').value
        width = self.get_parameter('width').value
        height = self.get_parameter('height').value
        jpeg_q = self.get_parameter('jpeg_quality').value
        verify_ssl = self.get_parameter('verify_ssl').value

        self._jpeg_quality = jpeg_q
        self._verify_ssl = verify_ssl
        self._server_url = server_url
        self._device_idx = camera_idx

        if not verify_ssl:
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

        # ── 打开摄像头 ──
        self._cap = cv2.VideoCapture(camera_idx)
        if not self._cap.isOpened():
            self.get_logger().fatal(f'无法打开摄像头 /dev/video{camera_idx}')
            raise RuntimeError(f'Camera {camera_idx} open failed')

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        # 确认分辨率
        ret, frame = self._cap.read()
        if not ret:
            self.get_logger().fatal('无法读取视频帧')
            raise RuntimeError('Frame read failed')
        h, w = frame.shape[:2]
        self.get_logger().info(f'✅ 相机已连接: {w}x{h}')

        # ── 定时器 ──
        period = 1.0 / fps
        self._timer = self.create_timer(period, self.on_timer)
        self._frame_count = 0
        self._fail_count = 0
        self._last_log = self.get_clock().now()

        self.get_logger().info(f'📤 上传到 {server_url} | FPS: {fps} | JPEG质量: {jpeg_q}')

    def on_timer(self):
        """定时回调：采集 + 编码 + 上传"""
        ret, frame = self._cap.read()
        if not ret:
            self.get_logger().warning('读帧失败')
            return

        # JPEG 编码
        ret, jpeg_buf = cv2.imencode(
            '.jpg', frame,
            [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
        )
        if not ret:
            self.get_logger().warning('JPEG 编码失败')
            return

        # 上传
        try:
            resp = requests.post(
                self._server_url,
                data=jpeg_buf.tobytes(),
                headers={'Content-Type': 'image/jpeg'},
                timeout=15,
                verify=self._verify_ssl,
            )
            self._frame_count += 1
            if resp.status_code != 200:
                self.get_logger().warning(f'服务器返回 {resp.status_code}')

        except requests.exceptions.RequestException as e:
            self._fail_count += 1
            self.get_logger().error(f'上传失败: {e}', throttle_duration_sec=10)

        # 每分钟打印一次统计
        now = self.get_clock().now()
        if (now - self._last_log).nanoseconds >= 60_000_000_000:
            self.get_logger().info(
                f'📊 已上传 {self._frame_count} 帧 | 失败 {self._fail_count} 次')
            self._last_log = now

    def destroy_node(self):
        self._cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = AstraUploadNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
