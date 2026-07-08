#!/usr/bin/env python3
"""
Orbbec Astra Pro 相机帧上传 ROS 2 节点。

从相机采集 RGB 帧 → JPEG 编码 → HTTPS POST 上传到公网服务器。
默认 1 FPS，所有参数可通过 ROS 2 参数或启动文件配置。

用法:
  ros2 run astra_upload upload_node
  ros2 launch astra_upload upload.launch.py
"""

import rclpy
from rclpy.node import Node
import cv2
import requests
import urllib3


class AstraUploadNode(Node):
    """采集相机 RGB 帧并上传到服务器的 ROS 2 节点。"""

    def __init__(self):
        super().__init__('astra_upload_node')

        # ── 声明参数（可在启动文件 / CLI 中覆盖） ──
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
        self._server_url = server_url
        self._verify_ssl = verify_ssl

        if not verify_ssl:
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

        # ── 打开摄像头 ──
        self._cap = cv2.VideoCapture(camera_idx)
        if not self._cap.isOpened():
            self.get_logger().fatal(f'❌ 无法打开摄像头 /dev/video{camera_idx}')
            raise RuntimeError(f'Camera {camera_idx} open failed')

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        ret, frame = self._cap.read()
        if not ret:
            self.get_logger().fatal('❌ 无法读取视频帧')
            raise RuntimeError('Frame read failed')
        h, w = frame.shape[:2]
        self.get_logger().info(f'✅ 相机已连接 — 分辨率 {w}×{h}')

        # ── 定时器 ──
        period = 1.0 / fps
        self._timer = self.create_timer(period, self.on_timer)
        self._frame_count = 0
        self._fail_count = 0
        self._last_log = self.get_clock().now()

        self.get_logger().info(f'📤 目标服务器: {server_url}')
        self.get_logger().info(f'📤 上传帧率: {fps} FPS | JPEG质量: {jpeg_q}')

    def on_timer(self):
        """定时采集 → 编码 → 上传"""
        ret, frame = self._cap.read()
        if not ret:
            self.get_logger().warning('⚠ 读帧失败')
            return

        ret, jpeg_buf = cv2.imencode(
            '.jpg', frame,
            [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
        )
        if not ret:
            self.get_logger().warning('⚠ JPEG 编码失败')
            return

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
                self.get_logger().warning(f'⚠ 服务器返回 {resp.status_code}')
            elif self._frame_count == 1:
                self.get_logger().info('✅ 首次上传成功！')

        except requests.exceptions.ConnectionError:
            self._fail_count += 1
            self.get_logger().error(
                f'❌ 连接服务器失败 ({self._fail_count})', throttle_duration_sec=10)
        except requests.exceptions.Timeout:
            self._fail_count += 1
            self.get_logger().error(
                f'❌ 上传超时 ({self._fail_count})', throttle_duration_sec=10)
        except requests.exceptions.RequestException as e:
            self._fail_count += 1
            self.get_logger().error(
                f'❌ 上传异常: {e}', throttle_duration_sec=10)

        # 每 2 分钟统计
        now = self.get_clock().now()
        if (now - self._last_log).nanoseconds >= 120_000_000_000:
            self.get_logger().info(
                f'📊 已上传 {self._frame_count} 帧 | 失败 {self._fail_count} 次')
            self._last_log = now

    def __del__(self):
        if hasattr(self, '_cap') and self._cap:
            self._cap.release()


def main(args=None):
    rclpy.init(args=args)
    node = AstraUploadNode()
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().info('🛑 用户中断')
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
