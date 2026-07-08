#!/usr/bin/env python3
"""
GPS 上传节点
=============
功能: 将机器人 GPS 位置实时上传到云服务器, 同时发布本地 GPS 话题供其他节点使用

订阅话题:
  /gps/fix (sensor_msgs/NavSatFix)    — 经纬度
  /imu/rpy (geometry_msgs/Vector3Stamped) — 航向角 (yaw, 单位: 度!)
  /gps/vel (geometry_msgs/TwistStamped)   — 速度 (可选)

发布话题:
  /gps/upload_node/fix (sensor_msgs/NavSatFix) — GPS 位置 (独立频率)

HTTP 发布: POST → https://www.xinxun.online/api/gps

参数:
  ~server_url      (str)   服务器地址, 默认: http://localhost:5000
  ~publish_hz      (float) 上传频率, 默认: 1.0
  ~publish_topic_fix (str) 本地 GPS 话题名, 默认: /gps/upload_node/fix
  ~publish_hz_fix  (float) 本地话题发布频率, 默认: 1.0
"""

import math
import requests
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import NavSatFix, Imu
from geometry_msgs.msg import Vector3Stamped, TwistStamped


class GpsUploadNode(Node):
    def __init__(self):
        super().__init__("gps_upload_node")

        # ----- 参数 -----
        self.declare_parameter("server_url", "http://localhost:5000")
        self.declare_parameter("publish_hz", 1.0)
        self.declare_parameter("publish_topic_fix", "/gps/upload_node/fix")
        self.declare_parameter("publish_hz_fix", 1.0)
        self._server_url = self.get_parameter("server_url").value
        publish_hz = self.get_parameter("publish_hz").value
        publish_topic_fix = self.get_parameter("publish_topic_fix").value
        publish_hz_fix = self.get_parameter("publish_hz_fix").value

        # ----- 数据缓存 -----
        self._lat = None
        self._lng = None
        self._alt = None
        self._heading = 0.0  # 度
        self._speed = 0.0

        # ----- 订阅: GPS 位置 -----
        self._gps_sub = self.create_subscription(
            NavSatFix, "/gps/fix", self._gps_callback, qos_profile_sensor_data
        )

        # ----- 订阅: IMU 航向 (yaw, 单位: 度!) -----
        self._imu_sub = self.create_subscription(
            Vector3Stamped, "/imu/rpy", self._imu_callback, qos_profile_sensor_data
        )

        # ----- 订阅: GPS 速度 (可选) -----
        self._vel_sub = self.create_subscription(
            TwistStamped, "/gps/vel", self._vel_callback, 10
        )

        # ----- 发布: GPS 位置 (供其他节点使用) -----
        self._fix_pub = self.create_publisher(
            NavSatFix, publish_topic_fix, 10
        )

        # ----- 定时器: 定时上传 -----
        self._timer = self.create_timer(1.0 / publish_hz, self._upload)

        # ----- 定时器: 定时发布本地话题 (独立频率) -----
        self._pub_timer = self.create_timer(1.0 / publish_hz_fix, self._publish_fix)

        # ----- 统计 -----
        self._upload_count = 0
        self._fail_count = 0

        self.get_logger().info(
            f"✅ GPS Upload Node started  server={self._server_url}"
        )

    # ============== 回调 ==============

    def _gps_callback(self, msg):
        """更新 GPS 位置"""
        # 检查定位质量 (status.status: -1=无定位, 0=GPS, >=1=增强)
        if msg.status.status < 0:
            return
        self._lat = msg.latitude
        self._lng = msg.longitude
        self._alt = msg.altitude

    def _imu_callback(self, msg):
        """更新 IMU 航向 (单位: 度)"""
        self._heading = msg.vector.z  # yaw in degrees

    def _vel_callback(self, msg):
        """更新速度 (m/s)"""
        vx = msg.twist.linear.x
        vy = msg.twist.linear.y
        self._speed = math.sqrt(vx * vx + vy * vy)

    # ============== 发布 ==============

    def _publish_fix(self):
        """定时发布 GPS 位置话题 (供同 ROS 网络其他节点使用)"""
        if self._lat is None or self._lng is None or self._alt is None:
            return

        msg = NavSatFix()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "gps"
        msg.latitude = self._lat
        msg.longitude = self._lng
        msg.altitude = self._alt
        msg.status.status = 2  # 有效定位 (STATUS_FIX)
        msg.status.service = 1  # 支持经纬度
        self._fix_pub.publish(msg)

    # ============== 上传 ==============

    def _upload(self):
        """定时上传 GPS 数据到服务器"""
        if self._lat is None or self._lng is None:
            # 尚未收到 GPS 数据
            return

        data = {
            "lat": self._lat,
            "lng": self._lng,
            "heading": round(self._heading, 1),
            "speed": round(self._speed, 2),
        }

        try:
            resp = requests.post(
                self._server_url + "/api/gps",
                json=data,
                timeout=5,
            )
            if resp.status_code == 200:
                self._upload_count += 1
                if self._upload_count % 60 == 0:
                    self.get_logger().info(
                        f"[GPS] uploaded #{self._upload_count}  "
                        f"lat={self._lat:.6f} lng={self._lng:.6f} "
                        f"heading={self._heading:.1f}°"
                    )
            else:
                self._fail_count += 1
                if self._fail_count % 10 == 1:
                    self.get_logger().warn(
                        f"[GPS] server returned {resp.status_code}"
                    )
        except requests.exceptions.ConnectionError:
            self._fail_count += 1
            if self._fail_count % 10 == 1:
                self.get_logger().warn("[GPS] 无法连接服务器")
        except Exception as e:
            self._fail_count += 1
            if self._fail_count % 10 == 1:
                self.get_logger().error(f"[GPS] 上传异常: {e}")


def main():
    rclpy.init()
    node = GpsUploadNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
