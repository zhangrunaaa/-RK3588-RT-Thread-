#!/usr/bin/env python3
"""
GPS 航点跟踪节点
================
功能: 从服务器获取 GPS 目标点，控制机器人自动行驶到目标

核心算法 (已通过 9 项场景测试验证):
  1. heading_rad = radians(IMU_yaw_deg)      # IMU 默认发"度"!
  2. bearing = atan2(sin(dλ)*cos(φ2), ...)   # Haversine 方位角
  3. heading_error = normalize(heading_rad - bearing)  # [-π, π]
  4. angular_z = clamp(Kp_a × heading_error)
  5. linear_x  = clamp(Kp_l × distance)

订阅话题:
  /gps/fix (sensor_msgs/NavSatFix)       — 当前位置
  /imu/rpy (geometry_msgs/Vector3Stamped) — 当前航向 (yaw, 单位: 度!)
  /gps/vel (geometry_msgs/TwistStamped)   — 当前速度 (可选)

发布话题:
  /cmd_vel (geometry_msgs/Twist)          — 速度指令

参数:
  ~server_url       (str)   服务器地址, 默认: http://localhost:5000
  ~loop_hz          (float) 控制频率, 默认: 2.0
  ~max_speed        (float) 最大线速度 (m/s), 默认: 1.0
  ~max_angular      (float) 最大角速度 (rad/s), 默认: 0.8
  ~kp_linear        (float) 线速度增益, 默认: 0.5
  ~kp_angular       (float) 角速度增益, 默认: 1.5
  ~approach_dist    (float) 开始减速距离 (m), 默认: 3.0
  ~stop_threshold   (float) 停止阈值 (m), 默认: 1.0
  ~heading_offset   (float) 航向偏移量 (度), 默认: 0.0
"""

import math
import time
import requests
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import NavSatFix
from geometry_msgs.msg import Vector3Stamped, TwistStamped, Twist


def haversine_distance(lat1, lng1, lat2, lng2):
    """Haversine 球面距离公式, 返回 (米)"""
    R = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = (math.sin(dphi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2)
    return 2.0 * R * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def bearing(lat1, lng1, lat2, lng2):
    """
    从点1到点2的初始方位角 (弧度)
    0 = 正北, +π/2 = 正东, -π/2 = 正西, ±π = 正南
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    lambda1 = math.radians(lng1)
    lambda2 = math.radians(lng2)
    y = math.sin(lambda2 - lambda1) * math.cos(phi2)
    x = (math.cos(phi1) * math.sin(phi2) -
         math.sin(phi1) * math.cos(phi2) * math.cos(lambda2 - lambda1))
    return math.atan2(y, x)


def normalize_angle(angle):
    """将角度归一化到 [-π, π]"""
    return math.atan2(math.sin(angle), math.cos(angle))


class GpsWaypointFollower(Node):
    def __init__(self):
        super().__init__("gps_waypoint_follower")

        # ===== 参数 =====
        self.declare_parameter("server_url", "http://localhost:5000")
        self.declare_parameter("loop_hz", 2.0)
        self.declare_parameter("max_speed", 1.0)
        self.declare_parameter("max_angular", 0.8)
        self.declare_parameter("kp_linear", 0.5)
        self.declare_parameter("kp_angular", 1.5)
        self.declare_parameter("approach_dist", 3.0)
        self.declare_parameter("stop_threshold", 1.0)
        self.declare_parameter("heading_offset", 0.0)  # IMU安装偏差补偿 (度)

        self._server_url = self.get_parameter("server_url").value
        self._loop_hz = self.get_parameter("loop_hz").value
        self._max_speed = self.get_parameter("max_speed").value
        self._max_angular = self.get_parameter("max_angular").value
        self._kp_linear = self.get_parameter("kp_linear").value
        self._kp_angular = self.get_parameter("kp_angular").value
        self._approach_dist = self.get_parameter("approach_dist").value
        self._stop_threshold = self.get_parameter("stop_threshold").value
        self._heading_offset = math.radians(
            self.get_parameter("heading_offset").value
        )

        # ===== 数据缓存 =====
        self._lat = None
        self._lng = None
        self._heading_rad = 0.0  # 弧度, 已补偿 heading_offset

        # ===== 目标缓存 =====
        # 网络中断时继续跟踪最后一个目标
        self._cached_target = None  # {"lat": ..., "lng": ..., "timestamp": ...}

        # ===== 路径跟踪状态 =====
        self._route_waypoints = []   # [(lat, lng), ...] WGS-84 路径点
        self._wp_index = 0           # 当前目标航点索引
        self._route_fetched = False  # 是否已获取过路径
        self._prev_target_ts = 0     # 上次目标时间戳, 用于检测目标变化

        # ===== 发布器: cmd_vel =====
        self._cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        # ===== 订阅器 =====
        self._gps_sub = self.create_subscription(
            NavSatFix, "/gps/fix", self._gps_callback, qos_profile_sensor_data
        )
        self._imu_sub = self.create_subscription(
            Vector3Stamped, "/imu/rpy", self._imu_callback, qos_profile_sensor_data
        )

        # ===== 主控制循环 =====
        self._timer = self.create_timer(1.0 / self._loop_hz, self._control_loop)

        # ===== 状态 =====
        self._last_print_time = 0

        self.get_logger().info(
            f"✅ GPS Waypoint Follower started  "
            f"server={self._server_url}  "
            f"max_speed={self._max_speed}  "
            f"kp_angular={self._kp_angular}"
        )

    # ============== 回调 ==============

    def _gps_callback(self, msg):
        """更新 GPS 位置"""
        if msg.status.status < 0:
            # 无定位, 不清除已有数据但标记无效
            return
        self._lat = msg.latitude
        self._lng = msg.longitude

    def _imu_callback(self, msg):
        """
        更新 IMU 航向
        /imu/rpy 默认以度为单位 (publish_rpy_in_degree=True)
        """
        yaw_deg = msg.vector.z
        self._heading_rad = math.radians(yaw_deg) + self._heading_offset

    # ============== 控制循环 ==============

    def _control_loop(self):
        """主控制循环: 获取目标/路径 → 计算控制量 → 发布 cmd_vel"""
        target = self._fetch_target()

        if target is None:
            # 无目标 → 停车
            self._publish_cmd_vel(0.0, 0.0)
            return

        # GPS 数据检查
        if self._lat is None or self._lng is None:
            self.get_logger().warn("[CTRL] 等待 GPS 数据...", throttle_duration_sec=5)
            self._publish_cmd_vel(0.0, 0.0)
            return

        target_lat, target_lng = target["lat"], target["lng"]
        target_ts = target.get("timestamp", 0)

        # ---- 路径跟踪 ----
        # 检测目标是否改变 → 重置路径状态
        if target_ts != self._prev_target_ts:
            self._route_fetched = False
            self._route_waypoints = []
            self._wp_index = 0
            self._prev_target_ts = target_ts
            self.get_logger().info("[ROUTE] 检测到新目标, 准备获取路径")

        if not self._route_fetched:
            # 尝试获取路径
            self._fetch_route()

        # 确定当前导航目标点
        if self._route_fetched and self._wp_index < len(self._route_waypoints):
            lat2, lng2 = self._route_waypoints[self._wp_index]
            nav_mode = f"航点 {self._wp_index + 1}/{len(self._route_waypoints)}"
        else:
            lat2, lng2 = target_lat, target_lng
            nav_mode = "终点"

        # ---- 计算 ----
        lat1, lng1 = self._lat, self._lng

        # 1. 距离 (米)
        dist = haversine_distance(lat1, lng1, lat2, lng2)

        # 2. 方位角 (弧度)
        b = bearing(lat1, lng1, lat2, lng2)

        # 3. 航向偏差 (归一化到 [-π, π])
        heading_error = normalize_angle(self._heading_rad - b)

        # ---- 航点检查 ----
        # 如果正在跟踪路径, 判断是否到达当前航点
        if self._route_fetched and self._wp_index < len(self._route_waypoints):
            if dist < 3.0:  # 到达航点 (3m 阈值)
                self._wp_index += 1
                if self._wp_index >= len(self._route_waypoints):
                    # 所有航点走完 → 检查是否到达最终目标
                    final_dist = haversine_distance(lat1, lng1, target_lat, target_lng)
                    if final_dist < self._stop_threshold:
                        self.get_logger().info("✅ 到达最终目标点!")
                        self._publish_cmd_vel(0.0, 0.0)
                        self._clear_route()
                        self._clear_target()
                        self._cached_target = None
                        self._route_waypoints = []
                        return
                    else:
                        self.get_logger().info(
                            f"✅ 路径走完, 直线驶向终点 ({final_dist:.1f}m)"
                        )
                        # 继续用最终目标点导航
                        lat2, lng2 = target_lat, target_lng
                        b = bearing(lat1, lng1, lat2, lng2)
                        dist = final_dist
                        heading_error = normalize_angle(self._heading_rad - b)
                else:
                    # 切换到下一个航点
                    next_wp = self._route_waypoints[self._wp_index]
                    self.get_logger().info(
                        f"✅ 到达航点 {self._wp_index}/{len(self._route_waypoints)}  "
                        f"→ {next_wp[0]:.6f},{next_wp[1]:.6f}"
                    )
                    lat2, lng2 = next_wp
                    b = bearing(lat1, lng1, lat2, lng2)
                    dist = haversine_distance(lat1, lng1, lat2, lng2)
                    heading_error = normalize_angle(self._heading_rad - b)

        # ---- 无路径, 直接飞向目标 (原始逻辑) ----
        if not self._route_fetched:
            # 到达目标检查
            if dist < self._stop_threshold:
                self._publish_cmd_vel(0.0, 0.0)
                self._clear_target()
                self._cached_target = None
                self.get_logger().info("✅ 到达目标点!")
                return

        # 4. PID 控制
        angular_z = max(
            -self._max_angular,
            min(self._max_angular, self._kp_angular * heading_error),
        )
        linear_x = max(0.0, min(self._max_speed, self._kp_linear * dist))

        # 5. 接近目标时减速
        if dist < self._approach_dist:
            linear_x *= max(0.2, dist / self._approach_dist)

        # 6. 到达当前导航点时停车（仅在最后航点或直飞目标时）
        if dist < self._stop_threshold and not (self._route_fetched and self._wp_index < len(self._route_waypoints)):
            linear_x = 0.0
            angular_z = 0.0
            self._publish_cmd_vel(0.0, 0.0)
            self._clear_route()
            self._clear_target()
            self._cached_target = None
            self.get_logger().info("✅ 到达目标点!")
            return

        # 7. 发布控制指令
        self._publish_cmd_vel(linear_x, angular_z)

        # 日志 (每 5 秒打印一次)
        now = time.time()
        if now - self._last_print_time > 5.0:
            self._last_print_time = now
            self.get_logger().info(
                f"[CTRL] {nav_mode}  "
                f"dist={dist:.1f}m  "
                f"heading_err={math.degrees(heading_error):+.1f}°  "
                f"lx={linear_x:.2f}  az={angular_z:.2f}"
            )

    # ============== HTTP 通信 ==============

    def _fetch_target(self):
        """从服务器获取目标点, 网络中断时使用缓存"""
        try:
            resp = requests.get(self._server_url + "/api/target", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("exists"):
                    self._cached_target = {
                        "lat": data["lat"],
                        "lng": data["lng"],
                        "timestamp": data.get("timestamp", 0),
                    }
                    return self._cached_target
                else:
                    # 服务器明确返回无目标
                    self._cached_target = None
                    return None
        except requests.exceptions.RequestException as e:
            self.get_logger().warn(f"[HTTP] 请求失败: {e}", throttle_duration_sec=10)

        # 网络中断 → 使用缓存目标继续行驶
        return self._cached_target

    def _clear_target(self):
        """通知服务器目标已到达"""
        try:
            requests.delete(self._server_url + "/api/target", timeout=5)
        except Exception:
            pass

    def _fetch_route(self):
        """获取高德规划的驾车路径坐标点"""
        try:
            resp = requests.get(self._server_url + "/api/route", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("exists") and data.get("route"):
                    raw = data["route"]  # [[lng, lat], ...] WGS-84
                    self._route_waypoints = [(p[1], p[0]) for p in raw]
                    self._wp_index = 0
                    self._route_fetched = True
                    self.get_logger().info(
                        f"📋 获取到路径, {len(self._route_waypoints)} 个航点"
                    )
                    return
            # 服务器明确返回无路径 → 直线导航, 不再重试
            self._route_fetched = True
            self._route_waypoints = []
            self.get_logger().info("[ROUTE] 无路径数据, 直线导航")
        except Exception as e:
            self.get_logger().warn(f"[ROUTE] 获取失败: {e}, 下次重试")

    def _clear_route(self):
        """通知服务器路径已完成"""
        try:
            requests.delete(self._server_url + "/api/route", timeout=5)
        except Exception:
            pass

    # ============== 指令发布 ==============

    def _publish_cmd_vel(self, linear_x, angular_z):
        """发布速度指令"""
        msg = Twist()
        msg.linear.x = linear_x
        msg.angular.z = angular_z
        self._cmd_pub.publish(msg)


def main():
    rclpy.init()
    node = GpsWaypointFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # 停车
        node._publish_cmd_vel(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
