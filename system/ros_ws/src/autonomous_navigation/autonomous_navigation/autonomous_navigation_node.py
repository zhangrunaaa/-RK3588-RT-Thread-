"""
Autonomous Navigation Node — Main State Machine
================================================
Orchestrates the full navigation pipeline:
  EKF localization → Global path planning → Trajectory tracking → DWA avoidance

States:
  IDLE → LOCALIZE → PLAN_PATH → TRACK → GOAL_REACHED → IDLE
                     ↑            ↓
                   REPLAN       AVOID (temporary)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, QoSHistoryPolicy
import numpy as np
from enum import Enum, auto
from typing import Optional

from sensor_msgs.msg import NavSatFix, LaserScan
from geometry_msgs.msg import Twist, Point, Quaternion
from std_msgs.msg import Header
from std_srvs.srv import SetBool, Trigger
from sensor_msgs.msg import Imu

from .ekf_localizer import EKFLocalizer
from .path_planner import PathPlanner
from .trajectory_tracker import TrajectoryTracker
from .dwa_avoider import DWAAvoider
from .coordinate_transformer import wgs84_to_gcj02, gcj02_to_amap_xy, haversine_distance


class NavState(Enum):
    IDLE = auto()
    LOCALIZE = auto()
    PLAN_PATH = auto()
    TRACK = auto()
    AVOID = auto()
    GOAL_REACHED = auto()
    REPLAN = auto()


class AutonomousNavigationNode(Node):
    """
    Main autonomous navigation state machine.

    Pipeline per control cycle:
      1. Update EKF with GPS + IMU
      2. If path exists: trajectory tracking (PD control)
      3. If LiDAR data available: DWA avoidance override
      4. Publish velocity command
    """

    def __init__(self):
        super().__init__('autonomous_navigation_node')

        # Load config
        self._config = self._load_config()

        # Core modules
        self._ekf = EKFLocalizer(self._config)
        self._planner = PathPlanner(self._config)
        self._tracker = TrajectoryTracker(self._config)
        self._dwa = DWAAvoider(self._config)

        # State
        self._state = NavState.IDLE
        self._goal = None  # (lat, lon) in WGS-84

        # Sensor data buffers
        self._gps_fix: Optional[NavSatFix] = None
        self._imu_yaw: Optional[float] = None
        self._scan: Optional[LaserScan] = None
        self._scan_received = False
        self._gps_received = False
        self._imu_received = False

        # Control outputs
        self._cmd_vx = 0.0
        self._cmd_vy = 0.0
        self._cmd_vt = 0.0

        # Timing
        self._last_control_time = self.get_clock().now()
        self._last_localize_time = self.get_clock().now()
        self._state_start_time = self.get_clock().now()
        self._replan_count = 0
        self._max_replans = 3

        # QoS profiles
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
        )

        # Subscribers
        self._sub_gps = self.create_subscription(
            NavSatFix, self._config['gps_fix_topic'], self._cb_gps, sensor_qos)
        self._sub_scan = self.create_subscription(
            LaserScan, self._config['scan_topic'], self._cb_scan, sensor_qos)

        # IMU subscription (handles both /imu/rpy and /imu/data)
        if self._config.get('imu_rpy_topic'):
            self._sub_imu_rpy = self.create_subscription(
                Imu, self._config['imu_rpy_topic'], self._cb_imu_rpy, sensor_qos)
        else:
            self._sub_imu_data = self.create_subscription(
                Imu, self._config['imu_data_topic'], self._cb_imu_data, sensor_qos)

        # Publishers
        self._pub_cmd_vel = self.create_publisher(
            Twist, self._config['cmd_vel_topic'], 10)
        self._pub_state = self.create_publisher(
            Point, 'nav_state', 10)

        # Services
        self._srv_navigate = self.create_service(
            Trigger, 'navigate_to_goal', self._cb_navigate)
        self._srv_cancel = self.create_service(
            SetBool, 'cancel_navigation', self._cb_cancel)

        # Control timer
        control_rate = self._config.get('control_rate', 20.0)
        self._control_timer = self.create_timer(
            1.0 / control_rate, self._control_loop)

        # Localization timer (higher frequency)
        loc_rate = self._config.get('localization_rate', 50.0)
        self._loc_timer = self.create_timer(
            1.0 / loc_rate, self._localize_step)

        self.get_logger().info('AutonomousNavigationNode initialized')

    def _load_config(self) -> dict:
        """Load parameters from ROS parameter server or defaults."""
        config = {}

        # Topics
        config['gps_fix_topic'] = self.declare_parameter('gps_fix_topic', '/gps/fix').value
        config['imu_rpy_topic'] = self.declare_parameter('imu_rpy_topic', '/imu/rpy').value
        config['imu_data_topic'] = self.declare_parameter('imu_data_topic', '/imu/data').value
        config['scan_topic'] = self.declare_parameter('scan_topic', '/scan').value
        config['cmd_vel_topic'] = self.declare_parameter('cmd_vel_topic', '/cmd_vel').value

        # EKF parameters
        config['ekf_process_noise'] = self.declare_parameter('ekf_process_noise', [0.1, 0.1, 0.05, 0.5, 0.5, 0.3]).value
        config['ekf_measurement_noise_gps'] = self.declare_parameter('ekf_measurement_noise_gps', [1.0, 1.0]).value
        config['ekf_measurement_noise_imu'] = self.declare_parameter('ekf_measurement_noise_imu', 0.3).value
        config['ekf_initial_covariance'] = self.declare_parameter('ekf_initial_covariance', [0.5, 0.5, 0.1, 1.0, 1.0, 0.5]).value

        # AMap parameters
        config['amap_api_key'] = self.declare_parameter('amap_api_key', '').value
        config['amap_api_url'] = self.declare_parameter('amap_api_url', 'https://restapi.amap.com/v3/direction/walking').value
        config['path_smooth_method'] = self.declare_parameter('path_smooth_method', 'bezier').value
        config['path_interpolation_distance'] = self.declare_parameter('path_interpolation_distance', 2.0).value
        config['max_deviation_before_replan'] = self.declare_parameter('max_deviation_before_replan', 10.0).value

        # PD control parameters
        config['kp_lateral'] = self.declare_parameter('kp_lateral', 1.2).value
        config['kd_lateral'] = self.declare_parameter('kd_lateral', 0.3).value
        config['kp_heading'] = self.declare_parameter('kp_heading', 1.5).value
        config['kd_heading'] = self.declare_parameter('kd_heading', 0.4).value
        config['max_linear_x'] = self.declare_parameter('max_linear_x', 1.0).value
        config['max_angular_z'] = self.declare_parameter('max_angular_z', 0.8).value
        config['min_linear_x'] = self.declare_parameter('min_linear_x', 0.1).value
        config['goal_radius'] = self.declare_parameter('goal_radius', 2.0).value
        config['goal_yaw_tolerance'] = self.declare_parameter('goal_yaw_tolerance', 0.3).value

        # DWA parameters
        config['dwa_enabled'] = self.declare_parameter('dwa_enabled', True).value
        config['dwa_vx_samples'] = self.declare_parameter('dwa_vx_samples', 6).value
        config['dwa_vy_samples'] = self.declare_parameter('dwa_vy_samples', 5).value
        config['dwa_vtheta_samples'] = self.declare_parameter('dwa_vtheta_samples', 8).value
        config['dwa_sim_time'] = self.declare_parameter('dwa_sim_time', 1.5).value
        config['dwa_sim_dt'] = self.declare_parameter('dwa_sim_dt', 0.1).value
        config['dwa_obstacle_weight'] = self.declare_parameter('dwa_obstacle_weight', 1.0).value
        config['dwa_heading_weight'] = self.declare_parameter('dwa_heading_weight', 0.8).value
        config['dwa_velocity_weight'] = self.declare_parameter('dwa_velocity_weight', 0.3).value
        config['dwa_lateral_weight'] = self.declare_parameter('dwa_lateral_weight', 0.1).value
        config['safety_stop_distance'] = self.declare_parameter('safety_stop_distance', 0.4).value
        config['dwa_detection_range'] = self.declare_parameter('dwa_detection_range', 3.0).value
        config['robot_radius'] = self.declare_parameter('robot_radius', 0.25).value
        config['inflation_radius'] = self.declare_parameter('inflation_radius', 0.35).value

        # Control rates
        config['control_rate'] = self.declare_parameter('control_rate', 20.0).value
        config['localization_rate'] = self.declare_parameter('localization_rate', 50.0).value

        return config

    # ── Callbacks ───────────────────────────────────────────

    def _cb_gps(self, msg: NavSatFix):
        self._gps_fix = msg
        self._gps_received = True

    def _cb_scan(self, msg: LaserScan):
        self._scan = msg
        self._scan_received = True

    def _cb_imu_rpy(self, msg: Imu):
        """Extract yaw from IMU quaternion."""
        q = msg.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self._imu_yaw = np.arctan2(siny_cosp, cosy_cosp)
        self._imu_received = True

    def _cb_imu_data(self, msg: Imu):
        """Also extract yaw from /imu/data."""
        q = msg.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self._imu_yaw = np.arctan2(siny_cosp, cosy_cosp)
        self._imu_received = True

    def _cb_navigate(self, req, resp):
        """Service: start navigation to goal (expects lat, lon in request)."""
        # This is a simplified Trigger service — the actual goal
        # could be set via a different service or action.
        # For now, goal is set via set_goal method.
        self.get_logger().warn('navigate_to_goal triggered but goal not set via service')
        resp.success = False
        resp.message = 'Use set_goal() or /set_navigation_goal service'
        return resp

    def _cb_cancel(self, req: SetBool, resp):
        """Service: cancel navigation."""
        if req.data:  # true = cancel
            self._cancel_navigation()
            resp.success = True
            resp.message = 'Navigation cancelled'
        else:
            resp.success = False
            resp.message = 'Set data to true to cancel'
        return resp

    # ── State Machine ───────────────────────────────────────

    def set_goal(self, goal_lat: float, goal_lon: float):
        """Set a navigation goal (WGS-84 coordinates)."""
        self._goal = (goal_lat, goal_lon)
        self._replan_count = 0
        self._transition_to(NavState.LOCALIZE)
        self.get_logger().info(f'Goal set: ({goal_lat:.6f}, {goal_lon:.6f})')

    def _cancel_navigation(self):
        self._goal = None
        self._ekf.reset()
        self._tracker.reset()
        self._dwa.reset()
        self._cmd_vx = 0.0
        self._cmd_vy = 0.0
        self._cmd_vt = 0.0
        self._publish_cmd_vel()
        self._transition_to(NavState.IDLE)
        self.get_logger().info('Navigation cancelled')

    def _transition_to(self, new_state: NavState):
        if new_state != self._state:
            self.get_logger().info(
                f'State: {self._state.name} → {new_state.name}')
            self._state = new_state
            self._state_start_time = self.get_clock().now()

    def _control_loop(self):
        """Main control loop — called at control_rate."""
        now = self.get_clock().now()
        dt = (now - self._last_control_time).nanoseconds / 1e9
        self._last_control_time = now
        dt = max(0.01, min(dt, 0.5))  # clamp

        if self._state == NavState.IDLE:
            self._cmd_vx = 0.0
            self._cmd_vy = 0.0
            self._cmd_vt = 0.0

        elif self._state == NavState.LOCALIZE:
            self._handle_localize()

        elif self._state == NavState.PLAN_PATH:
            self._handle_plan_path()

        elif self._state == NavState.TRACK:
            self._handle_track(dt)

        elif self._state == NavState.AVOID:
            self._handle_avoid(dt)

        elif self._state == NavState.REPLAN:
            self._handle_replan()

        elif self._state == NavState.GOAL_REACHED:
            self._cmd_vx = 0.0
            self._cmd_vy = 0.0
            self._cmd_vt = 0.0

        self._publish_cmd_vel()
        self._publish_state()

    def _localize_step(self):
        """Periodic EKF prediction — runs at localization_rate."""
        if not (self._gps_received and self._imu_received):
            return

        dt = 1.0 / self._config.get('localization_rate', 50.0)

        # EKF predict with current commanded velocities
        self._ekf.predict(self._cmd_vx, self._cmd_vy, self._cmd_vt, dt)

        # EKF update with GPS
        if self._gps_fix:
            lat, lon = self._gps_fix.latitude, self._gps_fix.longitude
            if self._config.get('evil_transform_enabled', True):
                lat, lon = wgs84_to_gcj02(lat, lon)
            gps_x, gps_y = gcj02_to_amap_xy(
                lat, lon,
                self._planner._origin_lat if hasattr(self._planner, '_origin_lat') else lat,
                self._planner._origin_lon if hasattr(self._planner, '_origin_lon') else lon,
            )
            self._ekf.update_gps(gps_x, gps_y)

        # EKF update with IMU yaw
        if self._imu_yaw is not None:
            self._ekf.update_imu(self._imu_yaw)

    # ── State Handlers ──────────────────────────────────────

    def _handle_localize(self):
        """Wait for EKF to have a stable estimate."""
        if not self._ekf._has_estimate:
            return

        ekf_state = self._ekf.get_state()
        cov = ekf_state['covariance']
        # Check position covariance is within bounds
        pos_std = np.sqrt(cov[0, 0] + cov[1, 1])
        if pos_std > 5.0:  # Not stable yet
            return

        # Set planner origin
        if self._gps_fix:
            lat, lon = self._gps_fix.latitude, self._gps_fix.longitude
            if self._config.get('evil_transform_enabled', True):
                lat, lon = wgs84_to_gcj02(lat, lon)
            self._planner.set_origin(lat, lon)

        self._transition_to(NavState.PLAN_PATH)

    def _handle_plan_path(self):
        """Plan global path from current position to goal."""
        if self._goal is None or not self._gps_fix:
            self._transition_to(NavState.IDLE)
            return

        current = (self._gps_fix.latitude, self._gps_fix.longitude)
        path = self._planner.plan_path(
            current[0], current[1],
            self._goal[0], self._goal[1],
        )

        if path is None or len(path) < 2:
            self.get_logger().error('Path planning failed')
            self._transition_to(NavState.IDLE)
            return

        # Convert path from lat/lon to local XY if needed
        # (PathPlanner.plan_path already returns local XY)
        self._tracker.set_path(path)
        self.get_logger().info(f'Path planned: {len(path)} waypoints')
        self._transition_to(NavState.TRACK)

    def _handle_track(self, dt: float):
        """Trajectory tracking with optional DWA avoidance override."""
        if self._goal is None:
            self._transition_to(NavState.IDLE)
            return

        # Get current EKF state
        ekf_state = self._ekf.get_state()
        x, y, yaw = ekf_state['x'], ekf_state['y'], ekf_state['yaw']

        # Compute trajectory tracking control
        linear_x, angular_z, info = self._tracker.compute_control(x, y, yaw, dt)

        # Check if goal reached
        if info.get('goal_reached', False):
            self._transition_to(NavState.GOAL_REACHED)
            return

        # Determine goal angle for DWA
        if self._tracker._path is not None and self._tracker._target_idx < len(self._tracker._path) - 1:
            target = self._tracker._path[self._tracker._target_idx]
        else:
            target = self._tracker._path[-1] if self._tracker._path is not None else np.array([x, y])
        goal_angle = np.arctan2(target[1] - y, target[0] - x)

        # DWA avoidance override
        if self._config.get('dwa_enabled', True) and self._scan_received:
            self._dwa.update_from_scan(
                self._scan.ranges,
                self._scan.angle_min,
                self._scan.angle_increment,
            )

            if self._dwa.is_emergency:
                self._transition_to(NavState.AVOID)
                return

            # DWA computes optimal velocities
            dwa_vx = linear_x
            dwa_vy = 0.0
            dwa_vt = angular_z
            cmd_vx, cmd_vy, cmd_vt = self._dwa.compute_avoidance(
                linear_x, 0.0, angular_z, goal_angle)

            if cmd_vx != linear_x or cmd_vt != angular_z:
                # DWA modified the command — publish its result
                self._cmd_vx = cmd_vx
                self._cmd_vy = cmd_vy
                self._cmd_vt = cmd_vt
                return

        # No DWA override: use PD tracking output
        self._cmd_vx = linear_x
        self._cmd_vy = 0.0
        self._cmd_vt = angular_z

        # Check deviation for replanning
        deviation = info.get('lateral_error', 0.0)
        max_dev = self._config.get('max_deviation_before_replan', 10.0)
        if abs(deviation) > max_dev and self._replan_count < self._max_replans:
            self.get_logger().warn(f'Deviated {deviation:.1f}m, replanning')
            self._transition_to(NavState.REPLAN)

    def _handle_avoid(self, dt: float):
        """Emergency obstacle avoidance mode."""
        if not self._scan_received:
            self._transition_to(NavState.TRACK)
            return

        # Update DWA with latest scan
        self._dwa.update_from_scan(
            self._scan.ranges,
            self._scan.angle_min,
            self._scan.angle_increment,
        )

        if not self._dwa.is_emergency:
            self._transition_to(NavState.TRACK)
            return

        # Get goal angle for avoidance
        ekf_state = self._ekf.get_state()
        x, y, yaw = ekf_state['x'], ekf_state['y'], ekf_state['yaw']
        if self._tracker._path is not None and self._tracker._target_idx < len(self._tracker._path) - 1:
            target = self._tracker._path[self._tracker._target_idx]
        else:
            target = np.array([x + 1.0, y])
        goal_angle = np.arctan2(target[1] - y, target[0] - x)

        # DWA computes evasive velocities
        cmd_vx, cmd_vy, cmd_vt = self._dwa.compute_avoidance(
            0.0, 0.0, 0.0, goal_angle)
        self._cmd_vx = cmd_vx
        self._cmd_vy = cmd_vy
        self._cmd_vt = cmd_vt

        # Timeout: if in avoid too long, go back to track
        elapsed = (self.get_clock().now() - self._state_start_time).nanoseconds / 1e9
        if elapsed > 5.0:
            self._transition_to(NavState.TRACK)

    def _handle_replan(self):
        """Re-plan path from current position."""
        self._replan_count += 1
        self._transition_to(NavState.PLAN_PATH)

    # ── Publish ─────────────────────────────────────────────

    def _publish_cmd_vel(self):
        """Publish velocity command."""
        msg = Twist()
        msg.linear.x = float(self._cmd_vx)
        msg.linear.y = float(self._cmd_vy)
        msg.angular.z = float(self._cmd_vt)
        self._pub_cmd_vel.publish(msg)

    def _publish_state(self):
        """Publish navigation state for diagnostics."""
        msg = Point()
        msg.x = self._state.value
        msg.y = self._ekf.get_state().get('x', 0.0)
        msg.z = self._ekf.get_state().get('y', 0.0)
        self._pub_state.publish(msg)

    # ── Public API ──────────────────────────────────────────

    def get_state_summary(self) -> dict:
        """Get full navigation state summary."""
        ekf_state = self._ekf.get_state()
        return {
            'state': self._state.name,
            'goal_lat': self._goal[0] if self._goal else None,
            'goal_lon': self._goal[1] if self._goal else None,
            'ekf': ekf_state,
            'cmd_vel': {
                'vx': self._cmd_vx,
                'vy': self._cmd_vy,
                'vt': self._cmd_vt,
            },
            'emergency': self._dwa.is_emergency,
        }


def main(args=None):
    rclpy.init(args=args)
    node = AutonomousNavigationNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
