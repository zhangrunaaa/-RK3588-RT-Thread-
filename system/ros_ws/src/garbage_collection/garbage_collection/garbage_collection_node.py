"""
Garbage Collection Node
=======================
Main state-machine node for the garbage recognition and autonomous collection
subsystem (document section 2.3.2.6).

Architecture:
  Camera → YOLO Detection → Visual Servo Control → Arm Grasp → Collection

State Machine:
  IDLE → DETECTING → APPROACHING → ALIGNING → GRASPING → COLLECTED → IDLE
                                   → RETRY → ABORT

Topics:
  Subscribed:
    /camera/image_raw   (sensor_msgs/Image)   — camera feed
    /arm/status          (std_msgs/String)      — arm feedback
  Published:
    /cmd_vel             (geometry_msgs/Twist)  — chassis velocity
    /garbage_collection/status (std_msgs/String) — task status
    /garbage_collection/arm_command (std_msgs/String) — arm commands
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from std_msgs.msg import String, Header
import numpy as np
import time
import threading

try:
    from cv_bridge import CvBridge
except ImportError:
    CvBridge = None

from .visual_servo import VisualServoController
from .yolo_detector import YOLODetector
from .arm_controller import ArmController

# ── State Machine ──────────────────────────────────────────────────────

class State:
    IDLE = 'IDLE'
    DETECTING = 'DETECTING'
    APPROACHING = 'APPROACHING'
    ALIGNING = 'ALIGNING'
    GRASPING = 'GRASPING'
    COLLECTED = 'COLLECTED'
    RETRY = 'RETRY'
    ABORT = 'ABORT'


class GarbageCollectionNode(Node):
    """
    Main orchestrator node for garbage detection and collection.

    Implements the full pipeline described in section 2.3.2.6:
      Visual detection → Visual servo control → Arm scheduling
    """

    def __init__(self):
        super().__init__('garbage_collection_node')

        # Load parameters
        config = self._load_config()

        # Core components
        self._detector = YOLODetector(
            model_path=config.get('yolo_model_path', ''),
            confidence=config.get('confidence_threshold', 0.5),
            nms_threshold=config.get('nms_threshold', 0.45),
            use_rknn=config.get('use_rknn', False),
            class_filter=list(range(8)),  # Garbage classes 0-7
        )
        self._servo = VisualServoController(config)
        self._arm = ArmController(config)

        # CV bridge
        self._bridge = CvBridge() if CvBridge else None

        # Control rate
        self._control_rate = config.get('control_rate', 30.0)

        # Timeouts
        self._detect_timeout = config.get('detect_timeout', 30.0)
        self._approach_timeout = config.get('approach_timeout', 60.0)
        self._max_retry = config.get('max_retry_count', 3)

        # Frame dimensions
        self._frame_w = config.get('frame_width', 640)
        self._frame_h = config.get('frame_height', 480)

        # ── State ──
        self._state = State.IDLE
        self._state_start_time = 0.0
        self._retry_count = 0
        self._current_target = None  # Latest detection result
        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self._task_active = False

        # ── Publishers ──
        self._cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._status_pub = self.create_publisher(String, '/garbage_collection/status', 10)
        self._arm_cmd_pub = self.create_publisher(String, '/garbage_collection/arm_command', 10)
        self._debug_pub = self.create_publisher(Header, '/garbage_collection/debug', 10)

        # ── Subscribers ──
        camera_topic = config.get('camera_topic', '/camera/image_raw')
        self._camera_sub = self.create_subscription(
            Image, camera_topic, self._image_callback, qos_profile_sensor_data)
        self._arm_status_sub = self.create_subscription(
            String, '/garbage_collection/arm_status', self._arm_status_callback, 10)

        # ── Control timer ──
        dt = 1.0 / self._control_rate
        self._control_timer = self.create_timer(dt, self._control_loop)

        self.get_logger().info('=' * 50)
        self.get_logger().info('Garbage Collection Node started')
        self.get_logger().info(f'  State: {self._state}')
        self.get_logger().info(f'  Camera topic: {camera_topic}')
        self.get_logger().info(f'  Control rate: {self._control_rate} Hz')
        self.get_logger().info(f'  Max retry: {self._max_retry}')
        self.get_logger().info('=' * 50)
        self._publish_status('NODE_STARTED')

    def _load_config(self):
        """Load configuration from ROS 2 parameters."""
        config = {}
        param_map = [
            ('camera_topic', '/camera/image_raw'),
            ('frame_width', 640), ('frame_height', 480),
            ('yolo_model_path', ''), ('confidence_threshold', 0.5),
            ('nms_threshold', 0.45), ('use_rknn', False),
            ('kp_heading', 0.008), ('kd_heading', 0.001),
            ('kp_distance', 0.0005), ('ki_distance', 0.00001),
            ('kd_distance', 0.0001),
            ('dead_zone_x', 15), ('dead_zone_y', 10), ('dead_zone_area', 500),
            ('target_area_ref', 15000), ('approach_area_threshold', 20000),
            ('max_angular_z', 0.5), ('max_linear_x', 0.3), ('min_linear_x', 0.02),
            ('control_rate', 30.0),
            ('arm_serial_port', '/dev/servo_arm'), ('arm_baudrate', 115200),
            ('arm_servo_count', 4),
            ('arm_link_1', 50), ('arm_link_2', 80), ('arm_link_3', 100), ('arm_link_4', 60),
            ('grasp_duration', 3.0), ('lift_height_angle', 90),
            ('collect_position_angle', 45),
            ('detect_timeout', 30.0), ('approach_timeout', 60.0),
            ('max_retry_count', 3),
        ]
        for name, default in param_map:
            self.declare_parameter(name, default)
            config[name] = self.get_parameter(name).value
        return config

    # ── Callbacks ─────────────────────────────────────────────────

    def _image_callback(self, msg):
        """Store latest camera frame."""
        if self._bridge is None:
            return
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, 'bgr8')
            with self._frame_lock:
                self._latest_frame = frame
        except Exception as e:
            self.get_logger().warn(f'Image conversion error: {e}')

    def _arm_status_callback(self, msg):
        """Handle arm status feedback."""
        self.get_logger().debug(f'Arm status: {msg.data}')

    # ── State Machine ─────────────────────────────────────────────

    def _transition_to(self, new_state: str):
        """Transition state machine and log."""
        old_state = self._state
        self._state = new_state
        self._state_start_time = self.get_clock().now().nanoseconds / 1e9
        self.get_logger().info(f'State: {old_state} → {new_state}')
        self._publish_status(f'STATE:{new_state}')

    def _publish_status(self, msg: str):
        """Publish status message."""
        status_msg = String()
        status_msg.data = f'[{self.get_clock().now().nanoseconds / 1e9:.1f}] {msg}'
        self._status_pub.publish(status_msg)

    def _publish_zero_vel(self):
        """Publish zero velocity command."""
        twist = Twist()
        self._cmd_vel_pub.publish(twist)

    def _elapsed(self) -> float:
        """Seconds since last state transition."""
        now = self.get_clock().now().nanoseconds / 1e9
        return now - self._state_start_time

    # ── Main Control Loop ────────────────────────────────────────

    def _control_loop(self):
        """Main state machine tick — runs at control_rate Hz."""
        if self._state == State.IDLE:
            self._handle_idle()
        elif self._state == State.DETECTING:
            self._handle_detecting()
        elif self._state == State.APPROACHING:
            self._handle_approaching()
        elif self._state == State.ALIGNING:
            self._handle_aligning()
        elif self._state == State.GRASPING:
            self._handle_grasping()
        elif self._state == State.COLLECTED:
            self._handle_collected()
        elif self._state == State.RETRY:
            self._handle_retry()
        elif self._state == State.ABORT:
            self._handle_abort()

    # ── State Handlers ───────────────────────────────────────────

    def _handle_idle(self):
        """IDLE: waiting for task trigger."""
        pass  # Task triggered externally via start_collection()

    def _handle_detecting(self):
        """DETECTING: run YOLO inference on frames."""
        if self._elapsed() > self._detect_timeout:
            self.get_logger().warn('Detection timeout — no garbage found')
            self._publish_status('DETECT_TIMEOUT')
            self._transition_to(State.ABORT)
            return

        frame = self._get_frame()
        if frame is None:
            return

        results = self._detector.detect(frame)
        if results:
            # Pick highest confidence garbage
            best = max(results, key=lambda r: r['confidence'])
            self._current_target = best
            self.get_logger().info(
                f'Garbage detected: {best["class_name"]} '
                f'({best["confidence"]:.2f}) at {best["bbox"]}')
            self._publish_status(f'DETECTED:{best["class_name"]}:{best["confidence"]:.2f}')
            self._transition_to(State.APPROACHING)
        else:
            # No detection — keep scanning
            pass

    def _handle_approaching(self):
        """
        APPROACHING: use visual servo to align chassis with target.

        Implements Eq.24 (PD heading) and Eq.25 (PID distance) from
        document section 2.3.2.6.
        """
        if self._elapsed() > self._approach_timeout:
            self.get_logger().warn('Approach timeout')
            self._publish_zero_vel()
            self._transition_to(State.RETRY)
            return

        frame = self._get_frame()
        if frame is None:
            return

        # Re-detect to get current bounding box
        results = self._detector.detect(frame)
        target = self._pick_target(results)

        if target is None:
            self.get_logger().warn('Target lost during approach')
            self._publish_zero_vel()
            self._transition_to(State.RETRY)
            return

        self._current_target = target
        bbox = target['bbox']

        # Visual servo control (Eq.24 + Eq.25)
        v, omega, info = self._servo.compute_control(bbox)

        # Publish velocity
        twist = Twist()
        twist.linear.x = v
        twist.angular.z = omega
        self._cmd_vel_pub.publish(twist)

        # Debug
        if self._elapsed() % 0.5 < 0.03:  # Log every ~0.5s
            self.get_logger().info(
                f'Servo: e_x={info["error_x"]:.0f}px '
                f'e_y={info["error_y"]:.0f}px '
                f'area={info["area"]:.0f}px² '
                f'v={v:.3f} ω={omega:.3f} '
                f'mode={info["control_mode"]}')

        # Check if aligned and close enough
        if self._servo.is_grasp_position(bbox):
            self._publish_zero_vel()
            self.get_logger().info('Grasp position reached!')
            self._transition_to(State.ALIGNING)

    def _handle_aligning(self):
        """
        ALIGNING: fine alignment before triggering grasp.
        Wait for chassis to fully settle.
        """
        # Brief settling period
        if self._elapsed() < 1.0:
            self._publish_zero_vel()
            return

        # Confirm alignment
        frame = self._get_frame()
        if frame is not None:
            results = self._detector.detect(frame)
            target = self._pick_target(results)
            if target and self._servo.is_grasp_position(target['bbox']):
                self.get_logger().info('Alignment confirmed — triggering grasp')
                self._transition_to(State.GRASPING)
            else:
                # Lost alignment — go back to approach
                self.get_logger().warn('Alignment lost — re-approaching')
                self._transition_to(State.APPROACHING)
        else:
            self._transition_to(State.GRASPING)

    def _handle_grasping(self):
        """
        GRASPING: trigger arm grasp sequence.

        Corresponds to document section 2.3.2.6:
          盘对齐后触发 trigger_grasp 逻辑。
        """
        self._publish_zero_vel()

        # Send grasp command to arm
        arm_cmd = String()
        arm_cmd.data = 'grasp'
        self._arm_cmd_pub.publish(arm_cmd)
        self.get_logger().info('Triggering grasp sequence...')
        self._publish_status('GRASPING')

        # In the same process, run grasp directly
        try:
            self._arm.trigger_grasp()
            self.get_logger().info('Grasp completed successfully!')
            self._publish_status('GRASP_DONE')
        except Exception as e:
            self.get_logger().error(f'Grasp failed: {e}')
            self._publish_status('GRASP_FAILED')
            self._transition_to(State.RETRY)
            return

        self._transition_to(State.COLLECTED)

    def _handle_collected(self):
        """COLLECTED: garbage collected, reset for next task."""
        self.get_logger().info('Garbage collected successfully!')
        self._publish_status('COLLECTED')
        self._reset_state()
        self._transition_to(State.IDLE)

    def _handle_retry(self):
        """RETRY: retry detection or abort."""
        self._retry_count += 1
        if self._retry_count >= self._max_retry:
            self.get_logger().error(f'Max retries ({self._max_retry}) reached — aborting')
            self._publish_status(f'ABORT:MAX_RETRY')
            self._transition_to(State.ABORT)
            return

        self.get_logger().info(f'Retry {self._retry_count}/{self._max_retry}')
        self._publish_status(f'RETRY:{self._retry_count}')
        self._servo.reset()
        self._transition_to(State.DETECTING)

    def _handle_abort(self):
        """ABORT: stop all motion and wait."""
        self._publish_zero_vel()
        self._arm.emergency_stow()
        self._publish_status('ABORTED')
        self.get_logger().warn('Task aborted — waiting for reset')
        # Stay in ABORT until externally reset

    # ── Helpers ──────────────────────────────────────────────────

    def _get_frame(self):
        """Get latest camera frame (thread-safe)."""
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def _pick_target(self, results):
        """Pick the best garbage target from detection results."""
        if not results:
            return None
        # Prefer same class as current target for consistency
        if self._current_target:
            same_class = [r for r in results
                          if r['class_id'] == self._current_target['class_id']]
            if same_class:
                return max(same_class, key=lambda r: r['confidence'])
        return max(results, key=lambda r: r['confidence'])

    def _reset_state(self):
        """Reset internal state for next task."""
        self._retry_count = 0
        self._current_target = None
        self._servo.reset()

    # ── Public API ───────────────────────────────────────────────

    def start_collection(self):
        """Start the garbage collection task."""
        if self._state not in (State.IDLE, State.COLLECTED):
            self.get_logger().warn(f'Cannot start — busy in state {self._state}')
            return False
        self._reset_state()
        self.get_logger().info('Starting garbage collection task')
        self._publish_status('TASK_START')
        self._transition_to(State.DETECTING)
        return True

    def abort_task(self):
        """Abort the current task."""
        if self._state == State.IDLE:
            return
        self.get_logger().warn('Aborting task')
        self._publish_zero_vel()
        self._arm.emergency_stow()
        self._transition_to(State.ABORT)

    def cleanup(self):
        """Clean up resources."""
        self._publish_zero_vel()
        self._detector.cleanup()
        self._arm.cleanup()


def main(args=None):
    """Entry point."""
    rclpy.init(args=args)
    node = GarbageCollectionNode()

    # Auto-start collection for demo (in production, trigger via service/topic)
    start_timer = node.create_timer(2.0, lambda: node.start_collection())

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutting down')
    finally:
        start_timer.cancel()
        node.cleanup()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
