"""
Robotic Arm Controller
======================
Servo-based robotic arm control for garbage gripping.

Corresponds to the arm scheduling stage in document section 2.3.2.6:
  在机械臂调度阶段，盘对齐后触发 trigger_grasp 逻辑。
  系统根据目标相对位置进行逆运动学解算，映射为舵机目标角度（式27）。
  通过机械臂舵机控制模块经总线协议驱动机械臂完成夹取与回收。

Also runs as a standalone ROS 2 node via `arm_controller` entry point.
"""

import math
import time
import threading


class ArmKinematics:
    """
    2-DOF planar inverse kinematics for a simple servo arm.

    Arm structure (from base to gripper):
      Link 1: base_servo → shoulder_servo (vertical rotation)
      Link 2: shoulder_servo → elbow_servo
      Link 3: elbow_servo → gripper
      Link 4: gripper (open/close)

    Angles follow Eq.27 mapping from document section 2.3.2.6:
      theta_1 = atan2(y, x)                    — base rotation
      theta_2 = inverse cosine law (shoulder)  — shoulder elevation
      theta_3 = inverse cosine law (elbow)     — elbow angle
      theta_4 = gripper (fixed during reach, close on grasp)
    """

    def __init__(self, link_lengths: list = None):
        # Link lengths in mm
        self.l1 = link_lengths[0] if link_lengths and len(link_lengths) > 0 else 50
        self.l2 = link_lengths[1] if link_lengths and len(link_lengths) > 1 else 80
        self.l3 = link_lengths[2] if link_lengths and len(link_lengths) > 2 else 100
        self.l4 = link_lengths[3] if link_lengths and len(link_lengths) > 3 else 60

    def inverse_kinematics(self, target_x, target_y, target_z):
        """
        Compute servo angles for given target position in arm base frame.

        Args:
            target_x: forward distance (mm)
            target_y: lateral offset (mm)
            target_z: height (mm)

        Returns:
            [theta_1, theta_2, theta_3, theta_4] in degrees, or None if unreachable
        """
        # theta_1: base rotation angle
        theta_1 = math.atan2(target_y, target_x)

        # Project onto the 2D plane (shoulder-elbow plane)
        r = math.sqrt(target_x ** 2 + target_y ** 2)
        z = target_z

        # Distance from shoulder to target in the plane
        d = math.sqrt(r ** 2 + (z - self.l1) ** 2)

        # Check reachability
        if d > self.l2 + self.l3 or d < abs(self.l2 - self.l3):
            return None  # Unreachable

        # theta_3: elbow angle (cosine law)
        cos_theta_3 = (self.l2 ** 2 + self.l3 ** 2 - d ** 2) / (2 * self.l2 * self.l3)
        cos_theta_3 = max(-1.0, min(1.0, cos_theta_3))
        theta_3 = math.acos(cos_theta_3)

        # theta_2: shoulder angle
        beta = math.atan2(r, z - self.l1)
        gamma = math.acos(
            (self.l2 ** 2 + d ** 2 - self.l3 ** 2) / (2 * self.l2 * d)
        ) if d > 0.001 else 0
        theta_2 = beta - gamma

        # theta_4: gripper angle (keep parallel to ground)
        theta_4 = -(theta_2 + theta_3)  # Keep gripper level

        return [
            math.degrees(theta_1),
            math.degrees(theta_2),
            math.degrees(theta_3),
            math.degrees(theta_4),
        ]

    def forward_kinematics(self, angles_deg):
        """
        Compute end-effector position from servo angles.

        Returns:
            (x, y, z) in mm
        """
        t1 = math.radians(angles_deg[0])
        t2 = math.radians(angles_deg[1])
        t3 = math.radians(angles_deg[2])

        x = (self.l2 * math.cos(t2) + self.l3 * math.cos(t2 + t3)) * math.cos(t1)
        y = (self.l2 * math.cos(t2) + self.l3 * math.cos(t2 + t3)) * math.sin(t1)
        z = self.l1 + self.l2 * math.sin(t2) + self.l3 * math.sin(t2 + t3)

        return (x, y, z)


class ArmController:
    """
    High-level arm controller with bus-protocol serial communication.

    Manages the full grasp sequence:
      1. Pre-grasp pose → 2. Approach → 3. Grasp → 4. Lift → 5. Collect
    """

    GRIPPER_OPEN = 0      # 0 degrees = open
    GRIPPER_CLOSE = 45    # 45 degrees = closed

    # Pre-defined poses [s1, s2, s3, s4] in degrees
    POSE_STOW = [90, 10, 20, 0]       # Stowed/rest position
    POSE_PRE_GRASP = [90, 45, 45, 0]  # Ready to approach
    POSE_LIFT = [90, 80, 10, 10]      # Lifted after grasp
    POSE_COLLECT = [90, 60, 30, 20]   # Deposit to bin

    def __init__(self, config: dict):
        self.port = config.get('arm_serial_port', '/dev/servo_arm')
        self.baudrate = config.get('arm_baudrate', 115200)
        self.servo_count = config.get('arm_servo_count', 4)
        self.grasp_duration = config.get('grasp_duration', 3.0)
        self.lift_height_angle = config.get('lift_height_angle', 90)
        self.collect_position_angle = config.get('collect_position_angle', 45)

        # Servo angle ranges [min, max]
        self.servo_ranges = [
            config.get(f'arm_servo_{i+1}_range', [0, 180])
            for i in range(self.servo_count)
        ]

        # Kinematics
        link_lengths = [
            config.get('arm_link_1', 50),
            config.get('arm_link_2', 80),
            config.get('arm_link_3', 100),
            config.get('arm_link_4', 60),
        ]
        self.kinematics = ArmKinematics(link_lengths)

        # Serial interface
        self._serial = None
        self._lock = threading.Lock()
        self._current_angles = list(self.POSE_STOW)

        self._connect_serial()

    def _connect_serial(self):
        """Connect to servo driver board via UART bus protocol."""
        try:
            import serial
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=0.1,
            )
            print(f'[Arm] Connected to servo bus: {self.port} @ {self.baudrate}')
        except Exception as e:
            print(f'[Arm] Serial connect failed ({e}), running in simulation mode')

    def _send_servo_command(self, servo_id: int, angle: float, speed: float = 100):
        """
        Send angle command to a single servo via UART bus protocol.

        Protocol: header(0xAA 0x55) + id + cmd(0x05) + angle_high + angle_low
                  + speed_high + speed_low + checksum
        """
        # Clamp to valid range
        if servo_id < len(self.servo_ranges):
            min_a, max_a = self.servo_ranges[servo_id]
            angle = max(min_a, min(max_a, angle))

        with self._lock:
            self._current_angles[servo_id] = angle

            if self._serial and self._serial.is_open:
                try:
                    angle_val = int(angle * 100)  # 0.01 degree resolution
                    speed_val = int(speed)

                    packet = bytearray([
                        0xAA, 0x55,           # Header
                        servo_id,              # Servo ID
                        0x05,                  # Command: angle write
                        (angle_val >> 8) & 0xFF,  # Angle high byte
                        angle_val & 0xFF,         # Angle low byte
                        (speed_val >> 8) & 0xFF,  # Speed high byte
                        speed_val & 0xFF,         # Speed low byte
                    ])
                    # Checksum: XOR of all bytes
                    checksum = 0
                    for b in packet:
                        checksum ^= b
                    packet.append(checksum)

                    self._serial.write(packet)
                except Exception as e:
                    print(f'[Arm] Send error (servo {servo_id}): {e}')

    def _send_all_servos(self, angles: list, speed: float = 100):
        """Send angles to all servos simultaneously."""
        for i, angle in enumerate(angles):
            self._send_servo_command(i, angle, speed)

    def _wait_for_move(self, duration: float):
        """Block while arm moves, checking for simulation mode."""
        time.sleep(duration)

    def move_to_pose(self, angles: list, speed: float = 100,
                     duration: float = 1.0):
        """Move arm to a target pose (angle list in degrees)."""
        self._send_all_servos(angles, speed)
        self._wait_for_move(duration)

    def move_to_ik(self, x: float, y: float, z: float, speed: float = 100):
        """
        Move end-effector to target position via inverse kinematics (Eq.27).

        Returns True if reachable, False otherwise.
        """
        angles = self.kinematics.inverse_kinematics(x, y, z)
        if angles is None:
            print(f'[Arm] Target ({x:.0f}, {y:.0f}, {z:.0f}) unreachable')
            return False

        print(f'[Arm] IK -> angles: [{angles[0]:.1f}, {angles[1]:.1f}, '
              f'{angles[2]:.1f}, {angles[3]:.1f}]')
        self.move_to_pose(angles, speed, duration=1.5)
        return True

    def trigger_grasp(self):
        """
        Execute full grasp sequence.

        Corresponds to document section 2.3.2.6 'trigger_grasp 逻辑':
          1. Pre-grasp pose
          2. Close gripper
          3. Lift
          4. Move to collection bin
          5. Release gripper
          6. Return to stow
        """
        print('[Arm] === Grasp sequence START ===')

        # Step 1: Pre-grasp pose
        print('[Arm] Step 1: Moving to pre-grasp pose')
        self.move_to_pose(self.POSE_PRE_GRASP, speed=80, duration=1.0)

        # Step 2: Close gripper
        print('[Arm] Step 2: Closing gripper')
        self._send_servo_command(3, self.GRIPPER_CLOSE, speed=50)
        self._wait_for_move(self.grasp_duration)

        # Step 3: Lift
        print('[Arm] Step 3: Lifting')
        self.move_to_pose(self.POSE_LIFT, speed=60, duration=1.5)

        # Step 4: Move to collection position
        print('[Arm] Step 4: Moving to collection position')
        self.move_to_pose(self.POSE_COLLECT, speed=60, duration=1.5)

        # Step 5: Release gripper
        print('[Arm] Step 5: Releasing')
        self._send_servo_command(3, self.GRIPPER_OPEN, speed=50)
        self._wait_for_move(1.0)

        # Step 6: Return to stow
        print('[Arm] Step 6: Returning to stow')
        self.move_to_pose(self.POSE_STOW, speed=80, duration=1.0)

        print('[Arm] === Grasp sequence DONE ===')

    def emergency_stow(self):
        """Emergency: immediately stow arm."""
        print('[Arm] EMERGENCY: stowing arm')
        self._send_all_servos(self.POSE_STOW, speed=200)
        self._wait_for_move(0.5)

    def get_current_angles(self):
        """Get current servo angles."""
        with self._lock:
            return list(self._current_angles)

    def cleanup(self):
        """Release serial port."""
        if self._serial and self._serial.is_open:
            try:
                self._serial.close()
            except Exception:
                pass


def main(args=None):
    """Standalone arm controller ROS 2 node."""
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    from geometry_msgs.msg import Point

    class ArmControllerNode(Node, ArmController):
        def __init__(self):
            Node.__init__(self, 'arm_controller')
            self.declare_parameter('arm_serial_port', '/dev/servo_arm')
            self.declare_parameter('arm_baudrate', 115200)
            self.declare_parameter('arm_servo_count', 4)

            config = {
                'arm_serial_port': self.get_parameter('arm_serial_port').value,
                'arm_baudrate': self.get_parameter('arm_baudrate').value,
                'arm_servo_count': self.get_parameter('arm_servo_count').value,
            }
            ArmController.__init__(self, config)

            self._cmd_sub = self.create_subscription(
                String, '/garbage_collection/arm_command', self._cmd_callback, 10)
            self._ik_sub = self.create_subscription(
                Point, '/garbage_collection/arm_ik_target', self._ik_callback, 10)
            self._status_pub = self.create_publisher(
                String, '/garbage_collection/arm_status', 10)

            self.get_logger().info('Arm controller node started')

        def _cmd_callback(self, msg):
            cmd = msg.data
            self.get_logger().info(f'Arm command: {cmd}')
            if cmd == 'grasp':
                self.trigger_grasp()
            elif cmd == 'stow':
                self.move_to_pose(self.POSE_STOW)
            elif cmd == 'pre_grasp':
                self.move_to_pose(self.POSE_PRE_GRASP)

        def _ik_callback(self, msg):
            self.move_to_ik(msg.x, msg.y, msg.z)

    rclpy.init(args=args)
    node = ArmControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.emergency_stow()
    finally:
        node.cleanup()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
