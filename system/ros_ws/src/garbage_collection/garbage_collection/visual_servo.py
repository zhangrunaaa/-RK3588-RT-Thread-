"""
Visual Servo Controller
=======================
Implements the visual servo control algorithm from document section 2.3.2.6.

Two control laws:
  Eq.24 — PD heading control (angular velocity):
      omega = Kp_h * error_x + Kd_h * d(error_x)/dt

  Eq.25 — Incremental PID distance control (linear velocity):
      v = PID(error_y, error_area)

Dead-zone compensation: when |error_x| < dead_zone_x AND |error_y| < dead_zone_y,
output zero command to prevent end-point oscillation.
"""

import math
import numpy as np


class VisualServoController:
    """Visual servo controller with PD heading + PID distance."""

    def __init__(self, config: dict):
        # PD heading gains
        self.kp_heading = config.get('kp_heading', 0.008)
        self.kd_heading = config.get('kd_heading', 0.001)

        # PID distance gains
        self.kp_distance = config.get('kp_distance', 0.0005)
        self.ki_distance = config.get('ki_distance', 0.00001)
        self.kd_distance = config.get('kd_distance', 0.0001)

        # Dead zones
        self.dead_zone_x = config.get('dead_zone_x', 15)
        self.dead_zone_y = config.get('dead_zone_y', 10)
        self.dead_zone_area = config.get('dead_zone_area', 500)

        # Target area reference (pixels^2)
        self.target_area_ref = config.get('target_area_ref', 15000)
        self.approach_area_threshold = config.get('approach_area_threshold', 20000)

        # Velocity limits
        self.max_angular_z = config.get('max_angular_z', 0.5)
        self.max_linear_x = config.get('max_linear_x', 0.3)
        self.min_linear_x = config.get('min_linear_x', 0.02)

        # Frame center
        self.frame_width = config.get('frame_width', 640)
        self.frame_height = config.get('frame_height', 480)
        self.frame_cx = self.frame_width / 2.0
        self.frame_cy = self.frame_height / 2.0

        # State
        self._prev_error_x = 0.0
        self._prev_error_y = 0.0
        self._integral_y = 0.0
        self._prev_area = 0.0
        self._dt = 1.0 / config.get('control_rate', 30.0)
        # Clip dt to prevent division issues
        if self._dt <= 0:
            self._dt = 0.033

    def compute_pixel_error(self, bbox):
        """
        Compute pixel errors from bounding box.

        Args:
            bbox: (x1, y1, x2, y2) in pixel coordinates

        Returns:
            dict with:
              - error_x: horizontal offset from image center (px)
              - error_y: vertical offset from image center (px)
              - area: bounding box area (px^2)
              - normalized: whether target is within dead zone
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        area = (x2 - x1) * (y2 - y1)

        error_x = cx - self.frame_cx
        error_y = cy - self.frame_cy

        in_dead_zone = (
            abs(error_x) < self.dead_zone_x and
            abs(error_y) < self.dead_zone_y and
            abs(area - self.target_area_ref) < self.dead_zone_area
        )

        return {
            'error_x': error_x,
            'error_y': error_y,
            'area': area,
            'cx': cx,
            'cy': cy,
            'in_dead_zone': in_dead_zone,
            'aligned': in_dead_zone,
        }

    def compute_control(self, bbox, force_update=False):
        """
        Compute velocity commands from bounding box.

        Implements formula Eq.24 (PD heading) and Eq.25 (PID distance)
        from document section 2.3.2.6.

        Args:
            bbox: (x1, y1, x2, y2) in pixel coordinates

        Returns:
            (linear_x, angular_z, control_info)
        """
        err = self.compute_pixel_error(bbox)
        error_x = err['error_x']
        error_y = err['error_y']
        area = err['area']

        # Dead zone check — output zero to prevent oscillation
        if err['in_dead_zone'] and not force_update:
            self._prev_error_x = error_x
            self._prev_error_y = error_y
            self._prev_area = area
            return (0.0, 0.0, {
                **err,
                'omega': 0.0,
                'v': 0.0,
                'control_mode': 'dead_zone_stop',
            })

        # === Eq.24: PD heading control (angular.z) ===
        deriv_x = (error_x - self._prev_error_x) / self._dt
        omega = -(self.kp_heading * error_x + self.kd_heading * deriv_x)
        omega = np.clip(omega, -self.max_angular_z, self.max_angular_z)

        # === Eq.25: Incremental PID distance control (linear.x) ===
        # Use area error as distance proxy
        area_error = self.target_area_ref - area
        self._integral_y += area_error * self._dt
        # Anti-windup
        self._integral_y = np.clip(self._integral_y, -5000, 5000)

        deriv_y = (area_error - (self.target_area_ref - self._prev_area)) / self._dt
        v = (self.kp_distance * area_error +
             self.ki_distance * self._integral_y +
             self.kd_distance * deriv_y)
        v = np.clip(v, -self.max_linear_x, self.max_linear_x)

        # If area indicates we're close enough, slow down
        if area > self.approach_area_threshold:
            v = min(v, self.min_linear_x)

        # Save state
        self._prev_error_x = error_x
        self._prev_error_y = error_y
        self._prev_area = area

        return (v, omega, {
            **err,
            'omega': float(omega),
            'v': float(v),
            'control_mode': 'servo',
            'area_error': float(area_error),
            'integral_y': float(self._integral_y),
        })

    def is_grasp_position(self, bbox):
        """Check if robot is close enough to grasp (area >= threshold)."""
        err = self.compute_pixel_error(bbox)
        return err['area'] >= self.approach_area_threshold and err['aligned']

    def is_target_lost(self, bbox, frame_shape):
        """Check if target is out of frame or too small."""
        if bbox is None:
            return True
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        area = w * h
        frame_area = frame_shape[0] * frame_shape[1]
        return area < frame_area * 0.001  # Less than 0.1% of frame

    def reset(self):
        """Reset controller state."""
        self._prev_error_x = 0.0
        self._prev_error_y = 0.0
        self._integral_y = 0.0
        self._prev_area = 0.0
