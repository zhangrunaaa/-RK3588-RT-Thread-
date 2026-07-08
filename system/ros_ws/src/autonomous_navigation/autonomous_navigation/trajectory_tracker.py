"""
Trajectory Tracker — PD Trajectory Tracking Controller
=======================================================
Implements the trajectory tracking PD controller from document section 2.3.2.1.

  Eq.4 — PD controller:
    v = Kp * error + Kd * d(error)/dt

  The system computes lateral error and heading error in real-time,
  then uses PD controllers to calculate linear and angular velocity commands.
"""

import numpy as np
from typing import Tuple


class TrajectoryTracker:
    """
    PD trajectory tracking controller for outdoor navigation.

    Computes:
      - Lateral error: perpendicular distance from robot to path
      - Heading error: angle between robot heading and path tangent
    Then applies PD control (Eq.4) to compute velocity commands.
    """

    def __init__(self, config: dict):
        # PD gains for lateral control
        self._kp_lateral = config.get('kp_lateral', 1.2)
        self._kd_lateral = config.get('kd_lateral', 0.3)

        # PD gains for heading control
        self._kp_heading = config.get('kp_heading', 1.5)
        self._kd_heading = config.get('kd_heading', 0.4)

        # Velocity limits
        self._max_linear_x = config.get('max_linear_x', 1.0)
        self._max_angular_z = config.get('max_angular_z', 0.8)
        self._min_linear_x = config.get('min_linear_x', 0.1)

        # Goal tolerances
        self._goal_radius = config.get('goal_radius', 2.0)
        self._goal_yaw_tolerance = config.get('goal_yaw_tolerance', 0.3)

        # Previous errors for derivative computation
        self._prev_lateral_error = 0.0
        self._prev_heading_error = 0.0
        self._prev_time = None

        # Path state
        self._path = None       # (N, 2) array of (x, y) waypoints
        self._path_length = 0
        self._target_idx = 0    # Current target waypoint index
        self._last_idx = 0      # Last closest point index (for lookahead)

    def set_path(self, path: np.ndarray):
        """Set the reference path to track."""
        self._path = path
        self._path_length = len(path) if path is not None else 0
        self._target_idx = 0
        self._last_idx = 0
        self._prev_lateral_error = 0.0
        self._prev_heading_error = 0.0

    def _find_target_point(self, x: float, y: float, lookahead: float = 2.0) -> Tuple[int, np.ndarray]:
        """
        Find the target point on the path using lookahead distance.

        Args:
            x, y: current robot position
            lookahead: lookahead distance in meters

        Returns:
            (target_idx, target_point)
        """
        if self._path is None or self._path_length == 0:
            return 0, np.array([x, y])

        # Find closest point on path
        dists = np.sqrt((self._path[:, 0] - x) ** 2 + (self._path[:, 1] - y) ** 2)

        # Start search from last known closest index
        search_start = max(0, self._last_idx)
        search_end = min(self._path_length, search_start + 50)
        closest_idx = search_start + np.argmin(dists[search_start:search_end])
        self._last_idx = closest_idx

        # Look ahead from closest point
        accumulated = 0.0
        target_idx = closest_idx

        for i in range(closest_idx, self._path_length - 1):
            seg_dist = np.sqrt(
                (self._path[i + 1, 0] - self._path[i, 0]) ** 2 +
                (self._path[i + 1, 1] - self._path[i, 1]) ** 2
            )
            accumulated += seg_dist
            if accumulated >= lookahead:
                target_idx = i + 1
                break
            target_idx = i + 1

        self._target_idx = target_idx
        return target_idx, self._path[target_idx]

    def compute_control(self, x: float, y: float, yaw: float,
                        dt: float) -> Tuple[float, float, dict]:
        """
        Compute velocity commands using PD control (Eq.4).

        Args:
            x, y: current robot position (local frame, meters)
            yaw: current robot heading (radians)
            dt: time step (seconds)

        Returns:
            (linear_x, angular_z, info_dict)
        """
        if self._path is None or self._path_length == 0:
            return (0.0, 0.0, {'status': 'no_path'})

        # Step 1: Find the nearest path segment
        dists = np.sqrt((self._path[:, 0] - x) ** 2 + (self._path[:, 1] - y) ** 2)
        nearest_idx = np.argmin(dists)
        nearest_pt = self._path[nearest_idx]

        # Step 2: Compute lateral error (perpendicular distance)
        if nearest_idx < self._path_length - 1:
            # Use next point on path to determine direction
            next_pt = self._path[min(nearest_idx + 1, self._path_length - 1)]
            seg_vec = next_pt - nearest_pt
            seg_len = np.linalg.norm(seg_vec)
            if seg_len > 0.001:
                # Signed lateral error: cross product of (robot→nearest) with segment
                robot_vec = np.array([x, y]) - nearest_pt
                lateral_error = np.cross(seg_vec / seg_len, robot_vec)
            else:
                lateral_error = dists[nearest_idx]
        else:
            lateral_error = dists[nearest_idx]

        # Step 3: Find target point with lookahead
        target_idx, target_pt = self._find_target_point(x, y, lookahead=2.0)

        # Step 4: Compute heading error
        path_direction = np.arctan2(
            target_pt[1] - y,
            target_pt[0] - x,
        )
        heading_error = np.arctan2(
            np.sin(path_direction - yaw),
            np.cos(path_direction - yaw),
        )

        # Step 5: PD control (Eq.4)
        if dt > 0.001:
            deriv_lateral = (lateral_error - self._prev_lateral_error) / dt
            deriv_heading = (heading_error - self._prev_heading_error) / dt
        else:
            deriv_lateral = 0.0
            deriv_heading = 0.0

        # Angular velocity from heading PD + lateral PD
        angular_z = (
            self._kp_heading * heading_error +
            self._kd_heading * deriv_heading +
            self._kp_lateral * lateral_error +
            self._kd_lateral * deriv_lateral
        )
        angular_z = np.clip(angular_z, -self._max_angular_z, self._max_angular_z)

        # Linear velocity: slow down on sharp turns and near goal
        distance_to_target = np.sqrt(
            (target_pt[0] - x) ** 2 + (target_pt[1] - y) ** 2
        )

        # Heading error weighting: slow down when turning
        heading_penalty = max(0.3, 1.0 - abs(heading_error) / (np.pi / 3))
        linear_x = self._max_linear_x * heading_penalty

        # Slow down near goal
        if nearest_idx > self._path_length - 5:
            linear_x = max(self._min_linear_x,
                           linear_x * distance_to_target / self._goal_radius)

        linear_x = max(self._min_linear_x, min(self._max_linear_x, linear_x))

        # Save errors for next derivative
        self._prev_lateral_error = lateral_error
        self._prev_heading_error = heading_error

        # Check if goal is reached
        goal_reached = self._check_goal_reached(x, y, yaw)

        return (linear_x, angular_z, {
            'lateral_error': float(lateral_error),
            'heading_error': float(heading_error),
            'deriv_lateral': float(deriv_lateral),
            'deriv_heading': float(deriv_heading),
            'nearest_idx': int(nearest_idx),
            'target_idx': int(target_idx),
            'distance_to_target': float(distance_to_target),
            'goal_reached': goal_reached,
            'path_progress': float(nearest_idx / max(1, self._path_length - 1)),
        })

    def _check_goal_reached(self, x: float, y: float, yaw: float) -> bool:
        """Check if robot has reached the final goal."""
        if self._path is None or self._path_length < 2:
            return False

        goal = self._path[-1]
        dist_to_goal = np.sqrt((goal[0] - x) ** 2 + (goal[1] - y) ** 2)
        return dist_to_goal <= self._goal_radius

    def get_remaining_path(self) -> np.ndarray:
        """Get the remaining path from current target."""
        if self._path is None:
            return np.array([])
        return self._path[max(0, self._target_idx - 1):]

    def reset(self):
        """Reset tracker state."""
        self._prev_lateral_error = 0.0
        self._prev_heading_error = 0.0
        self._target_idx = 0
        self._last_idx = 0
