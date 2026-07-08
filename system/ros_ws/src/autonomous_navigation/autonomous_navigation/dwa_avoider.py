"""
DWA Obstacle Avoider — Dynamic Window Approach
================================================
Implements the DWA obstacle avoidance algorithm from document section 2.3.2.2.

  Eq.5 — LiDAR scan data: S = {(r_i, θ_i) | i=1,2,...,N}
  Eq.6 — Point transformation to robot frame
  Eq.7 — Grid mapping
  Eq.8 — Circular inflation model
  Eq.9 — Omnidirectional kinematic trajectory prediction
  Eq.10 — Trajectory evaluation: J = α·obs + β·heading + γ·velocity + δ·lateral
"""

import numpy as np
import math
from typing import List, Tuple, Optional


class DWAAvoider:
    """
    Dynamic Window Approach obstacle avoidance.

    Pipeline:
      1. Perception (Eq.5, Eq.6) — convert laser scan to local obstacle map
      2. Local costmap (Eq.7, Eq.8) — grid mapping with inflation
      3. Trajectory prediction (Eq.9) — sample velocities, simulate trajectories
      4. Trajectory evaluation (Eq.10) — multi-objective weighted scoring
      5. Motion decision — normal / dynamic / emergency
    """

    def __init__(self, config: dict):
        # DWA sampling parameters
        self._vx_samples = config.get('dwa_vx_samples', 6)
        self._vy_samples = config.get('dwa_vy_samples', 5)
        self._vtheta_samples = config.get('dwa_vtheta_samples', 8)
        self._sim_time = config.get('dwa_sim_time', 1.5)
        self._sim_dt = config.get('dwa_sim_dt', 0.1)

        # Evaluation weights (Eq.10): J = α·obs + β·heading + γ·velocity + δ·lateral
        self._alpha = config.get('dwa_obstacle_weight', 1.0)    # obstacle cost
        self._beta = config.get('dwa_heading_weight', 0.8)      # heading cost
        self._gamma = config.get('dwa_velocity_weight', 0.3)    # velocity cost
        self._delta = config.get('dwa_lateral_weight', 0.1)     # lateral cost

        # Safety parameters
        self._safety_stop_distance = config.get('safety_stop_distance', 0.4)
        self._detection_range = config.get('dwa_detection_range', 3.0)
        self._robot_radius = config.get('robot_radius', 0.25)
        self._inflation_radius = config.get('inflation_radius', 0.35)

        # Velocity limits (from config or defaults)
        self._max_vel_x = config.get('max_linear_x', 1.0)
        self._min_vel_x = config.get('min_linear_x', -0.2)
        self._max_vel_y = config.get('max_linear_y', 0.3)
        self._min_vel_y = config.get('min_linear_y', -0.3)
        self._max_vel_theta = config.get('max_angular_z', 0.8)
        self._min_vel_theta = config.get('min_angular_z', -0.8)

        # Local costmap
        self._costmap_resolution = 0.05  # 5cm per cell
        self._costmap_size = 60          # 60 cells → 3m x 3m local map
        self._costmap = np.zeros((self._costmap_size, self._costmap_size))

        # Emergency state
        self._emergency_stop = False

    # ── Step 1: Perception (Eq.5, Eq.6) ──────────────────────────

    def update_from_scan(self, ranges: List[float], angle_min: float,
                         angle_increment: float):
        """
        Update local costmap from laser scan data.

        Eq.5: S = {(r_i, θ_i) | i=1,2,...,N}
        Eq.6: (x_i, y_i) = (r_i·cos(θ_i), r_i·sin(θ_i))
        """
        self._costmap.fill(0)
        center = self._costmap_size // 2

        for i, r in enumerate(ranges):
            if not math.isfinite(r) or r < 0.01 or r > self._detection_range:
                continue

            angle = angle_min + i * angle_increment

            # Eq.6: convert polar to robot frame
            lx = r * math.cos(angle)
            ly = r * math.sin(angle)

            # Convert to grid coordinates (Eq.7)
            mx = center + int(lx / self._costmap_resolution)
            my = center + int(ly / self._costmap_resolution)

            if 0 <= mx < self._costmap_size and 0 <= my < self._costmap_size:
                # Mark as obstacle
                self._set_obstacle(mx, my)

        # Apply inflation (Eq.8)
        self._inflate_costmap()

        # Check emergency
        self._emergency_stop = self._check_emergency(ranges, angle_min, angle_increment)

    def _set_obstacle(self, mx: int, my: int):
        """Set a grid cell as occupied."""
        self._costmap[my, mx] = 100

    def _inflate_costmap(self):
        """
        Eq.8 — Circular inflation model.

        Inflates obstacles by robot_radius + inflation_radius to create
        a safety buffer around obstacles.
        """
        inflation_cells = int(self._inflation_radius / self._costmap_resolution)
        if inflation_cells < 1:
            return

        # Find all obstacle cells
        obstacle_cells = np.argwhere(self._costmap >= 100)
        if len(obstacle_cells) == 0:
            return

        # Create distance transform and inflate
        for oy, ox in obstacle_cells:
            y0 = max(0, oy - inflation_cells)
            y1 = min(self._costmap_size, oy + inflation_cells + 1)
            x0 = max(0, ox - inflation_cells)
            x1 = min(self._costmap_size, ox + inflation_cells + 1)

            for y in range(y0, y1):
                for x in range(x0, x1):
                    dist = np.sqrt((y - oy) ** 2 + (x - ox) ** 2) * self._costmap_resolution
                    if dist <= self._inflation_radius:
                        # Cost decays with distance
                        cost = max(0, int(90 * (1.0 - dist / self._inflation_radius)))
                        self._costmap[y, x] = max(self._costmap[y, x], cost)

    def _check_emergency(self, ranges: List[float], angle_min: float,
                         angle_increment: float) -> bool:
        """
        Emergency check: stop if obstacle within safety distance in forward cone.
        """
        fov = math.radians(60)  # 60-degree forward cone
        for i, r in enumerate(ranges):
            if not math.isfinite(r) or r < 0.01:
                continue
            angle = angle_min + i * angle_increment
            if abs(angle) > fov / 2:
                continue
            if r <= self._safety_stop_distance:
                return True
        return False

    # ── Step 3: Trajectory Prediction (Eq.9) ─────────────────────

    def _kinematic_model(self, x: float, y: float, theta: float,
                         vx: float, vy: float, vtheta: float, dt: float) -> Tuple[float, float, float]:
        """
        Eq.9 — Omnidirectional kinematic model.

        Returns (x', y', theta') after dt seconds.
        """
        x_next = x + (vx * math.cos(theta) - vy * math.sin(theta)) * dt
        y_next = y + (vx * math.sin(theta) + vy * math.cos(theta)) * dt
        theta_next = theta + vtheta * dt
        return (x_next, y_next, theta_next)

    def _predict_trajectory(self, vx: float, vy: float, vtheta: float) -> np.ndarray:
        """
        Simulate a trajectory for a given velocity command (Eq.9).

        Returns (N, 3) array of (x, y, theta) over the simulation horizon.
        """
        steps = int(self._sim_time / self._sim_dt)
        traj = np.zeros((steps, 3))
        x, y, theta = 0.0, 0.0, 0.0

        for i in range(steps):
            x, y, theta = self._kinematic_model(x, y, theta, vx, vy, vtheta, self._sim_dt)
            traj[i] = [x, y, theta]

        return traj

    def _is_collision(self, traj: np.ndarray) -> bool:
        """Check if a trajectory collides with obstacles in the costmap."""
        center = self._costmap_size // 2
        radius_cells = int(self._robot_radius / self._costmap_resolution)

        for pt in traj:
            mx = center + int(pt[0] / self._costmap_resolution)
            my = center + int(pt[1] / self._costmap_resolution)

            # Check robot footprint (simplified: circle)
            for dy in range(-radius_cells, radius_cells + 1):
                for dx in range(-radius_cells, radius_cells + 1):
                    cy, cx = my + dy, mx + dx
                    if 0 <= cy < self._costmap_size and 0 <= cx < self._costmap_size:
                        if self._costmap[cy, cx] >= 90:  # High cost = collision
                            return True
        return False

    # ── Step 4: Trajectory Evaluation (Eq.10) ────────────────────

    def _evaluate_trajectory(self, traj: np.ndarray, vx: float, vy: float, vtheta: float,
                             ref_vx: float, ref_vtheta: float, goal_angle: float) -> float:
        """
        Eq.10 — Multi-objective weighted evaluation function.

        J = α·obs_cost + β·heading_cost + γ·velocity_cost + δ·lateral_cost
        """
        # Obstacle cost: max cost along trajectory
        obs_cost = 0.0
        center = self._costmap_size // 2
        for pt in traj:
            mx = center + int(pt[0] / self._costmap_resolution)
            my = center + int(pt[1] / self._costmap_resolution)
            if 0 <= my < self._costmap_size and 0 <= mx < self._costmap_size:
                obs_cost = max(obs_cost, self._costmap[my, mx] / 100.0)

        # Heading cost: angle to goal at end of trajectory
        end_x, end_y, end_theta = traj[-1]
        goal_angle_local = math.atan2(
            math.sin(goal_angle - end_theta),
            math.cos(goal_angle - end_theta),
        )
        heading_cost = abs(goal_angle_local) / math.pi

        # Velocity cost: deviation from reference
        velocity_cost = (abs(vx - ref_vx) + abs(vtheta - ref_vtheta)) / (
            self._max_vel_x + self._max_vel_theta
        )

        # Lateral cost: penalize lateral movement
        lateral_cost = abs(vy) / max(0.1, self._max_vel_y)

        # Eq.10: weighted sum
        J = (self._alpha * obs_cost +
             self._beta * heading_cost +
             self._gamma * velocity_cost +
             self._delta * lateral_cost)

        return J

    # ── Main API ─────────────────────────────────────────────────

    def compute_avoidance(self, ref_vx: float, ref_vy: float, ref_vtheta: float,
                          goal_angle: float) -> Tuple[float, float, float]:
        """
        Main DWA avoidance computation.

        Args:
            ref_vx: reference forward velocity
            ref_vy: reference lateral velocity
            ref_vtheta: reference angular velocity
            goal_angle: angle to goal in robot frame (radians)

        Returns:
            (best_vx, best_vy, best_vtheta) — optimal avoidance velocities
        """
        # Emergency: stop
        if self._emergency_stop:
            return (0.0, 0.0, 0.0)

        # Generate velocity samples
        vx_space = np.linspace(max(self._min_vel_x, -self._max_vel_x),
                                self._max_vel_x, self._vx_samples)
        vy_space = np.linspace(self._min_vel_y, self._max_vel_y, self._vy_samples)
        vt_space = np.linspace(self._min_vel_theta, self._max_vel_theta,
                                self._vtheta_samples)

        best_cost = float('inf')
        best_vel = (ref_vx, ref_vy, ref_vtheta)

        for vx in vx_space:
            for vy in vy_space:
                for vt in vt_space:
                    # Predict trajectory (Eq.9)
                    traj = self._predict_trajectory(vx, vy, vt)

                    # Collision check
                    if self._is_collision(traj):
                        continue

                    # Evaluate (Eq.10)
                    cost = self._evaluate_trajectory(
                        traj, vx, vy, vt, ref_vx, ref_vtheta, goal_angle)

                    if cost < best_cost:
                        best_cost = cost
                        best_vel = (vx, vy, vt)

        return best_vel

    @property
    def is_emergency(self) -> bool:
        """Whether emergency stop is active."""
        return self._emergency_stop

    def reset(self):
        """Reset DWA state."""
        self._emergency_stop = False
        self._costmap.fill(0)
