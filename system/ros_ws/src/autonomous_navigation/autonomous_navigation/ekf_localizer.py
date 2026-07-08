"""
EKF Localizer — Extended Kalman Filter for RTK + IMU Fusion
=============================================================
Implements the EKF state estimation from document section 2.3.2.1.

  Eq.1 — State equation: x_k = f(x_{k-1}, u_k) + w_k
  Eq.2 — Observation equation: z_k = h(x_k) + v_k

State vector:  [x, y, yaw, vx, vy, omega]
Observations:  GPS (x, y) + IMU (yaw)
"""

import numpy as np


class EKFLocalizer:
    """
    Extended Kalman Filter for fusing RTK GPS position and IMU yaw.

    State:  x = [pos_x, pos_y, yaw, vel_x, vel_y, omega]
    Input:  u = [vx_cmd, vy_cmd, omega_cmd]
    Observation: z = [gps_x, gps_y, imu_yaw]
    """

    def __init__(self, config: dict):
        # State dimension
        self._dim_x = 6  # [x, y, yaw, vx, vy, omega]

        # Process noise covariance Q
        process_noise = config.get('ekf_process_noise', [0.1, 0.1, 0.05, 0.5, 0.5, 0.3])
        self._Q = np.diag(process_noise)

        # Measurement noise covariance R
        gps_noise = config.get('ekf_measurement_noise_gps', [1.0, 1.0])
        imu_noise = config.get('ekf_measurement_noise_imu', 0.3)
        self._R_gps = np.diag([gps_noise[0], gps_noise[1]])
        self._R_imu = np.diag([imu_noise])

        # Initial covariance P
        init_cov = config.get('ekf_initial_covariance', [0.5, 0.5, 0.1, 1.0, 1.0, 0.5])
        self._P = np.diag(init_cov)

        # State vector
        self._x = np.zeros(self._dim_x)

        # Timestamp
        self._last_time = None
        self._has_estimate = False

    def predict(self, vx_cmd: float, vy_cmd: float, omega_cmd: float, dt: float):
        """
        EKF Prediction step (Eq.1).

        State transition:
          x' = x + (vx*cos(yaw) - vy*sin(yaw)) * dt
          y' = y + (vx*sin(yaw) + vy*cos(yaw)) * dt
          yaw' = yaw + omega * dt
          vx', vy', omega' unchanged (velocity random walk)

        Args:
            vx_cmd: commanded forward velocity (m/s)
            vy_cmd: commanded lateral velocity (m/s)
            omega_cmd: commanded angular velocity (rad/s)
            dt: time step (seconds)
        """
        if dt <= 0:
            return

        x, y, yaw, vx, vy, omega = self._x

        # === Eq.1: State transition ===
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)

        # Predicted state
        x_pred = x + (vx * cos_yaw - vy * sin_yaw) * dt
        y_pred = y + (vx * sin_yaw + vy * cos_yaw) * dt
        yaw_pred = yaw + omega * dt
        # Normalize yaw
        yaw_pred = np.arctan2(np.sin(yaw_pred), np.cos(yaw_pred))

        self._x = np.array([x_pred, y_pred, yaw_pred, vx, vy, omega])

        # Jacobian of state transition F
        F = np.eye(self._dim_x)
        F[0, 2] = (-vx * sin_yaw - vy * cos_yaw) * dt   # dx/dyaw
        F[0, 3] = cos_yaw * dt                            # dx/dvx
        F[0, 4] = -sin_yaw * dt                           # dx/dvy
        F[1, 2] = (vx * cos_yaw - vy * sin_yaw) * dt     # dy/dyaw
        F[1, 3] = sin_yaw * dt                            # dy/dvx
        F[1, 4] = cos_yaw * dt                            # dy/dvy
        F[2, 5] = dt                                      # dyaw/domega

        # Process noise Jacobian (simplified: input noise)
        G = np.eye(self._dim_x) * dt

        # Covariance prediction
        self._P = F @ self._P @ F.T + G @ self._Q @ G.T
        self._has_estimate = True

    def update_gps(self, gps_x: float, gps_y: float):
        """
        EKF Update step with GPS observation (x, y from RTK).

        Args:
            gps_x: GPS x position in local frame (meters)
            gps_y: GPS y position in local frame (meters)
        """
        if not self._has_estimate:
            self._x[0] = gps_x
            self._x[1] = gps_y
            self._has_estimate = True
            return

        z = np.array([gps_x, gps_y])

        # Measurement function H: [x, y] from state
        H = np.zeros((2, self._dim_x))
        H[0, 0] = 1.0   # x
        H[1, 1] = 1.0   # y

        # Innovation (residual)
        y_innov = z - H @ self._x

        # Innovation covariance
        S = H @ self._P @ H.T + self._R_gps

        # Kalman gain
        K = self._P @ H.T @ np.linalg.inv(S)

        # State update
        self._x = self._x + K @ y_innov

        # Covariance update
        I_KH = np.eye(self._dim_x) - K @ H
        self._P = I_KH @ self._P @ I_KH.T + K @ self._R_gps @ K.T

    def update_imu(self, imu_yaw: float):
        """
        EKF Update step with IMU yaw observation.

        Args:
            imu_yaw: yaw angle from IMU (radians, normalized)
        """
        if not self._has_estimate:
            self._x[2] = imu_yaw
            self._has_estimate = True
            return

        z = np.array([imu_yaw])

        # Measurement function H: yaw from state
        H = np.zeros((1, self._dim_x))
        H[0, 2] = 1.0   # yaw

        # Innovation — handle yaw wrap-around
        y_innov = z - H @ self._x
        y_innov[0] = np.arctan2(np.sin(y_innov[0]), np.cos(y_innov[0]))

        # Innovation covariance
        S = H @ self._P @ H.T + self._R_imu

        # Kalman gain
        K = self._P @ H.T / S[0, 0]

        # State update
        self._x = self._x + K.flatten() * y_innov[0]

        # Normalize yaw
        self._x[2] = np.arctan2(np.sin(self._x[2]), np.cos(self._x[2]))

        # Covariance update
        I_KH = np.eye(self._dim_x) - K @ H
        self._P = I_KH @ self._P @ I_KH.T + K @ self._R_imu @ K.T

    def get_state(self) -> dict:
        """Get current EKF state estimate."""
        return {
            'x': float(self._x[0]),
            'y': float(self._x[1]),
            'yaw': float(self._x[2]),
            'vx': float(self._x[3]),
            'vy': float(self._x[4]),
            'omega': float(self._x[5]),
            'covariance': self._P.copy(),
            'has_estimate': self._has_estimate,
        }

    def reset(self):
        """Reset filter state."""
        self._x = np.zeros(self._dim_x)
        self._P = np.eye(self._dim_x) * 0.1
        self._has_estimate = False
