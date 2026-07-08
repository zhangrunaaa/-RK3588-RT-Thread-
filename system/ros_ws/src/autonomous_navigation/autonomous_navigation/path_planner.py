"""
Path Planner — Global Path Planning with AMap API + Bezier Smoothing
=====================================================================
Implements the global path planning stage from document section 2.3.2.1.

  调用高德地图路径规划 API 生成全局导航路径，并提取路径关键节点。
  随后采用关键点插值、最小二乘法及贝塞尔曲线对路径进行平滑处理。

  Eq.3 — Bezier curve: B(t) = Σ C(n,i) * (1-t)^(n-i) * t^i * P_i
"""

import math
import numpy as np
from typing import List, Tuple, Optional

try:
    import requests
except ImportError:
    requests = None


class BezierSmoother:
    """
    Bezier curve path smoother.

    Uses cubic Bezier curves for smooth interpolation between waypoints,
    reducing velocity jumps and trajectory jitter during turns.
    """

    @staticmethod
    def bezier_curve(points: np.ndarray, num_points: int = 50) -> np.ndarray:
        """
        Generate a Bezier curve through given control points.

        Uses de Casteljau's algorithm for numerical stability.

        Args:
            points: (N, 2) array of control points
            num_points: number of output points

        Returns:
            (num_points, 2) smoothed path
        """
        n = len(points) - 1
        if n < 1:
            return points
        if n == 1:
            # Linear interpolation
            t = np.linspace(0, 1, num_points).reshape(-1, 1)
            return points[0] + t * (points[1] - points[0])

        t = np.linspace(0, 1, num_points)
        curve = np.zeros((num_points, 2))

        for i, ti in enumerate(t):
            # De Casteljau recursion
            pts = points.copy().astype(float)
            for r in range(1, n + 1):
                pts[:n - r + 1] = (1 - ti) * pts[:n - r + 1] + ti * pts[1:n - r + 2]
            curve[i] = pts[0]

        return curve

    @staticmethod
    def smooth_path(waypoints: np.ndarray, method: str = 'bezier',
                    num_points: int = 100) -> np.ndarray:
        """
        Smooth a path using the specified method.

        Args:
            waypoints: (N, 2) array of waypoints (x, y in meters)
            method: 'bezier' or 'least_squares'
            num_points: number of output points

        Returns:
            (num_points, 2) smoothed path
        """
        if len(waypoints) < 2:
            return waypoints

        if method == 'bezier':
            return BezierSmoother.bezier_curve(waypoints, num_points)

        elif method == 'least_squares':
            return BezierSmoother._least_squares_smooth(waypoints, num_points)

        return waypoints

    @staticmethod
    def _least_squares_smooth(waypoints: np.ndarray, num_points: int) -> np.ndarray:
        """Least squares polynomial fit smoothing."""
        t = np.linspace(0, 1, len(waypoints))
        t_out = np.linspace(0, 1, num_points)

        # Fit 3rd degree polynomial for x and y separately
        px = np.polyfit(t, waypoints[:, 0], 3)
        py = np.polyfit(t, waypoints[:, 1], 3)

        x_smooth = np.polyval(px, t_out)
        y_smooth = np.polyval(py, t_out)

        return np.column_stack([x_smooth, y_smooth])


class AMapPlanner:
    """
    Global path planner using AMap (高德地图) Walking Direction API.

    From document section 2.3.2.1:
      调用高德地图路径规划 API 生成全局导航路径，并提取路径关键节点。
    """

    def __init__(self, api_key: str = '',
                 api_url: str = 'https://restapi.amap.com/v3/direction/walking'):
        self._api_key = api_key
        self._api_url = api_url

    def set_api_key(self, api_key: str):
        """Set AMap API key."""
        self._api_key = api_key

    def plan_route(self, origin_lat: float, origin_lon: float,
                   dest_lat: float, dest_lon: float) -> Optional[List[tuple]]:
        """
        Plan a walking route via AMap API.

        Args:
            origin_lat, origin_lon: Start GCJ-02 coordinates
            dest_lat, dest_lon: Destination GCJ-02 coordinates

        Returns:
            List of (lat, lon) waypoints, or None on failure
        """
        if not self._api_key or requests is None:
            return self._fallback_route(origin_lat, origin_lon, dest_lat, dest_lon)

        try:
            params = {
                'key': self._api_key,
                'origin': f'{origin_lon},{origin_lat}',
                'destination': f'{dest_lon},{dest_lat}',
                'output': 'json',
            }
            resp = requests.get(self._api_url, params=params, timeout=10)
            data = resp.json()

            if data.get('status') != '1':
                print(f'[AMap] API error: {data.get("info", "unknown")}')
                return self._fallback_route(origin_lat, origin_lon, dest_lat, dest_lon)

            # Extract waypoints from route steps
            waypoints = [(origin_lat, origin_lon)]
            route = data['route']['paths'][0]['steps']
            for step in route:
                polyline = step['polyline'].split(';')
                for point in polyline:
                    lon_str, lat_str = point.split(',')
                    waypoints.append((float(lat_str), float(lon_str)))

            return waypoints

        except Exception as e:
            print(f'[AMap] Request failed: {e}')
            return self._fallback_route(origin_lat, origin_lon, dest_lat, dest_lon)

    def _fallback_route(self, lat1: float, lon1: float,
                        lat2: float, lon2: float) -> List[tuple]:
        """
        Fallback: straight-line interpolation with intermediate points.
        Used when AMap API is unavailable.
        """
        steps = 10
        waypoints = []
        for i in range(steps + 1):
            t = i / steps
            lat = lat1 + (lat2 - lat1) * t
            lon = lon1 + (lon2 - lon1) * t
            waypoints.append((lat, lon))
        return waypoints


class PathPlanner:
    """
    High-level path planner combining AMap API, interpolation, and smoothing.

    Pipeline:
      AMap API → waypoint extraction → interpolation → Bezier smoothing
    """

    def __init__(self, config: dict):
        self._amap = AMapPlanner(
            api_key=config.get('amap_api_key', ''),
            api_url=config.get('amap_api_url',
                               'https://restapi.amap.com/v3/direction/walking'),
        )
        self._smoother = BezierSmoother()
        self._smooth_method = config.get('path_smooth_method', 'bezier')
        self._interp_dist = config.get('path_interpolation_distance', 2.0)
        self._origin_lat = 0.0
        self._origin_lon = 0.0

    def set_origin(self, origin_lat: float, origin_lon: float):
        """Set local coordinate origin (lat/lon of robot start position)."""
        self._origin_lat = origin_lat
        self._origin_lon = origin_lon

    def plan_path(self, start_lat: float, start_lon: float,
                  goal_lat: float, goal_lon: float) -> Optional[np.ndarray]:
        """
        Plan a complete global path.

        Args:
            start_lat, start_lon: Start GPS coordinates (GCJ-02)
            goal_lat, goal_lon: Goal GPS coordinates (GCJ-02)

        Returns:
            (N, 2) array of (x, y) waypoints in local Cartesian frame,
            or None if planning fails.
        """
        # Step 1: Get AMap route waypoints
        route_wp = self._amap.plan_route(start_lat, start_lon, goal_lat, goal_lon)
        if not route_wp or len(route_wp) < 2:
            return None

        # Step 2: Convert to local Cartesian coordinates
        from .coordinate_transformer import gcj02_to_amap_xy

        local_wp = []
        for lat, lon in route_wp:
            x, y = gcj02_to_amap_xy(lat, lon, self._origin_lat, self._origin_lon)
            local_wp.append([x, y])

        local_wp = np.array(local_wp)

        # Step 3: Interpolate to ensure even spacing
        local_wp = self._interpolate_path(local_wp)

        # Step 4: Smooth with Bezier curve
        if len(local_wp) > 3:
            local_wp = self._smoother.smooth_path(
                local_wp, method=self._smooth_method)

        return local_wp

    def _interpolate_path(self, waypoints: np.ndarray) -> np.ndarray:
        """Interpolate waypoints to ensure ~even spacing."""
        if len(waypoints) < 2:
            return waypoints

        # Compute cumulative arc length
        diffs = np.diff(waypoints, axis=0)
        seg_lengths = np.sqrt((diffs ** 2).sum(axis=1))
        cum_lengths = np.concatenate([[0], np.cumsum(seg_lengths)])
        total_length = cum_lengths[-1]

        if total_length < self._interp_dist:
            return waypoints

        num_points = max(2, int(total_length / self._interp_dist))
        t_uniform = np.linspace(0, total_length, num_points)

        # Interpolate x and y separately
        x_interp = np.interp(t_uniform, cum_lengths, waypoints[:, 0])
        y_interp = np.interp(t_uniform, cum_lengths, waypoints[:, 1])

        return np.column_stack([x_interp, y_interp])
