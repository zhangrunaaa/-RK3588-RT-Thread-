"""
Coordinate Transformer — Evil Transform Algorithm
=================================================
Implements WGS-84 ↔ GCJ-02 coordinate conversion for Chinese region.

From document section 2.3.2.1:
  系统首先采用 Evil Transform 算法完成 WGS-84 坐标向 GCJ-02 坐标的转换，
  再结合高德地图 API 完成地图坐标映射，实现 RTK 定位数据与高德地图坐标系统一。

GCJ-02 (国测局坐标) is the coordinate system used by AMap (高德地图).
WGS-84 is the standard GPS coordinate system used by RTK receivers.
"""

import math

# Semi-major axis and eccentricity parameters
A = 6378245.0          # Semi-major axis (WGS-84 for China region)
EE = 0.00669342162296594323  # Eccentricity squared


def _transform_lat(x: float, y: float) -> float:
    """Latitude offset (China regional adjustment)."""
    ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320.0 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
    return ret


def _transform_lon(x: float, y: float) -> float:
    """Longitude offset (China regional adjustment)."""
    ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
    return ret


def _is_out_of_china(lat: float, lon: float) -> bool:
    """Check if coordinate is outside China region (no offset needed)."""
    return not (0.8293 <= lat <= 55.8271 and 72.004 <= lon <= 137.8347)


def wgs84_to_gcj02(lat: float, lon: float) -> tuple:
    """
    WGS-84 → GCJ-02 (Evil Transform).

    Converts raw GPS coordinates to China region encrypted coordinates
    required by AMap (高德地图).

    Args:
        lat: WGS-84 latitude in degrees
        lon: WGS-84 longitude in degrees

    Returns:
        (gcj_lat, gcj_lon) in degrees
    """
    if _is_out_of_china(lat, lon):
        return (lat, lon)

    dlat = _transform_lat(lon - 105.0, lat - 35.0)
    dlon = _transform_lon(lon - 105.0, lat - 35.0)

    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1.0 - EE * magic * magic
    sqrtmagic = math.sqrt(magic)

    dlat = (dlat * 180.0) / ((A * (1.0 - EE)) / (magic * sqrtmagic) * math.pi)
    dlon = (dlon * 180.0) / (A / sqrtmagic * math.cos(radlat) * math.pi)

    return (lat + dlat, lon + dlon)


def gcj02_to_wgs84(lat: float, lon: float) -> tuple:
    """
    GCJ-02 → WGS-84 (inverse Evil Transform).

    Converts AMap coordinates back to raw GPS coordinates.

    Args:
        lat: GCJ-02 latitude in degrees
        lon: GCJ-02 longitude in degrees

    Returns:
        (wgs_lat, wgs_lon) in degrees
    """
    if _is_out_of_china(lat, lon):
        return (lat, lon)

    dlat = _transform_lat(lon - 105.0, lat - 35.0)
    dlon = _transform_lon(lon - 105.0, lat - 35.0)

    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1.0 - EE * magic * magic
    sqrtmagic = math.sqrt(magic)

    dlat = (dlat * 180.0) / ((A * (1.0 - EE)) / (magic * sqrtmagic) * math.pi)
    dlon = (dlon * 180.0) / (A / sqrtmagic * math.cos(radlat) * math.pi)

    return (lat - dlat, lon - dlon)


def gcj02_to_amap_xy(lat: float, lon: float, origin_lat: float, origin_lon: float) -> tuple:
    """
    Convert GCJ-02 lat/lon to local Cartesian XY (meters) relative to origin.

    Used for mapping GPS coordinates to the robot's local navigation frame.

    Args:
        lat, lon: Target GCJ-02 coordinates
        origin_lat, origin_lon: Origin GCJ-02 coordinates

    Returns:
        (x, y) in meters (x=east, y=north)
    """
    R = 6371000.0  # Earth radius in meters

    dlat = math.radians(lat - origin_lat)
    dlon = math.radians(lon - origin_lon)

    mean_lat = math.radians((lat + origin_lat) / 2.0)

    x = dlon * R * math.cos(mean_lat)
    y = dlat * R

    return (x, y)


def amap_xy_to_gcj02(x: float, y: float, origin_lat: float, origin_lon: float) -> tuple:
    """
    Convert local Cartesian XY back to GCJ-02 lat/lon.

    Args:
        x, y: Local coordinates in meters
        origin_lat, origin_lon: Origin GCJ-02 coordinates

    Returns:
        (lat, lon) in degrees
    """
    R = 6371000.0

    mean_lat = math.radians(origin_lat)
    dlat = y / R
    dlon = x / (R * math.cos(mean_lat))

    lat = origin_lat + math.degrees(dlat)
    lon = origin_lon + math.degrees(dlon)

    return (lat, lon)


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Haversine formula for great-circle distance between two GPS points.

    Returns distance in meters.
    """
    R = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (math.sin(dphi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

    return R * c


def bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate initial bearing (azimuth) from point 1 to point 2.

    Returns bearing in radians, measured clockwise from true north.
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)

    y = math.sin(dlambda) * math.cos(phi2)
    x = (math.cos(phi1) * math.sin(phi2) -
         math.sin(phi1) * math.cos(phi2) * math.cos(dlambda))

    return math.atan2(y, x)
