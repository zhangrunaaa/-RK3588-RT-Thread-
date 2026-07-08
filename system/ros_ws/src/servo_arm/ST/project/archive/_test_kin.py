#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
Arm Kinematics Engine - Analytical IK for 5-DOF STS3020 Arm
"""
import os, json, math

L1, L2, L3 = 10.6, 9.0, 17.5
BASE_H = 3.0

CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "servo_calibration.json")
with open(CALIB_PATH, encoding="utf-8") as f:
    CALIB = json.load(f)

SERVO_ZERO = {1: 145, 2: 128, 3: 933, 4: 3253, 5: 46, 6: 1750}
SERVO_DIR = {1: 1, 2: 1, 3: 1, 4: -1, 5: 1, 6: 1}
DEG_PER_STEP = 360.0 / 4096.0
SERVO_IDS = [1, 2, 3, 4, 5, 6]


def angle_to_servo(jid, angle_deg):
    pos = SERVO_ZERO[jid] + SERVO_DIR[jid] * angle_deg / DEG_PER_STEP
    pos = int(round(pos))
    return max(0, min(4095, pos))


def servo_to_angle(jid, servo_pos):
    return SERVO_DIR[jid] * (servo_pos - SERVO_ZERO[jid]) * DEG_PER_STEP


def clamp_servo(jid, servo_pos):
    cal = CALIB.get(str(jid), {})
    lo = cal.get("min", 0)
    hi = cal.get("max", 4095)
    return max(lo, min(hi, int(round(servo_pos))))


def fk(angles_deg):
    t1 = math.radians(angles_deg.get(1, 0))
    t2 = math.radians(angles_deg.get(2, 0))
    t3 = math.radians(angles_deg.get(3, 0))
    t4 = math.radians(angles_deg.get(4, 0))
    r = (L1*math.cos(t2) + L2*math.cos(t2+t3) + L3*math.cos(t2+t3+t4))
    z = BASE_H + L1*math.sin(t2) + L2*math.sin(t2+t3) + L3*math.sin(t2+t3+t4)
    return r*math.cos(t1), r*math.sin(t1), z


def get_angle_range(jid):
    """Get angle range from calibration data."""
    cal = CALIB.get(str(jid), {})
    min_s = cal.get("min", 0)
    max_s = cal.get("max", 4095)
    min_a = servo_to_angle(jid, min_s)
    max_a = servo_to_angle(jid, max_s)
    return min(min_a, max_a), max(min_a, max_a)


def angle_in_range(jid, angle_deg):
    lo, hi = get_angle_range(jid)
    return lo - 1 <= angle_deg <= hi + 1


def ik(target_x, target_y, target_z, wrist_angle_deg=0):
    t1 = math.atan2(target_y, target_x)
    r = math.sqrt(target_x**2 + target_y**2)
    phi = math.radians(wrist_angle_deg)

    r_w = r - L3 * math.cos(phi)
    z_w = target_z - L3 * math.sin(phi)

    d_sq = r_w**2 + (z_w - BASE_H)**2
    d = math.sqrt(d_sq)
    if d > L1 + L2 - 0.01 or d < abs(L1 - L2) + 0.01:
        return None

    cos_t3 = (d_sq - L1**2 - L2**2) / (2*L1*L2)
    cos_t3 = max(-1.0, min(1.0, cos_t3))

    # Try elbow-up first
    for sign in [1, -1]:
        t3 = sign * math.acos(cos_t3)
        t2 = math.atan2(z_w - BASE_H, r_w) - math.atan2(L2*math.sin(t3), L1 + L2*math.cos(t3))
        t4 = phi - t2 - t3

        angles_deg = {1: math.degrees(t1), 2: math.degrees(t2),
                      3: math.degrees(t3), 4: math.degrees(t4)}

        # Check joint limits
        if all(angle_in_range(jid, angles_deg[jid]) for jid in [1, 2, 3, 4]):
            break
    else:
        return None  # No configuration within limits

    # Clamp and compute actual angles
    servos = {}
    for jid in [1, 2, 3, 4]:
        sp = clamp_servo(jid, angle_to_servo(jid, angles_deg[jid]))
        a = servo_to_angle(jid, sp)
        servos[jid] = {"servo": sp, "angle": a, "raw_angle": angles_deg[jid]}

    fk_angles = {1: servos[1]["angle"], 2: servos[2]["angle"],
                 3: servos[3]["angle"], 4: servos[4]["angle"]}
    fx, fy, fz = fk(fk_angles)
    error = math.sqrt((fx-target_x)**2 + (fy-target_y)**2 + (fz-target_z)**2)

    return {"servos": servos, "fk_pos": (fx, fy, fz), "error_cm": error,
            "raw_angles": angles_deg}


def compute_arm_points(angles_deg):
    """Compute all joint 3D positions for visualization."""
    t1 = math.radians(angles_deg.get(1, 0))
    t2 = math.radians(angles_deg.get(2, 0))
    t3 = math.radians(angles_deg.get(3, 0))
    t4 = math.radians(angles_deg.get(4, 0))
    pts_plane = [
        ("ID1", 0, 0, 0),
        ("ID2", 0, 0, BASE_H),
        ("ID3", L1*math.cos(t2), 0, BASE_H + L1*math.sin(t2)),
    ]
    e2x = L1*math.cos(t2) + L2*math.cos(t2+t3)
    e2z = BASE_H + L1*math.sin(t2) + L2*math.sin(t2+t3)
    pts_plane.append(("ID4", e2x, 0, e2z))
    e3x = e2x + L3*math.cos(t2+t3+t4)
    e3z = e2z + L3*math.sin(t2+t3+t4)
    pts_plane.append(("ID6", e3x, 0, e3z))
    out = []
    for name, px, py, pz in pts_plane:
        x = px*math.cos(t1) - py*math.sin(t1)
        y = px*math.sin(t1) + py*math.cos(t1)
        out.append((name, x, y, pz))
    return out


def ik_search(target_x, target_y, target_z, wrist_angle_deg=None):
    if wrist_angle_deg is not None:
        return ik(target_x, target_y, target_z, wrist_angle_deg)
    for angle in [0, -30, 30, -60, 60, -90, 90, -120, 120, -150, 150, -180]:
        result = ik(target_x, target_y, target_z, angle)
        if result is not None:
            result["found_angle"] = angle
            return result
    return None
