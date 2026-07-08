#!/usr/bin/env python
# -*- encoding: utf-8 -*-
import sys, os, time, math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _keypress import kbhit, getch
from arm_kinematics import *

import matplotlib
# Fix Qt platform plugin path for 3D display
import importlib.util as _ilu
_spec = _ilu.find_spec("PyQt5")
if _spec and _spec.origin:
    _pp = os.path.join(os.path.dirname(_spec.origin), "Qt5", "plugins", "platforms")
    if os.path.isdir(_pp):
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = _pp
matplotlib.use("Qt5Agg")

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# ============================================================
#  Real arm SDK
# ============================================================
SDK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "STServo_Python", "stservo-env")
if SDK_PATH not in sys.path:
    sys.path.append(SDK_PATH)

DEVICENAME = "/dev/ttyUSB1"
BAUDRATE = 1000000
MOVE_SPEED = 500
MOVE_ACC = 40

# ============================================================
#  Calibration (from manual measurement 2026-05-23)
# ============================================================
#  Side view: clockwise rotation
#  ID2, ID4: encoder increases -> DIR=+1
#  ID3:      encoder decreases -> DIR=-1
#  ID1: clockwise=encoder_increase -> DIR=+1
#  ID2: clockwise=encoder_increase -> DIR=+1
#  ID3: clockwise=encoder_decrease -> DIR=-1
#  ID4: clockwise=encoder_increase -> DIR=+1
#  ID6: open=encoder_increase -> DIR=+1
CAL_SERVO_DIR = {1: 1, 2: 1, 3: -1, 4: 1, 5: 1, 6: 1}
CAL_SERVO_FLIP = {1: 1, 2: 1, 3: -1, 4: 1, 5: 1, 6: 1}
CAL_DISP_OFFSET = {1: 0, 2: -90, 3: 0, 4: 0, 5: 0, 6: 0}
CAL_ZERO = {1: 3067, 2: 1008, 3: 2050, 4: 2047, 5: 4049, 6: 1750}

STALL_LOAD = 700     # [fixed]
STALL_MS = 500       # [fixed]

# Home positions (servo space) — matches config.json home_positions
HOME_SERVOS = {1: 3067, 2: 3053, 3: 3073, 4: 1024, 5: 0, 6: 1447}

arm_pkt = None
arm_ph = None
REAL_ARM = False

# [fixed]
current_angles = {1: 0.0, 2: 90.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0}
target_pos = None
ik_result = None

JOINT_COLORS = {"ID1":"#e74c3c","ID2":"#e67e22","ID3":"#f1c40f",
                "ID4":"#2ecc71","ID5":"#3498db","ID6":"#9b59b6"}
JOINT_DESCS = {"ID1":"Base","ID2":"Shoulder","ID3":"Elbow",
               "ID4":"Wrist","ID5":"Claw Rot","ID6":"Claw"}


# ============================================================
#  Real arm control
# ============================================================

def _angle_to_servo(jid, angle_deg):
    """Use calibration parameters directly."""
    DEG_PER_STEP = 360.0 / 4096.0
    pos = CAL_ZERO[jid] + CAL_SERVO_DIR[jid] * angle_deg / DEG_PER_STEP
    return max(0, min(4095, int(round(pos))))

def _servo_to_angle(jid, servo_pos):
    """Use calibration parameters directly."""
    DEG_PER_STEP = 360.0 / 4096.0
    return CAL_SERVO_DIR[jid] * (servo_pos - CAL_ZERO[jid]) * DEG_PER_STEP

def _display_angle(jid, angle_deg):
    """Display angle = flip sign + offset (so ID2 shows 0 at straight up)."""
    return CAL_SERVO_FLIP.get(jid, 1) * angle_deg + CAL_DISP_OFFSET.get(jid, 0)


def auto_home(pkt):
    """Move all servos to straight-up position slowly."""
    home_servos = HOME_SERVOS
    print("  Auto-homing to straight-up...")
    # First torque on
    for sid in [1,2,3,4,5,6]:
        pkt.write1ByteTxRx(sid, 40, 1)
        time.sleep(0.02)
    time.sleep(0.1)
    # Send slowly
    for sid in sorted(home_servos.keys()):
        target = home_servos[sid]
        # ID5: temporarily switch to single-turn mode in SRAM to avoid multi-turn wrap
        if sid == 5:
            pkt.write1ByteTxRx(sid, 33, 0)
            time.sleep(0.02)
        pkt.WritePosEx(sid, target, 200, 20)
        time.sleep(0.05)
    # Wait for completion
    max_wait = 50
    for _ in range(max_wait):
        all_done = True
        for sid in sorted(home_servos.keys()):
            moving, res, _ = pkt.ReadMoving(sid)
            if res == 0 and moving == 1:
                all_done = False
                break
        if all_done:
            break
        time.sleep(0.1)
    # Read final positions
    angles = {}
    for sid in [1,2,3,4]:
        pos, _, res, _ = pkt.ReadPosSpeed(sid)
        if res == 0:
            angles[sid] = _servo_to_angle(sid, pos)
    print("  Homed.")
    return angles


def connect_arm():
    global arm_ph, arm_pkt, REAL_ARM
    try:
        from scservo_sdk import PortHandler, sms_sts, COMM_SUCCESS
        arm_ph = PortHandler(DEVICENAME)
        if not arm_ph.openPort():
            print("  Port %s open failed" % DEVICENAME); return False
        if not arm_ph.setBaudRate(BAUDRATE):
            print("  Baudrate failed"); arm_ph.closePort(); return False
        arm_pkt = sms_sts(arm_ph)
        ok = 0
        for sid in [1,2,3,4,5,6]:
            m,r,e = arm_pkt.ping(sid)
            if r == COMM_SUCCESS: ok += 1
            else: print("  ID=%d not responding!" % sid)
        REAL_ARM = True
        print("  Arm connected (%d/6 online)" % ok)
        return True
    except Exception as e:
        print("  Arm connection failed:", e)
        return False


def read_arm_angles():
    """read_arm_angles"""
    global current_angles
    if not REAL_ARM or arm_pkt is None:
        return
    for sid in [1,2,3,4]:
        pos, _, res, _ = arm_pkt.ReadPosSpeed(sid)
        if res == 0:
            current_angles[sid] = _servo_to_angle(sid, pos)


def move_safely(target_servos):
    """move_safely"""
    global current_angles, arm_pkt
    if not REAL_ARM or arm_pkt is None:
        print("  [Virtual] Would send:", target_servos)
        # [fixed]
        for jid, sp in target_servos.items():
            current_angles[jid] = servo_to_angle(jid, sp)
        return True

    # [fixed]
    for sid in sorted(target_servos.keys()):
        arm_pkt.WritePosEx(sid, target_servos[sid], MOVE_SPEED, MOVE_ACC)

    # [fixed]
    max_steps = 150  # [fixed]
    stall_t = None
    all_ok = True

    for step in range(max_steps):
        # [fixed]
        moving_any = False
        for sid in sorted(target_servos.keys()):
            moving, r1, _ = arm_pkt.ReadMoving(sid)   # [fixed]
            load, r2, _ = arm_pkt.read2ByteTxRx(sid, 60)  # [fixed]

            if r1 != 0 or r2 != 0:
                continue

            if moving == 1:
                moving_any = True

            # [fixed]
            if load > STALL_LOAD:
                if stall_t is None:
                    stall_t = time.time()
                elif (time.time() - stall_t) * 1000 > STALL_MS:
                    print("  STALL: ID=%d load=%d (>=%d)!" % (sid, load, STALL_LOAD))
                    # [fixed]
                    arm_pkt.write1ByteTxRx(sid, 40, 0)
                    all_ok = False
                    break
            else:
                stall_t = None

        if not all_ok:
            break
        if not moving_any:
            break
        time.sleep(0.1)

    # [fixed]
    read_arm_angles()

    # [fixed]
    poses = []
    for sid in sorted(target_servos.keys()):
        pos, _, r, _ = arm_pkt.ReadPosSpeed(sid)
        if r == 0:
            poses.append("%d=%d" % (sid, pos))
    if all_ok:
        print("  OK [%s]" % ", ".join(poses))
    else:
        print("  STOPPED [%s]" % ", ".join(poses))
    return all_ok



def keyboard_control(fig, ax):
    """Interactive keyboard servo control. Press k to exit."""
    global current_angles, target_pos, ik_result

    print()
    print("  ============ Keyboard Control ============")
    print("  Joint Mode:                               ")
    print("    A/D  Base    W/S  Shoulder              ")
    print("    Q/E  Elbow   R/F  Wrist                 ")
    print("    T/G  ClawRot Z/X  Claw                  ")
    print("                                            ")
    print("  Cartesian Mode (m to toggle):             ")
    print("    Arrows  X/Y    PgUp/PgDn  Z             ")
    print("                                            ")
    print("  H=Home  Space=Estop  K=Exit               ")
    print("  ==========================================")
    print()

    mode = "joint"
    angle_step = 2.0

    if REAL_ARM and arm_pkt is not None:
        for sid in [1,2,3,4,5,6]:
            arm_pkt.write1ByteTxRx(sid, 40, 1)
        time.sleep(0.1)

    need_redraw = True
    while True:
        if need_redraw:
            plot_arm(ax, current_angles, target_pos)
            plt.draw()
            plt.pause(0.05)
            need_redraw = False

        if not kbhit():
            time.sleep(0.05)
            continue

        ch = getch()
        if ch in (b"\x00", b"\xe0"):
            ch2 = getch()
            raw = (ch + ch2).decode("latin-1")
        else:
            raw = ch.decode("latin-1").lower()

        if raw == "k":
            break
        if raw == "h":
            if REAL_ARM and arm_pkt is not None:
                current_angles = auto_home(arm_pkt)
            else:
                current_angles = {1:0,2:90,3:0,4:0,5:0,6:0}
            need_redraw = True
            continue
        if raw == " ":
            if REAL_ARM and arm_pkt is not None:
                for sid in [1,2,3,4,5,6]:
                    arm_pkt.write1ByteTxRx(sid, 40, 0)
            print("  ESTOP!")
            continue
        if raw == "m":
            mode = "cartesian" if mode == "joint" else "joint"
            print("  Mode:", mode)
            continue
        if mode == "joint":
            jid, delta = None, 0
            if raw == "a": jid, delta = 1, -angle_step
            elif raw == "d": jid, delta = 1, angle_step
            elif raw == "w": jid, delta = 2, -angle_step
            elif raw == "s": jid, delta = 2, angle_step
            elif raw == "q": jid, delta = 3, angle_step
            elif raw == "e": jid, delta = 3, -angle_step
            elif raw == "r": jid, delta = 4, angle_step
            elif raw == "f": jid, delta = 4, -angle_step
            elif raw == "t": jid, delta = 5, angle_step
            elif raw == "g": jid, delta = 5, -angle_step
            elif raw == "z": jid, delta = 6, -angle_step
            elif raw == "x": jid, delta = 6, angle_step

            if jid:
                new_angle = current_angles.get(jid, 0) + delta
                sp = clamp_servo(jid, _angle_to_servo(jid, new_angle))
                if REAL_ARM and arm_pkt is not None:
                    arm_pkt.WritePosEx(jid, sp, MOVE_SPEED, MOVE_ACC)
                current_angles[jid] = _servo_to_angle(jid, sp)
                disp = _display_angle(jid, current_angles[jid])
                print("  ID%d: servo=%d  angle=%.1f" % (jid, sp, disp))
                need_redraw = True

        elif mode == "cartesian":
            step_cm = 1.0
            cx, cy, cz = fk(current_angles)
            nx, ny, nz = cx, cy, cz

            if raw in ("\xe0H", "\x00H"): nx += step_cm
            elif raw in ("\xe0P", "\x00P"): nx -= step_cm
            elif raw in ("\xe0K", "\x00K"): ny -= step_cm
            elif raw in ("\xe0M", "\x00M"): ny += step_cm
            elif raw in ("\xe0I", "\x00I"): nz += step_cm
            elif raw in ("\xe0Q", "\x00Q"): nz -= step_cm
            else:
                continue

            res = ik_search(nx, ny, nz)
            if res:
                target_pos = (nx, ny, nz)
                ik_result = res
                servos = {}
                for jid, d in res["servos"].items():
                    servos[jid] = d["servo"]
                servos[5] = clamp_servo(5, _angle_to_servo(5, 0))
                servos[6] = clamp_servo(6, 1750)
                if REAL_ARM and arm_pkt is not None:
                    for sid, sp in servos.items():
                        arm_pkt.WritePosEx(sid, sp, MOVE_SPEED, MOVE_ACC)
                for jid, d in res["servos"].items():
                    current_angles[jid] = d["angle"]
                print("  -> (%.1f, %.1f, %.1f)" % (nx, ny, nz))
                need_redraw = True
            else:
                print("  Unreachable!")

    # Re-plot on exit
    plot_arm(ax, current_angles, target_pos)
    plt.draw()
    plt.pause(0.01)

def create_cylinder(p1, p2, radius=0.5, segs=20):
    p1, p2 = np.array(p1), np.array(p2)
    v = p2 - p1; length = np.linalg.norm(v)
    if length < 1e-6: return None, None, None
    v = v / length
    ref = np.array([0,0,1]) if abs(v[2])<0.99 else np.array([1,0,0])
    u = np.cross(v,ref); u = u/np.linalg.norm(u)
    w = np.cross(v,u)
    theta = np.linspace(0,2*np.pi,segs)
    x = np.outer(np.sin(theta),np.ones(2))
    y = np.outer(np.cos(theta),np.ones(2))
    z = np.outer(np.ones(segs),[0,length])
    pts = np.zeros((segs,2,3))
    for i in range(segs):
        for j in range(2):
            pts[i,j] = p1 + u*radius*np.sin(theta[i]) + w*radius*np.cos(theta[i]) + v*z[i,j]
    return pts[:,:,0], pts[:,:,1], pts[:,:,2]


def plot_arm(ax, angles, target=None):
    ax.clear(); ax.set_facecolor("#f8f9fa")
    pts = compute_arm_points(angles)
    pt_dict = {p[0]:np.array([p[1],p[2],p[3]]) for p in pts}

    # [fixed]
    for sk,ek in [("ID1","ID2"),("ID2","ID3"),("ID3","ID4"),("ID4","ID6")]:
        if sk in pt_dict and ek in pt_dict:
            cx,cy,cz = create_cylinder(pt_dict[sk], pt_dict[ek], 0.5)
            if cx is not None:
                ax.plot_surface(cx,cy,cz, color="#34495e", alpha=0.85,
                                edgecolor="#2c3e50", linewidth=0.3)

    # [fixed]
    for name, px, py, pz in pts:
        ax.scatter(px,py,pz, s=200, c=JOINT_COLORS.get(name,"#333"),
                   edgecolors="#2c3e50", linewidths=1.5, zorder=10, alpha=0.95)
        jid = int(name[2:]) if name[2:].isdigit() else 0
        a = _display_angle(jid, angles.get(jid, 0))
        off = np.array([1.2,0,0.6])
        ax.text(px+off[0], py+off[1], pz+off[2],
                "%s %.0f\\u00b0" % (JOINT_DESCS.get(name,name), a),
                fontsize=8, fontweight="bold", color="#2c3e50")

    # [fixed]
    if target:
        ax.scatter(*target, s=150, c="#e74c3c", marker="x", linewidths=3, zorder=20)
        ax.plot([0,target[0]],[0,target[1]],[0,target[2]],
                color="#e74c3c", linestyle="--", alpha=0.4, linewidth=1)
        # [fixed]
        ax.plot([target[0]],[target[1]],[0],
                marker="o", color="#e74c3c", alpha=0.3)

    # [fixed]
    all_pts = np.array([[px,py,pz] for _,px,py,pz in pts])
    if target is not None:
        all_pts = np.vstack([all_pts, target])
    mr = max(np.max(np.abs(all_pts))+3, 20)
    ax.set_xlim(-mr, mr); ax.set_ylim(-mr, mr); ax.set_zlim(-1, mr+2)
    ax.set_xlabel("X (cm)"); ax.set_ylabel("Y (cm)"); ax.set_zlabel("Z (cm)")
    ax.xaxis.pane.fill=False; ax.yaxis.pane.fill=False; ax.zaxis.pane.fill=False
    ax.view_init(elev=25, azim=-60)


# ============================================================
#  Main
# ============================================================
def main():
    global target_pos, ik_result, current_angles

    print("="*60)
    print("  STS3020 Robotic Arm - IK Control")
    print("="*60)
    print()

    # [fixed]
    ans = input("  Connect to real arm? (y/n): ").strip().lower()
    if ans == "y":
        if connect_arm():
            # Auto-home to straight-up
            current_angles = auto_home(arm_pkt)
            print()
            print("  Current real arm angles:")
            for sid in [1,2,3,4]:
                print("    ID%d: angle=%.1f deg" % (sid, _display_angle(sid, current_angles[sid])))

    # [fixed]
    plt.ion()
    fig = plt.figure(figsize=(14,10))
    ax = fig.add_subplot(111, projection="3d")
    fig.canvas.manager.set_window_title("Robotic Arm IK Control")

    # [fixed]
    plot_arm(ax, current_angles)
    plt.tight_layout(); plt.show()
    plt.pause(0.5)

    print()
# ============================================================
#  Live keyboard control loop
# ============================================================
    print("  " + "="*45)
    print()
    print("  Commands:")
    print("    x y z [claw_angle]  Set target (e.g. 0 0 30 -90)")
    print("    go                   Execute movement")
    print("    zero                Return to straight-up pose")
    print("    home                Return to home (curled backward)")
    print("    k                   Keyboard control mode")
    print("    status              Show current angles")
    print("    q                   Quit")
    print()

    need_redraw = True
    while True:
        cmd = input(">> ").strip()
        if cmd.lower() == "q":
            break

        elif cmd.lower() == "status":
            if REAL_ARM:
                read_arm_angles()
            print("  Current angles:")
            for sid in [1,2,3,4]:
                print("    ID%d: angle=%.1f deg" % (sid, _display_angle(sid, current_angles.get(sid, 0))))
            need_redraw = True

        elif cmd.lower() == "zero":
            target_servos = {}
            for jid in [1,2,3,4,5,6]:
                a = {1:0, 2:90, 3:0, 4:0, 5:0, 6:0}[jid]
                target_servos[jid] = max(0, min(4095, _angle_to_servo(jid, a)))
            print("  Moving to zero pose...")
            ok = move_safely(target_servos)
            need_redraw = True

        elif cmd.lower() == "home":
            if REAL_ARM and arm_pkt is not None:
                current_angles = auto_home(arm_pkt)
            else:
                current_angles = {1:3067, 2:3053, 3:3073, 4:1024, 5:0, 6:1447}
            need_redraw = True

        elif cmd.lower() == "go":
            if target_pos is None:
                print("  No target. Set x y z first."); continue
            if ik_result is None:
                print("  No IK solution. Re-enter coordinates."); continue

            servos = {}
            for jid, d in ik_result["servos"].items():
                servos[jid] = d["servo"]
            servos[5] = clamp_servo(5, angle_to_servo(5, 0))
            servos[6] = clamp_servo(6, 1750)

            print("  Moving to (%.1f, %.1f, %.1f)..." % target_pos)
            ok = move_safely(servos)
            need_redraw = True

        elif cmd.lower() == "k":
            keyboard_control(fig, ax)
            need_redraw = True

        else:
            parts = cmd.split()
            if len(parts) >= 3:
                try:
                    x = float(parts[0]); y = float(parts[1]); z = float(parts[2])
                    claw = float(parts[3]) if len(parts)>=4 else None
                    target_pos = (x, y, z)
                    result = ik_search(x, y, z, claw)
                    ik_result = result
                    if result is None:
                        print("  UNREACHABLE (max reach=%.1fcm)" % (L1+L2+L3))
                    else:
                        fa = result.get("found_angle", claw or 0)
                        fx_res, fy_res, fz_res = result["fk_pos"]
                        print("  IK found (claw=%d)  FK:(%.1f,%.1f,%.1f)  err=%.2fcm" %
                              (fa, fx_res, fy_res, fz_res, result["error_cm"]))
                        for jid in [2,3,4]:
                            d = result["servos"][jid]
                            cal = CALIB.get(str(jid),{})
                            print("    ID%d: angle=%7.1f  servo=%4d  (range %s~%s)" %
                                  (jid, d["angle"], d["servo"],
                                   cal.get("min","?"), cal.get("max","?")))
                    need_redraw = True
                except ValueError:
                    print("  Invalid number format")
            else:
                print("  Unknown command")

        if need_redraw:
            plot_arm(ax, current_angles, target_pos)
            plt.draw()
            plt.pause(0.01)
            need_redraw = False

    if REAL_ARM and arm_ph:
        arm_ph.closePort()
    plt.ioff()
    plt.close()



if __name__ == "__main__":
    main()
