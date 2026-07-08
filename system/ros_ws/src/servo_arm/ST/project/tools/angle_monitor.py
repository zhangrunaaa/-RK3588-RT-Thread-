#!/usr/bin/env python
import sys, os, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.pardir, "src"))
from _keypress import kbhit, getch
from arm_kinematics import *

SDK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "STServo_Python", "stservo-env")
if SDK_PATH not in sys.path:
    sys.path.append(SDK_PATH)

DEVICENAME = "/dev/ttyUSB1"
BAUDRATE = 1000000

# Load config
CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.json")
if os.path.exists(CFG):
    with open(CFG, encoding="utf-8") as f:
        _cfg = json.load(f)
    DEVICENAME = _cfg["hardware"]["device"]
    BAUDRATE = _cfg["hardware"]["baudrate"]

def main():
    from scservo_sdk import PortHandler, sms_sts, COMM_SUCCESS

    ph = PortHandler(DEVICENAME)
    if not ph.openPort():
        print("Port open failed"); return
    if not ph.setBaudRate(BAUDRATE):
        print("Baudrate failed"); ph.closePort(); return
    pkt = sms_sts(ph)

    print("=" * 60)
    print("  Joint Angle Monitor")
    print("=" * 60)
    print("  Port: %s  Baud: %d" % (DEVICENAME, BAUDRATE))
    print("  Press 't'=toggle torque  'q'=quit")
    print()

    torque_on = False

    while True:
        os.system("cls" if os.name == "nt" else "clear")
        print("=" * 60)
        print("  Joint Angle Monitor")
        print("=" * 60)
        torque_str = "ENABLED" if torque_on else "DISABLED (free)"
        print("  Torque: %s" % torque_str)
        print()
        print("  %-6s  %-10s  %-10s  %-10s  %-10s" % ("Joint", "Servo", "Raw Deg", "Display Deg", "FK Pos"))
        print("  " + "-" * 56)

        angles = {}
        for sid in [1, 2, 3, 4, 5, 6]:
            pos, _, res, _ = pkt.ReadPosSpeed(sid)
            if res == COMM_SUCCESS:
                a = servo_to_angle(sid, pos)
                angles[sid] = a
                da = display_angle(sid, a)
                print("  %-6s  %-10d  %-10.1f  %-10.1f" % ("ID%d" % sid, pos, a, da))

        if len(angles) >= 4:
            x, y, z = fk(angles)
            print("  " + "-" * 56)
            print("  FK Tip: (%.1f, %.1f, %.1f) cm" % (x, y, z))
            r = math.sqrt(x**2 + y**2)
            print("  Range:  r=%.1f  z=%.1f" % (r, z))

        if kbhit():
            ch = getch().lower()
            if ch == b"q":
                break
            elif ch == b"t":
                torque_on = not torque_on
                val = 1 if torque_on else 0
                for sid in [1, 2, 3, 4, 5, 6]:
                    pkt.write1ByteTxRx(sid, 40, val)
                time.sleep(0.2)

        time.sleep(0.2)

    ph.closePort()
    print("Port closed.")

if __name__ == "__main__":
    main()
