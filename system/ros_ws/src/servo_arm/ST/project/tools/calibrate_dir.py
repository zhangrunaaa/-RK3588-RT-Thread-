#!/usr/bin/env python
import sys, os, time, json

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.pardir, "src"))
from _keypress import kbhit, getch

SDK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "STServo_Python", "stservo-env")
if SDK_PATH not in sys.path:
    sys.path.append(SDK_PATH)

DEVICENAME = "/dev/ttyUSB1"
BAUDRATE = 1000000

JOINT_NAMES = {
    2: "Shoulder (forward/up)",
    3: "Elbow (extend/bend)",
    4: "Wrist (up/down)",
    5: "Claw Rotate (CW/CCW)",
    6: "Claw Grip (open/close)",
}

POSITIVE_DIR = {
    2: "arm tilts FORWARD from vertical",
    3: "forearm BENDS (elbow angle decreases)",
    4: "wrist BENDS the claw FORWARD",
    5: "claw rotates CW (clockwise from front)",
    6: "claw OPENS (gripper expands)",
}

def main():
    from scservo_sdk import PortHandler, sms_sts, COMM_SUCCESS

# Load config
CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.json")
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, encoding="utf-8") as _cf:
        _cfg = json.load(_cf)
    DEVICENAME = _cfg["hardware"]["device"]
    BAUDRATE = _cfg["hardware"]["baudrate"]
else:
    pass  # keep defaults

    ph = PortHandler(DEVICENAME)
    if not ph.openPort():
        print("Port open failed"); return
    if not ph.setBaudRate(BAUDRATE):
        print("Baudrate failed"); ph.closePort(); return
    pkt = sms_sts(ph)

    # Disable torque on all
    for sid in [2, 3, 4, 5, 6]:
        pkt.write1ByteTxRx(sid, 40, 0)

    # Read reference positions
    print("="*60)
    print("  STS3020 Manual Direction Calibration")
    print("="*60)
    print()
    print("  Torque DISABLED - you can rotate joints by hand")
    print()
    print("  For each joint:")
    print("  1. Note the reference position below")
    print("  2. Physically rotate the joint in the POSITIVE direction")
    print("  3. Observe if the encoder number increases or decreases")
    print("  4. Press 'i' (increased) or 'd' (decreased)")
    print()
    input("  Press ENTER when arm is at straight-up reference...")

    results = {}

    for jid in [2, 3, 4, 5, 6]:
        os.system("cls" if os.name == "nt" else "clear")
        print("="*60)
        print("  Joint ID%d: %s" % (jid, JOINT_NAMES[jid]))
        print("="*60)
        print()
        print("  Positive direction = %s" % POSITIVE_DIR[jid])
        print()
        print("  Current encoder (servo position):")
        print()

        ref_pos = None
        confirmed = False

        while not confirmed:
            pos, _, res, _ = pkt.ReadPosSpeed(jid)
            if res == 0:
                if ref_pos is None:
                    ref_pos = pos
                diff = pos - ref_pos
                print("\r  Reference: %4d   Current: %4d   Delta: %+4d" %
                      (ref_pos, pos, diff), end="", flush=True)

            if kbhit():
                ch = getch().lower()
                if ch == b"i":
                    results[jid] = {"dir": 1, "ref": ref_pos, "reached": pos, "delta": pos - ref_pos}
                    print("\n\n  You said: ENCODER INCREASED  ->  DIR = +1")
                    confirmed = True
                elif ch == b"d":
                    results[jid] = {"dir": -1, "ref": ref_pos, "reached": pos, "delta": pos - ref_pos}
                    print("\n\n  You said: ENCODER DECREASED  ->  DIR = -1")
                    confirmed = True
                elif ch == b"r":
                    ref_pos = pos
                    print("\n  Reference reset to %d" % ref_pos)

            time.sleep(0.05)

        time.sleep(1)

    # Summary
    os.system("cls" if os.name == "nt" else "clear")
    print("="*60)
    print("  Calibration Complete")
    print("="*60)
    print()
    print("  Results:")
    print()
    correct_dir = {}
    for jid in [2, 3, 4, 5, 6]:
        r = results[jid]
        print("  ID%d (%s):" % (jid, JOINT_NAMES[jid]))
        print("    Positive direction: encoder went %s" % ("UP (+1)" if r["dir"] == 1 else "DOWN (-1)"))
        print("    Delta: %+d steps" % r["delta"])
        correct_dir[jid] = r["dir"]
        print()

    print("  SERVO_DIR setting for arm_kinematics.py:")
    print("    SERVO_DIR = {1: 1, %s}" %
          ", ".join("%d: %d" % (k, correct_dir.get(k, 1)) for k in [2, 3, 4, 5, 6]))
    print()

    # Save calibration
    cal_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "servo_dir_cal.json")
    with open(cal_file, "w", encoding="utf-8") as f:
        json.dump(correct_dir, f, indent=2)
    print("  Saved to servo_dir_cal.json")
    print()

    ph.closePort()
    input("Press ENTER to exit...")

if __name__ == "__main__":
    main()
