#!/usr/bin/env python
# -*- encoding: utf-8 -*-

import sys, os, time, json

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.pardir, "src"))
from _keypress import kbhit, getch

SDK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "STServo_Python", "stservo-env")
if SDK_PATH not in sys.path:
    sys.path.append(SDK_PATH)

from scservo_sdk import *

DEVICENAME = "/dev/ttyUSB1"
BAUDRATE = 1000000
SERVO_IDS = [1, 2, 3, 4, 5, 6]
CALIB_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "servo_calibration.json")


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def load_calibration():
    if os.path.exists(CALIB_FILE):
        try:
            with open(CALIB_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return {}
    return {}


def save_calibration(calib_data):
    with open(CALIB_FILE, "w", encoding="utf-8") as f:
        json.dump(calib_data, f, indent=2, ensure_ascii=False)
    print("Calibration saved to %s" % CALIB_FILE)


def get_servo_status(pkt, sid):
    pos, spd, res, err = pkt.ReadPosSpeed(sid)
    if res != COMM_SUCCESS:
        return None, None
    moving, _, _ = pkt.ReadMoving(sid)
    return pos, moving


def monitor_and_calibrate(pkt):
    calib = load_calibration()

    while True:
        clear_screen()
        print("=" * 60)
        print("  STS3020 Servo Angle Calibration Tool")
        print("=" * 60)
        print("  Port: %s   Baud: %d" % (DEVICENAME, BAUDRATE))
        print()

        # Read all positions
        positions = {}
        ok_count = 0
        for sid in SERVO_IDS:
            pos, moving = get_servo_status(pkt, sid)
            if pos is not None:
                positions[sid] = pos
                ok_count += 1

        print("  [Real-time Monitor]  %d/6 servos online" % ok_count)
        print("  " + "-" * 56)
        print("  %4s  %10s  %20s  %6s" % ("ID", "Position", "Calibrated Range", "Status"))
        print("  " + "-" * 56)
        for sid in SERVO_IDS:
            pos = positions.get(sid, None)
            pos_str = "%5d" % pos if pos is not None else "  N/A"
            sid_str = calib.get(str(sid), {})
            if sid_str:
                lo = sid_str.get("min", 0)
                hi = sid_str.get("max", 4095)
                range_str = "Min=%-4d  Max=%-4d" % (lo, hi)
            else:
                range_str = "Not calibrated      "
            mov_str = "MOVING" if pos is not None and positions.get(sid) else "OK"
            print("  %4d  %10s  %20s  %6s" % (sid, pos_str, range_str, mov_str))
        print("  " + "-" * 56)
        print()
        print("  Commands:")
        print("    [1-6]  Enter calibration mode for servo ID")
        print("    [q]    Quit")
        print()

        if kbhit():
            ch = getch()
            if ch in [b"q", b"Q"]:
                break
            try:
                sid = int(ch)
                if sid in SERVO_IDS:
                    if positions.get(sid) is not None:
                        calibrate_servo(pkt, sid, calib)
                    else:
                        print("Servo ID=%d not responding!" % sid)
                        time.sleep(1)
            except ValueError:
                pass

        time.sleep(0.1)


def calibrate_servo(pkt, sid, calib):
    sid_str = str(sid)
    if sid_str not in calib:
        calib[sid_str] = {"min": None, "max": None, "center": None}

    # Disable torque so user can move manually
    pkt.write1ByteTxRx(sid, SMS_STS_TORQUE_ENABLE, 0)
    torque_on = False

    while True:
        clear_screen()
        pos, moving = get_servo_status(pkt, sid)
        c = calib[sid_str]
        print("=" * 60)
        print("  Calibrating Servo ID=%d" % sid)
        print("=" * 60)
        print()
        print("  Current Position: %d" % pos if pos is not None else "  N/A")
        if c["min"] is not None:
            print("  Recorded Min:     %d" % c["min"])
        else:
            print("  Recorded Min:     --- (not set)")
        if c["max"] is not None:
            print("  Recorded Max:     %d" % c["max"])
        else:
            print("  Recorded Max:     --- (not set)")
        print()
        torque_str = "DISABLED (manual mode)" if not torque_on else "ENABLED"
        print("  Torque: %s" % torque_str)
        print()
        print("  " + "-" * 56)
        print("  Controls:")
        print("    [m]    Record current as MIN position")
        print("    [x]    Record current as MAX position")
        print("    [c]    Record current as CENTER position")
        print("    [t]    Toggle torque (enable/disable)")
        print("    [s]    Save calibration to file")
        print("    [r]    Reset calibration for this servo")
        print("    [p]    Move servo to min+100 (test limit)")
        print("    [q]    Return to monitor (re-enable torque)")
        print("  " + "-" * 56)
        print()
        print("  [Manual Mode] Move the joint to mechanical limit,")
        print("  then press [m] for Min or [x] for Max.")
        print()

        if kbhit():
            ch = getch().lower()
            if ch == b"m":
                if pos is not None:
                    calib[sid_str]["min"] = pos
                    print("Min set to %d!" % pos)
                else:
                    print("Cannot read position!")
            elif ch == b"x":
                if pos is not None:
                    calib[sid_str]["max"] = pos
                    print("Max set to %d!" % pos)
                else:
                    print("Cannot read position!")
            elif ch == b"c":
                if pos is not None:
                    calib[sid_str]["center"] = pos
                    print("Center set to %d!" % pos)
                else:
                    print("Cannot read position!")
            elif ch == b"t":
                torque_on = not torque_on
                if torque_on:
                    pkt.write1ByteTxRx(sid, SMS_STS_TORQUE_ENABLE, 1)
                else:
                    pkt.write1ByteTxRx(sid, SMS_STS_TORQUE_ENABLE, 0)
                print("Torque toggled")
            elif ch == b"s":
                save_calibration(calib)
                time.sleep(1)
            elif ch == b"r":
                calib[sid_str] = {"min": None, "max": None, "center": None}
                print("Calibration reset for ID=%d" % sid)
            elif ch == b"p":
                if calib[sid_str]["min"] is not None and calib[sid_str]["max"] is not None:
                    test_pos = calib[sid_str]["min"] + 100
                    if not torque_on:
                        pkt.write1ByteTxRx(sid, SMS_STS_TORQUE_ENABLE, 1)
                        torque_on = True
                    pkt.WritePosEx(sid, test_pos, 500, 50)
                    print("Moving to %d (min+100)..." % test_pos)
                    time.sleep(1)
                else:
                    print("Set min and max first!")
                    time.sleep(1)
            elif ch == b"q":
                break

        time.sleep(0.1)

    # Re-enable torque when leaving
    pkt.write1ByteTxRx(sid, SMS_STS_TORQUE_ENABLE, 1)


def main():
    ph = PortHandler(DEVICENAME)
    if not ph.openPort():
        print("Failed to open %s" % DEVICENAME)
        sys.exit(1)
    if not ph.setBaudRate(BAUDRATE):
        print("Failed to set baudrate %d" % BAUDRATE)
        ph.closePort()
        sys.exit(1)

    pkt = sms_sts(ph)

    try:
        monitor_and_calibrate(pkt)
    except KeyboardInterrupt:
        print()
    finally:
        ph.closePort()
        print("Port closed.")


if __name__ == "__main__":
    main()
