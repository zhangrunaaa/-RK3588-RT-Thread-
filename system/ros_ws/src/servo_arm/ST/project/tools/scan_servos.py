#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
STS3020 Servo ID Scanner
Usage: conda activate tinyml && python scan_servos.py
"""
import sys, os, time, json

SDK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "STServo_Python", "stservo-env")
if SDK_PATH not in sys.path:
    sys.path.append(SDK_PATH)

from scservo_sdk import *

# Load config
CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.json")
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, encoding="utf-8") as _cf:
        _cfg = json.load(_cf)
    DEVICENAME = _cfg["hardware"]["device"]
    BAUDRATE = _cfg["hardware"]["baudrate"]
else:
    pass  # keep defaults

DEVICENAME = "/dev/ttyUSB1"
BAUDRATE = 1000000
SCAN_ALL = True


def scan_servos(pkt):
    found = []
    max_id = 252 if SCAN_ALL else 6
    print("Scanning IDs 0~%d ..." % max_id)
    print("-" * 60)
    for sid in range(max_id + 1):
        model, res, err = pkt.ping(sid)
        if res == COMM_SUCCESS:
            pos, spd, cr, _ = pkt.ReadPosSpeed(sid)
            if cr != COMM_SUCCESS:
                pos = "---"
                spd = "---"
            volt, _, _ = pkt.read1ByteTxRx(sid, SMS_STS_PRESENT_VOLTAGE)
            vs = "%.1fV" % (volt*0.1) if volt != 0 else "---"
            found.append({"id": sid, "model": model, "position": pos, "speed": spd, "voltage": volt})
            print("  ID=%3d  Model=%5d  Pos=%5s  Spd=%5s  Volt=%s" % (sid, model, str(pos), str(spd), vs))
        else:
            print("  ID=%3d  No response" % sid, end="\r")
    print()
    print("-" * 60)
    return found


def print_summary(found):
    print()
    print("=" * 60)
    print("  Results Summary")
    print("=" * 60)
    if not found:
        print("  No servos found!")
        print("  Check: 1.Power 2.Port 3.Baudrate 4.Wiring")
        return
    print("  Found %d servos:" % len(found))
    print()
    print("  %4s  %6s  %6s  %6s  %6s" % ("ID", "Model", "Pos", "Spd", "Volt"))
    print("  " + "-"*4 + "  " + "-"*6 + "  " + "-"*6 + "  " + "-"*6 + "  " + "-"*6)
    for s in found:
        print("  %4d  %6d  %6s  %6s  %.1fV" % (s["id"], s["model"], str(s["position"]), str(s["speed"]), s["voltage"]*0.1))
    print()
    print("  SERVO_IDS = {")
    for s in found:
        print("      %d: %d," % (s["id"], s["id"]))
    print("  }")


def save_results(found):
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "servo_scan_result.txt")
    with open(fn, "w", encoding="utf-8") as f:
        tm = time.strftime("%Y-%m-%d %H:%M:%S")
        f.write("STS3020 Servo Scan Result\n")
        f.write("Time: %s\n" % tm)
        f.write("Port: %s  Baud: %d\n" % (DEVICENAME, BAUDRATE))
        f.write("=" * 50 + "\n\n")
        if found:
            f.write("Found %d servos:\n\n" % len(found))
            for s in found:
                f.write("ID=%3d  Model=%5d  Pos=%s  Spd=%s  Volt=%.1fV\n" % (s["id"], s["model"], str(s["position"]), str(s["speed"]), s["voltage"]*0.1))
        else:
            f.write("No servos found.\n")
    jf = fn.replace(".txt", ".json")
    with open(jf, "w", encoding="utf-8") as j:
        json.dump(found, j, indent=2)
    print("Saved to %s" % fn)


def main():
    print("=" * 60)
    print("  STS3020 Servo ID Scanner")
    print("=" * 60)
    print("  Port: %s   Baud: %d" % (DEVICENAME, BAUDRATE))
    print()
    ph = PortHandler(DEVICENAME)
    if not ph.openPort():
        print("Failed to open %s" % DEVICENAME)
        sys.exit(1)
    print("Port opened")
    if not ph.setBaudRate(BAUDRATE):
        print("Baudrate %d failed" % BAUDRATE)
        ph.closePort()
        sys.exit(1)
    print("Baudrate set")
    print()
    pkt = sms_sts(ph)
    found = scan_servos(pkt)
    print_summary(found)
    save_results(found)
    ph.closePort()
    print("Done.")


if __name__ == "__main__":
    main()
