#!/usr/bin/env python
# -*- encoding: utf-8 -*-

import sys, os, time

SDK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "STServo_Python", "stservo-env")
if SDK_PATH not in sys.path:
    sys.path.append(SDK_PATH)

from scservo_sdk import *

DEVICENAME = "COM12"
BAUDRATE = 1000000

POSE_A = {
    1: 1948,
    2: 2032,
    3: 2006,
    4: 2077,
    5: 4054,
    6: 1378,
}

POSE_B = {
    1: 1903,
    2: 3035,
    3: 3064,
    4: 1027,
    5: 4060,
    6: 1373,
}

MOVE_SPEED = 600
MOVE_ACC = 50
INTERVAL = 3.0

CYCLES = 0


def move_to_pose(pkt, pose, label):
    print("  -> %s ..." % label, end=" ", flush=True)
    for sid in sorted(pose.keys()):
        pkt.WritePosEx(sid, pose[sid], MOVE_SPEED, MOVE_ACC)
    # Wait for all to finish
    max_wait = int(INTERVAL * 10)
    for _ in range(max_wait):
        all_done = True
        for sid in sorted(pose.keys()):
            moving, res, _ = pkt.ReadMoving(sid)
            if res == COMM_SUCCESS and moving == 1:
                all_done = False
                break
        if all_done:
            break
        time.sleep(0.1)
    # Read final positions
    poses = []
    for sid in sorted(pose.keys()):
        pos, _, res, _ = pkt.ReadPosSpeed(sid)
        if res == COMM_SUCCESS:
            poses.append("%d=%d" % (sid, pos))
    print("OK [%s]" % ", ".join(poses))


def main():
    global CYCLES
    print("=" * 60)
    print("  STS3020 Pose Cycling Test")
    print("=" * 60)
    print("  Port: %s   Baud: %d" % (DEVICENAME, BAUDRATE))
    print("  Speed: %d   Acc: %d" % (MOVE_SPEED, MOVE_ACC))
    print("  Interval between poses: %.1f s" % INTERVAL)
    print()

    ph = PortHandler(DEVICENAME)
    if not ph.openPort():
        print("Failed to open %s" % DEVICENAME)
        sys.exit(1)
    print("Port opened")
    if not ph.setBaudRate(BAUDRATE):
        print("Baudrate failed")
        ph.closePort()
        sys.exit(1)
    print("Baudrate set")
    print()

    pkt = sms_sts(ph)

    # Ping all servos
    for sid in sorted(POSE_A.keys()):
        model, res, err = pkt.ping(sid)
        if res == COMM_SUCCESS:
            print("  ID=%d online (Model=%d)" % (sid, model))
        else:
            print("  ID=%d NOT RESPONDING!" % sid)

    print()
    print("  Ctrl+C to stop")
    print("=" * 60)
    print()

    try:
        while True:
            CYCLES += 1
            print("[Cycle %d]" % CYCLES)
            move_to_pose(pkt, POSE_A, "Pose A")
            time.sleep(0.5)
            move_to_pose(pkt, POSE_B, "Pose B")
            print()
            time.sleep(0.5)
    except KeyboardInterrupt:
        print()
        print("Stopped after %d cycles." % CYCLES)
    finally:
        ph.closePort()
        print("Port closed.")


if __name__ == "__main__":
    main()
