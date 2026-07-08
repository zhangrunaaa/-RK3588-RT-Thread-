#!/usr/bin/env python
# -*- encoding: utf-8 -*-

import sys, os, time, msvcrt

SDK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "STServo_Python", "stservo-env")
if SDK_PATH not in sys.path:
    sys.path.append(SDK_PATH)

from scservo_sdk import *

DEVICENAME = "COM16"
BAUDRATE = 1000000
SERVO_IDS = [1, 2, 3, 4, 5, 6]

def pos_to_angle(pos):
    return pos * 360.0 / 4096.0

def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")

def main():
    ph = PortHandler(DEVICENAME)
    if not ph.openPort():
        print("Failed to open %s" % DEVICENAME)
        sys.exit(1)
    if not ph.setBaudRate(BAUDRATE):
        print("Baudrate failed")
        ph.closePort()
        sys.exit(1)

    pkt = sms_sts(ph)

    # Disable torque on all servos so user can rotate by hand
    for sid in SERVO_IDS:
        pkt.write1ByteTxRx(sid, SMS_STS_TORQUE_ENABLE, 0)

    print("=" * 60)
    print("  STS3020 Real-time Position Monitor")
    print("=" * 60)
    print("  Torque DISABLED - rotate servos by hand")
    print("  Press 'q' to quit, 't' to toggle torque")
    print()

    torque_on = False
    last_update = 0

    try:
        while True:
            now = time.time()
            if now - last_update >= 0.1:
                clear_screen()
                print("=" * 60)
                print("  STS3020 Real-time Position Monitor")
                print("=" * 60)
                torque_str = "ENABLED" if torque_on else "DISABLED (free to rotate)"
                print("  Torque: %s" % torque_str)
                print("  Press 'q'=quit  't'=toggle torque")
                print()
                print("  %4s  %10s  %10s  %5s" % ("ID", "Position", "Angle(deg)", "Status"))
                print("  " + "-" * 4 + "  " + "-" * 10 + "  " + "-" * 10 + "  " + "-" * 5)

                for sid in SERVO_IDS:
                    pos, spd, res, err = pkt.ReadPosSpeed(sid)
                    if res == COMM_SUCCESS:
                        angle = pos_to_angle(pos)
                        moving, _, _ = pkt.ReadMoving(sid)
                        status = "MOVE" if moving == 1 else "OK"
                        print("  %4d  %10d  %10.2f  %5s" % (sid, pos, angle, status))
                    else:
                        print("  %4d  %10s  %10s  %5s" % (sid, "---", "---", "ERR"))
                print()
                print("  Angle = Position x 360 / 4096")
                last_update = now

            if msvcrt.kbhit():
                ch = msvcrt.getch().lower()
                if ch == b"q":
                    break
                elif ch == b"t":
                    torque_on = not torque_on
                    val = 1 if torque_on else 0
                    for sid in SERVO_IDS:
                        pkt.write1ByteTxRx(sid, SMS_STS_TORQUE_ENABLE, val)
                    time.sleep(0.1)

            time.sleep(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        ph.closePort()
        print("Port closed.")

if __name__ == "__main__":
    main()
