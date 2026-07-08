#!/usr/bin/env python
import sys, os, time, msvcrt, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_kinematics import *

SDK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "STServo_Python", "stservo-env")
if SDK_PATH not in sys.path: sys.path.append(SDK_PATH)

DEVICENAME = "COM16"
BAUDRATE = 1000000

def main():
    from scservo_sdk import PortHandler, sms_sts, COMM_SUCCESS
    ph = PortHandler(DEVICENAME)
    if not ph.openPort() or not ph.setBaudRate(BAUDRATE):
        print("Port failed"); return
    pkt = sms_sts(ph)
    print("="*50)
    print("  Joint Direction Test")
    print("="*50)
    print()
    print("  For each joint, I will:")
    print("  1. Move +30 degrees from current")
    print("  2. Wait 3 seconds")
    print("  3. Move -30 degrees back")
    print()
    print("  Watch the REAL arm and tell me")
    print("  which joints move the WRONG way")
    print()

    for jid in [1, 2, 3, 4]:
        pos0, _, r, _ = pkt.ReadPosSpeed(jid)
        if r != 0:
            print("ID=%d not responding" % jid); continue
        a0 = servo_to_angle(jid, pos0)
        s0 = angle_to_servo(jid, a0)
        
        # Move forward
        a_fwd = a0 + 30
        s_fwd = angle_to_servo(jid, a_fwd)
        s_fwd = max(0, min(4095, s_fwd))
        pkt.WritePosEx(jid, s_fwd, 300, 30)
        
        # Read actual position reached
        time.sleep(2)
        pos_fwd, _, _, _ = pkt.ReadPosSpeed(jid)
        a_actual = servo_to_angle(jid, pos_fwd)
        
        print("ID%d: current=%d(%.1f) -> +30deg=servo%d(%.1f) -> actual servo=%d(%.1f)" %
              (jid, pos0, a0, s_fwd, a_fwd, pos_fwd, a_actual))
        
        # Move back
        pkt.WritePosEx(jid, s0, 300, 30)
        time.sleep(2)
    
    ph.closePort()
    print(); print("Done")

if __name__ == "__main__":
    main()
