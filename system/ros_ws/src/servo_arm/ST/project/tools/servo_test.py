#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
舵机手动测试工具
输入舵机 ID，使其小幅度来回旋转，以便确认物理位置
"""
import sys, os, time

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

# 测试参数
TEST_RANGE = 200       # 来回摆动幅度（步），2048±200
HOLD_TIME = 1.0        # 每个位置停留秒数
SPEED = 3000           # 运动速度
ACC = 100              # 加速度

def move_test(pkt, servo_id):
    """让指定舵机小幅度来回摆动"""
    # 先读取当前位置
    pos, spd, res, err = pkt.ReadPosSpeed(servo_id)
    if res != COMM_SUCCESS:
        print("  Failed to read position")
        return False
    
    base = pos
    print("  Current position: %d" % base)
    print("  Will swing between %d and %d" % (base - TEST_RANGE, base + TEST_RANGE))
    
    # 来回摆动 3 次
    for i in range(3):
        target1 = max(0, min(4095, base - TEST_RANGE))
        target2 = max(0, min(4095, base + TEST_RANGE))
        
        print("  -> Move to %d" % target1, end=" ... ")
        pkt.WritePosEx(servo_id, target1, SPEED, ACC)
        time.sleep(HOLD_TIME)
        
        # 读位置确认
        pos_now, _, _, _ = pkt.ReadPosSpeed(servo_id)
        print("at %d" % pos_now)
        
        print("  -> Move to %d" % target2, end=" ... ")
        pkt.WritePosEx(servo_id, target2, SPEED, ACC)
        time.sleep(HOLD_TIME)
        
        pos_now, _, _, _ = pkt.ReadPosSpeed(servo_id)
        print("at %d" % pos_now)
    
    # 回到起始位置
    print("  -> Return to %d" % base)
    pkt.WritePosEx(servo_id, base, SPEED, ACC)
    time.sleep(HOLD_TIME)
    return True


def main():
    print("=" * 60)
    print("  STS3020 Servo Manual Test Tool")
    print("=" * 60)
    print("  Port: %s   Baud: %d" % (DEVICENAME, BAUDRATE))
    print()
    
    # 打开串口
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
    
    print("Available servos: ID 1 ~ 6")
    print("Enter servo ID to test, or 'q' to quit")
    print()
    
    while True:
        cmd = input("Servo ID (1-6, q=quit): ").strip()
        if cmd.lower() == 'q':
            break
        
        if not cmd.isdigit():
            print("Invalid input")
            continue
        
        sid = int(cmd)
        if sid < 1 or sid > 253:
            print("ID must be 1-253")
            continue
        
        # 先 ping 确认舵机存在
        model, res, err = pkt.ping(sid)
        if res != COMM_SUCCESS:
            print("ID=%d: No response on bus" % sid)
            continue
        
        print()
        print("Testing ID=%d (Model=%d) ..." % (sid, model))
        move_test(pkt, sid)
        print("Done")
        print()
    
    ph.closePort()
    print("Port closed.")


if __name__ == "__main__":
    main()
