#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
机械臂归位与手动测试工具
启动时所有舵机缓慢回到初始位置，然后可手动测试单个舵机
"""
import sys, os, time

SDK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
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

# ============ 初始位置（归位目标）============
# 从 scan_servos.py 扫描结果记录
# ============ 配置（从 config.json 读取）============
_HOME_DEFAULTS = {1:3067,2:3053,3:3073,4:1024,5:0,6:1447}
_cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.json")
try:
    with open(_cfg_path, encoding="utf-8") as _f:
        _cfg = json.load(_f)
    HOME_POSITIONS = {int(k): v for k, v in _cfg["home_positions"].items()}
    HOME_SPEED = _cfg["motion"].get("home_speed", 500)
    HOME_ACC = _cfg["motion"].get("home_accel", 30)
except:
    HOME_POSITIONS = _HOME_DEFAULTS
    HOME_SPEED = 500
    HOME_ACC = 30

TEST_SPEED = 3000        # 手动测试速度
TEST_ACC = 100           # 手动测试加速度
TEST_RANGE = 200         # 手动测试摆动幅度


def move_to_home(pkt):
    """所有舵机缓慢回到初始位置"""
    print()
    print("Returning all servos to home positions ...")
    print("  Speed: %d, Acc: %d" % (HOME_SPEED, HOME_ACC))
    print()
    
    for sid in sorted(HOME_POSITIONS.keys()):
        target = HOME_POSITIONS[sid]
        # 先读取当前位置
        pos, _, res, _ = pkt.ReadPosSpeed(sid)
        if res != COMM_SUCCESS:
            print("  ID=%d: Read failed, skip" % sid)
            continue
        
        diff = abs(pos - target)
        print("  ID=%d: %d -> %d (diff=%d)" % (sid, pos, target, diff))
        
        # 逐个发送，慢速归位
        pkt.WritePosEx(sid, target, HOME_SPEED, HOME_ACC)
    
    # 等待所有舵机到位
    print()
    print("  Waiting for all servos to reach home ...")
    
    max_wait = 30  # 最多等 30 秒
    for _ in range(max_wait * 10):
        all_done = True
        for sid in sorted(HOME_POSITIONS.keys()):
            moving, res, _ = pkt.ReadMoving(sid)
            if res != COMM_SUCCESS:
                continue
            if moving == 1:
                all_done = False
                break
        if all_done:
            break
        time.sleep(0.1)
    
    # 读取最终位置
    print()
    for sid in sorted(HOME_POSITIONS.keys()):
        pos, _, _, _ = pkt.ReadPosSpeed(sid)
        print("  ID=%d: %d (target=%d, diff=%d)" % (sid, pos, HOME_POSITIONS[sid], abs(pos - HOME_POSITIONS[sid])))
    print("  All servos homed.")
    print()


def move_test(pkt, servo_id):
    """让指定舵机小幅度来回摆动"""
    pos, spd, res, err = pkt.ReadPosSpeed(servo_id)
    if res != COMM_SUCCESS:
        print("  Failed to read position")
        return False
    
    base = pos
    print("  Current position: %d" % base)
    print("  Swing between %d and %d" % (base - TEST_RANGE, base + TEST_RANGE))
    
    for i in range(3):
        t1 = max(0, min(4095, base - TEST_RANGE))
        t2 = max(0, min(4095, base + TEST_RANGE))
        
        print("  %d/%d -> %d" % (i+1, 3, t1), end=" ... ")
        pkt.WritePosEx(servo_id, t1, TEST_SPEED, TEST_ACC)
        time.sleep(1.0)
        pos_now, _, _, _ = pkt.ReadPosSpeed(servo_id)
        print("%d" % pos_now)
        
        print("  %d/%d -> %d" % (i+1, 3, t2), end=" ... ")
        pkt.WritePosEx(servo_id, t2, TEST_SPEED, TEST_ACC)
        time.sleep(1.0)
        pos_now, _, _, _ = pkt.ReadPosSpeed(servo_id)
        print("%d" % pos_now)
    
    # 回到当前位置
    print("  Return to %d" % base)
    pkt.WritePosEx(servo_id, base, HOME_SPEED, HOME_ACC)
    time.sleep(1.0)
    return True


def main():
    print("=" * 60)
    print("  STS3020 Home Control & Manual Test")
    print("=" * 60)
    print("  Port: %s   Baud: %d" % (DEVICENAME, BAUDRATE))
    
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
    
    pkt = sms_sts(ph)
    
    # 第一步：归位
    move_to_home(pkt)
    
    # 第二步：交互测试
    print("=" * 60)
    print("  Manual Test Mode")
    print("=" * 60)
    print("  Enter servo ID to test, or 'q' to quit")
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
        
        model, res, err = pkt.ping(sid)
        if res != COMM_SUCCESS:
            print("ID=%d: No response" % sid)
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
