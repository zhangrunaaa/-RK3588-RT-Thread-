#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
STS3020 机械臂位置标定工具

手动掰动机械臂关节到目标位置，用命令保存编码器读数。
保存的位置用于 web_control.py 的一键切换和夹取。

使用方法:
    1. 舵机力矩自动关闭，可自由掰动机械臂
    2. 输入命令进行保存、测试等操作

命令说明:
    clean    保存当前舵机位置为 Clean（地面清洁观测模式）
    grab     保存当前舵机位置为 Grab（夹取末端）
    drop     保存当前舵机位置为 Drop（投放至垃圾桶）
    claw     保存当前爪子位置为 claw_close（夹取闭合力度）
    tor      切换力矩 关/开（掰动时关，测试时开）
    home     移动到 Patrol 位置（巡检）
    test     移动到已保存的 Clean 位置（测试）
    stop     紧急停止
    q        退出并保存
"""
import sys, os, time, json

SDK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "STServo_Python", "stservo-env")
if SDK_PATH not in sys.path:
    sys.path.append(SDK_PATH)

from scservo_sdk import PortHandler, sms_sts, COMM_SUCCESS

# Load config
CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.json")
try:
    with open(CONFIG_PATH, encoding="utf-8") as _cf:
        CONFIG = json.load(_cf)
    DEVICENAME = CONFIG["hardware"]["device"]
    BAUDRATE = CONFIG["hardware"]["baudrate"]
    HOME_POSITIONS = CONFIG["home_positions"]
    SERVO_META = CONFIG.get("servos", {})
    MOVE_SPEED = CONFIG.get("motion", {}).get("speed", 500)
    MOVE_ACC = CONFIG.get("motion", {}).get("accel", 40)
except Exception as e:
    print("Failed to load config.json:", e)
    sys.exit(1)

SAVE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "poses.json")
JOINT_NAMES = {1: "Base", 2: "Shoulder", 3: "Elbow", 4: "Wrist", 5: "ClawRot", 6: "Claw"}

current_servos = {}
poses = {}
torque_on = False
ph = None
pkt = None


def load_saved_poses():
    global poses
    if os.path.exists(SAVE_PATH):
        try:
            with open(SAVE_PATH, encoding="utf-8") as f:
                poses = json.load(f)
            print("  已加载已保存的位置:")
            for k, v in poses.items():
                if isinstance(v, dict):
                    items = ", ".join("ID%s=%d" % (kj, vv) for kj, vv in sorted(v.items()))
                    print("    %s: %s" % (k, items))
                else:
                    print("    %s: %d" % (k, v))
        except:
            poses = {}


def save_poses():
    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(poses, f, indent=2, ensure_ascii=False)
    print("  ✓ 已保存到 %s" % SAVE_PATH)


def connect_arm():
    global ph, pkt
    ph = PortHandler(DEVICENAME)
    if not ph.openPort():
        print("  ✗ 端口 %s 打开失败" % DEVICENAME)
        return False
    if not ph.setBaudRate(BAUDRATE):
        print("  ✗ 波特率设置失败")
        ph.closePort()
        return False
    pkt = sms_sts(ph)
    ok = 0
    for sid in [1, 2, 3, 4, 5, 6]:
        m, r, e = pkt.ping(sid)
        if r == COMM_SUCCESS:
            ok += 1
    print("  舵机连接 (%d/6 在线)" % ok)
    return ok > 0


def set_torque(state):
    global torque_on
    torque_on = state
    val = 1 if state else 0
    for sid in [1, 2, 3, 4, 5, 6]:
        pkt.write1ByteTxRx(sid, 40, val)
        time.sleep(0.02)
    print("  力矩: %s" % ("开启" if state else "关闭 (可手动掰动)"))


def read_all():
    global current_servos
    for sid in [1, 2, 3, 4, 5, 6]:
        pos, _, res, _ = pkt.ReadPosSpeed(sid)
        if res == COMM_SUCCESS:
            current_servos[sid] = pos


def move_to_pose(pos_dict, speed=MOVE_SPEED, accel=MOVE_ACC):
    if not torque_on:
        set_torque(True)
        time.sleep(0.1)
    for sid_str, sp in sorted(pos_dict.items()):
        jid = int(sid_str)
        if jid == 5:
            pkt.write1ByteTxRx(jid, 33, 0)
            time.sleep(0.02)
        pkt.WritePosEx(jid, int(sp), speed, accel)
        time.sleep(0.05)


def show_status():
    print()
    print("=" * 60)
    print("  STS3020 机械臂位置标定工具")
    print("=" * 60)
    print("  设备: %s  波特率: %d" % (DEVICENAME, BAUDRATE))
    print("  力矩: %s" % ("开启" if torque_on else "关闭 (可手动掰动)"))
    print()
    print("  当前舵机位置:")
    for sid in sorted(current_servos.keys()):
        name = JOINT_NAMES.get(sid, "ID%d" % sid)
        pos = current_servos.get(sid, 0)
        print("    ID%d %-8s  %4d" % (sid, name, pos))
    print()
    print("  已保存的位置:")
    if poses:
        for k, v in poses.items():
            if isinstance(v, dict):
                items = " | ".join("ID%s=%d" % (kj, vv) for kj, vv in sorted(v.items()))
                print("    %s:  %s" % (k, items))
            else:
                print("    %s: %d" % (k, v))
    else:
        print("    (暂无)")
    print()
    print("  " + "-" * 50)
    print("  命令 (输入后按回车):")
    print("    clean   保存为 Clean (清洁/地面观测)")
    print("    grab    保存为 Grab (夹取末端)")
    print("    drop    保存为 Drop (投放至垃圾桶)")
    print("    claw    保存爪子闭合位置")
    print("    tor     切换力矩 关/开")
    print("    home    移动到 Patrol (巡检位置)")
    print("    test    移动到已保存的 Clean 位置 (测试)")
    print("    stop    紧急停止 (关力矩)")
    print("    q       退出并保存")
    print()


def main():
    global current_servos, poses, torque_on

    print("=" * 60)
    print("  STS3020 机械臂位置标定工具")
    print("=" * 60)
    print()
    print("  正在连接...")

    if not connect_arm():
        print("  连接失败，退出。")
        sys.exit(1)

    load_saved_poses()
    read_all()

    # Start with torque OFF so user can move joints by hand
    set_torque(False)
    time.sleep(0.2)
    read_all()
    show_status()

    while True:
        try:
            cmd = input(">> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            save_poses()
            break

        if cmd == "q":
            save_poses()
            break

        elif cmd == "tor":
            set_torque(not torque_on)
            read_all()

        elif cmd == "stop":
            set_torque(False)
            read_all()

        elif cmd == "home":
            print("  正在移动到 Patrol (巡检位置)...")
            if not torque_on:
                set_torque(True)
                time.sleep(0.1)
            for sid, sp in sorted(HOME_POSITIONS.items()):
                jid = int(sid)
                if jid == 5:
                    pkt.write1ByteTxRx(jid, 33, 0)
                    time.sleep(0.02)
                pkt.WritePosEx(jid, sp, 300, 30)
                time.sleep(0.05)
            time.sleep(2)
            read_all()
            set_torque(False)

        elif cmd == "test":
            if "clean" not in poses:
                print("  ✗ 还没有保存 Clean 位置!")
            else:
                print("  正在移动到 Clean 位置 (测试)...")
                move_to_pose(poses["clean"], 300, 30)
                time.sleep(2)
                read_all()
                set_torque(False)

        elif cmd == "clean":
            read_all()
            poses["clean"] = dict(current_servos)
            print("  ★ Clean (清洁/地面观测) 位置已保存!")
            save_poses()

        elif cmd == "grab":
            read_all()
            poses["grab"] = dict(current_servos)
            print("  ★ Grab (夹取末端) 位置已保存!")
            save_poses()

        elif cmd == "drop":
            read_all()
            poses["drop"] = dict(current_servos)
            print("  ★ Drop (投放至垃圾桶) 位置已保存!")
            save_poses()

        elif cmd == "claw":
            read_all()
            claw_pos = current_servos.get(6, 1750)
            poses["grab_claw_close"] = claw_pos
            print("  ★ 爪子闭合位置已保存: ID6=%d" % claw_pos)
            save_poses()

        else:
            print("  未知命令，请重新输入")

        show_status()

    # Clean up
    set_torque(False)
    if ph:
        ph.closePort()
    print("  端口已关闭。退出。")


if __name__ == "__main__":
    main()
