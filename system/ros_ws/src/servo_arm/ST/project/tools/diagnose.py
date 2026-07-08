#!/usr/bin/env python
"""
舵机通信诊断工具 - 排查无法获取舵机ID的原因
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
BAUDRATES = [1000000, 500000, 115200, 250000, 57600]

def check_port():
    """检查串口是否可用"""
    print("[1/5] Checking port %s ..." % DEVICENAME)
    try:
        import serial
        from serial.tools import list_ports
        ports = list_ports.comports()
        found = False
        for p in ports:
            if DEVICENAME in p.device:
                print("  Port found: %s - %s" % (p.device, p.description))
                found = True
                break
        if not found:
            print("  Port %s NOT found in system!" % DEVICENAME)
            print("  Available ports:")
            for p in ports:
                print("    %s - %s" % (p.device, p.description))
            return False
        
        # 尝试打开
        ser = serial.Serial(DEVICENAME, 1000000, timeout=1)
        ser.close()
        print("  Port can be opened successfully")
        return True
    except Exception as e:
        print("  Error: %s" % e)
        return False


def check_baudrate(pkt, name):
    """尝试 ping ID=1，返回是否成功"""
    model, res, err = pkt.ping(1)
    if res == COMM_SUCCESS:
        return True, model
    return False, 0


def scan_with_baudrate(ph, baud):
    """在指定波特率下快速扫描"""
    ph.setBaudRate(baud)
    pkt = sms_sts(ph)
    found = []
    for sid in [1, 2, 3, 4, 5, 6]:
        model, res, err = pkt.ping(sid)
        if res == COMM_SUCCESS:
            found.append(sid)
    return found


def check_power(pkt):
    """尝试读取舵机电压来判断是否上电"""
    print("[4/5] Checking servo power ...")
    for sid in [1, 2, 3, 4, 5, 6]:
        volt, res, err = pkt.read1ByteTxRx(sid, SMS_STS_PRESENT_VOLTAGE)
        if res == COMM_SUCCESS and volt > 0:
            print("  ID=%d: voltage=%.1fV  OK" % (sid, volt * 0.1))
            return True
    print("  No servo responded - possible power issue")
    return False


def check_error_status(pkt):
    """检查舵机错误状态"""
    print("[5/5] Checking servo error status ...")
    for sid in [1, 2, 3, 4, 5, 6]:
        model, res, err = pkt.ping(sid)
        if res == COMM_SUCCESS:
            if err != 0:
                print("  ID=%d: Error flags: " % sid, end="")
                if err & 1: print("VOLTAGE ", end="")
                if err & 2: print("ANGLE_SENSOR ", end="")
                if err & 4: print("OVERHEAT ", end="")
                if err & 8: print("OVERCURRENT ", end="")
                if err & 32: print("OVERLOAD ", end="")
                print()
            else:
                # 如果 ping 成功无错误，再读温度和负载
                temp, _, _ = pkt.read1ByteTxRx(sid, SMS_STS_PRESENT_TEMPERATURE)
                load_l, _, _ = pkt.read1ByteTxRx(sid, SMS_STS_PRESENT_LOAD_L)
                load_h, _, _ = pkt.read1ByteTxRx(sid, SMS_STS_PRESENT_LOAD_H)
                load = load_l + (load_h << 8)
                print("  ID=%d: OK  Temp=%dC  Load=%d" % (sid, temp, load))


def main():
    print("=" * 60)
    print("  STS3020 Communication Diagnosis")
    print("=" * 60)
    print()
    
    # 1. 检查串口
    if not check_port():
        print()
        print("  Issue: Port %s not available" % DEVICENAME)
        print("  Fix: Check device manager for correct COM port")
        return
    print()
    
    # 2. 尝试打开
    print("[2/5] Opening port %s at 1Mbps ..." % DEVICENAME)
    ph = PortHandler(DEVICENAME)
    if not ph.openPort():
        print("  Failed to open port!")
        print("  Fix: Port may be occupied by another program")
        return
    print("  Port opened successfully")
    print()
    
    # 3. 尝试不同波特率
    print("[3/5] Trying different baudrates ...")
    found_any = False
    for baud in BAUDRATES:
        found = scan_with_baudrate(ph, baud)
        if found:
            print("  Baudrate %d: Found servos %s" % (baud, found))
            found_any = True
        else:
            print("  Baudrate %d: No response" % baud)
    print()
    
    # 用默认波特率创建 pkt 对象
    ph.setBaudRate(1000000)
    pkt = sms_sts(ph)
    
    # 4. 检查电力
    check_power(pkt)
    print()
    
    # 5. 检查错误状态
    check_error_status(pkt)
    print()
    
    ph.closePort()
    
    # 总结
    print("=" * 60)
    print("  Diagnosis Summary")
    print("=" * 60)
    print("  If everything above failed:")
    print("  1. Unplug and replug the USB adapter")
    print("  2. Restart the computer")
    print("  3. Check servo power supply")
    print("  4. Check wiring (GND must be shared)")
    print()


if __name__ == "__main__":
    main()
