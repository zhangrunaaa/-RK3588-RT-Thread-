#!/usr/bin/env python3
"""
Orbbec Astra Pro 麦克风音频捕获工具

从深度相机内置 USB 麦克风捕获音频，支持三种模式:
  --mode record   录制指定时长到 WAV 文件
  --mode listen   持续监听，语音活动(VAD)触发自动录音并保存
  --mode stream   持续音频流回调模式

用法:
  python3 audio_capture.py --mode record --duration 5 --output voice.wav
  python3 audio_capture.py --mode listen
  python3 audio_capture.py --mode stream
"""

import argparse
import logging
import queue
import struct
import sys
import tempfile
import threading
import time
import wave

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("audio_capture")

# ────────────────────────────── 全局默认值 ──────────────────────────────
DEFAULT_DEVICE = "hw:4,0"  # Orbbec Astra Pro ALSA 设备
DEFAULT_SAMPLERATE = 16000  # USB 音频设备固定采样率
DEFAULT_CHANNELS = 1  # 立体声降混为单声道便于语音处理
DEFAULT_DTYPE = "int16"
DEFAULT_BLOCK_SIZE = 1024  # 每次读取的帧数

# ────────────────────────────── 参数解析 ──────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(description="Orbbec 麦克风音频捕获工具")
    parser.add_argument(
        "--mode",
        type=str,
        default="record",
        choices=["record", "listen", "stream", "list"],
        help="工作模式: record=录制文件, listen=语音检测录制, stream=持续流",
    )
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help=f"ALSA 设备 (默认: {DEFAULT_DEVICE})")
    parser.add_argument("--samplerate", type=int, default=DEFAULT_SAMPLERATE, help=f"采样率 (默认: {DEFAULT_SAMPLERATE})")
    parser.add_argument("--channels", type=int, default=DEFAULT_CHANNELS, help=f"声道数 (默认: {DEFAULT_CHANNELS})")
    parser.add_argument("--duration", type=int, default=0, help="录制时长(秒)，0=持续录制直到 Ctrl+C")
    parser.add_argument("--output", type=str, default="", help="输出 WAV 文件路径")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.02,
        help="语音活动检测门限 (默认: 0.02，越大越不灵敏)",
    )
    parser.add_argument(
        "--silence-timeout",
        type=float,
        default=1.5,
        help="语音结束后等待秒数 (默认: 1.5)",
    )
    return parser.parse_args()


# ────────────────────────────── 音频捕获核心 ──────────────────────────────


def get_audio_devices():
    """列出可用的音频输入设备"""
    try:
        import sounddevice as sd
    except ImportError:
        log.error("需要安装 sounddevice: pip3 install sounddevice")
        return []

    devices = sd.query_devices()
    inputs = [d for d in devices if d["max_input_channels"] > 0]
    return inputs


def find_astra_mic():
    """自动查找 Orbbec Astra Pro 麦克风设备 ID"""
    try:
        import sounddevice as sd
    except ImportError:
        log.error("需要安装 sounddevice: pip3 install sounddevice")
        return None

    devices = sd.query_devices()
    for i, d in enumerate(devices):
        name = d["name"].lower()
        if "astra" in name or "pro" in name or "orbbec" in name:
            if d["max_input_channels"] > 0:
                log.info("找到 Orbbec 麦克风: [%d] %s", i, d["name"])
                return i
    return None


def open_astra_stream(device=DEFAULT_DEVICE, samplerate=DEFAULT_SAMPLERATE,
                      channels=DEFAULT_CHANNELS, blocksize=DEFAULT_BLOCK_SIZE,
                      callback=None):
    """打开 Orbbec 麦克风音频流"""
    import sounddevice as sd

    # 尝试自动查找设备
    device_id = find_astra_mic()
    if device_id is not None:
        device_arg = device_id
    else:
        device_arg = device

    log.info("🎤 打开音频设备: %s | %dHz %dch", device_arg, samplerate, channels)

    stream = sd.InputStream(
        device=device_arg,
        samplerate=samplerate,
        channels=channels,
        dtype=DEFAULT_DTYPE,
        blocksize=blocksize,
        callback=callback,
    )
    return stream


# ────────────────────────────── 模式1: Record ──────────────────────────────


def mode_record(args):
    """录制音频到 WAV 文件"""
    import sounddevice as sd

    output = args.output or f"recording_{int(time.time())}.wav"
    duration = args.duration if args.duration > 0 else None  # None = 持续

    log.info("🎙  录制模式 | 输出: %s | 时长: %s", output,
             f"{duration}秒" if duration else "持续(按 Ctrl+C 停止)")

    audio_queue = queue.Queue()
    stop_event = threading.Event()

    def callback(indata, frames, time_info, status):
        if status:
            log.warning("音频状态: %s", status)
        audio_queue.put(indata.copy())

    stream = open_astra_stream(
        device=args.device,
        samplerate=args.samplerate,
        channels=args.channels,
        callback=callback,
    )

    with stream:
        log.info("🔴 开始录音...")
        frames = []
        start_time = time.time()

        while not stop_event.is_set():
            if duration and (time.time() - start_time) >= duration:
                break
            try:
                data = audio_queue.get(timeout=0.1)
                frames.append(data)
            except queue.Empty:
                continue

    elapsed = time.time() - start_time
    log.info("⏹  录音结束 | 共 %.1f 秒", elapsed)

    if not frames:
        log.warning("⚠ 没有录制到音频数据")
        return

    save_wav(output, frames, args.samplerate, args.channels)


# ────────────────────────────── 模式2: Listen (VAD 语音检测) ─────────────────


def rms(data):
    """计算音频帧的均方根(RMS)能量"""
    import numpy as np
    return np.sqrt(np.mean(data**2))


def mode_listen(args):
    """持续监听，检测到语音活动时自动录音并保存"""
    import numpy as np
    import sounddevice as sd

    output_template = args.output or "voice_cmd_{}.wav"
    log.info("👂 监听模式 | 门限: %.3f | 静音超时: %.1fs",
             args.threshold, args.silence_timeout)
    log.info("   等待语音中...按 Ctrl+C 退出")

    audio_queue = queue.Queue()
    stop_event = threading.Event()

    def callback(indata, frames, time_info, status):
        if status:
            log.warning("音频状态: %s", status)
        audio_queue.put(indata.copy())

    stream = open_astra_stream(
        device=args.device,
        samplerate=args.samplerate,
        channels=args.channels,
        callback=callback,
    )

    clip_count = 0
    with stream:
        while not stop_event.is_set():
            # ── 等待语音开始 ──
            buffer = []
            speech_started = False
            silence_frames = 0
            silence_max = int(args.silence_timeout * args.samplerate / DEFAULT_BLOCK_SIZE)

            while not stop_event.is_set():
                try:
                    data = audio_queue.get(timeout=0.1)
                except queue.Empty:
                    data = None

                if data is not None:
                    energy = rms(data)
                    if energy > args.threshold:
                        if not speech_started:
                            speech_started = True
                            log.info("🔊 检测到语音开始")
                        buffer.append(data)
                        silence_frames = 0
                    else:
                        if speech_started:
                            buffer.append(data)
                            silence_frames += 1
                            if silence_frames > silence_max:
                                log.info("🤫 语音结束 (静音超时)")
                                break
                else:
                    if speech_started:
                        silence_frames += 1
                        if silence_frames > silence_max:
                            break

            if speech_started and buffer:
                clip_count += 1
                output = output_template.format(clip_count)
                save_wav(output, buffer, args.samplerate, args.channels)
                log.info("💾 已保存: %s", output)
                log.info("   继续监听...")
            elif not stop_event.is_set():
                # 短暂停顿避免空转
                time.sleep(0.05)


# ────────────────────────────── 模式3: Stream ──────────────────────────────


def mode_stream(args):
    """持续音频流，实时打印音频能量"""
    import numpy as np
    import sounddevice as sd

    log.info("🌊 流模式 | 实时显示音频能量 (Ctrl+C 退出)")
    log.info("   ──── 数值越大表示声音越大 ────")

    stop_event = threading.Event()

    def callback(indata, frames, time_info, status):
        if status:
            log.warning("音频状态: %s", status)
        # 计算能量并显示柱状图
        energy = rms(indata)
        bar_len = int(energy * 200)
        bar = "█" * min(bar_len, 60)
        if bar:
            print(f"\r🔊 {energy:.4f} |{bar}", end="", flush=True)
        else:
            print(f"\r🔇 {energy:.4f} |", end="", flush=True)

    stream = open_astra_stream(
        device=args.device,
        samplerate=args.samplerate,
        channels=args.channels,
        callback=callback,
    )

    with stream:
        try:
            while not stop_event.is_set():
                time.sleep(0.1)
        except KeyboardInterrupt:
            stop_event.set()
            print()

    log.info("流模式已停止")


# ────────────────────────────── 通用工具 ──────────────────────────────


def save_wav(filepath, frames_list, samplerate, channels):
    """将音频帧列表保存为 WAV 文件"""
    import numpy as np

    if not frames_list:
        log.warning("无数据，跳过保存")
        return

    data = np.concatenate(frames_list, axis=0)

    # 如果是立体声，降混为单声道
    if channels == 2 and data.ndim > 1 and data.shape[1] >= 2:
        data = np.mean(data, axis=1, dtype=data.dtype)
        actual_channels = 1
    else:
        actual_channels = channels

    with wave.open(filepath, "wb") as wf:
        wf.setnchannels(actual_channels)
        wf.setsampwidth(2)  # int16 = 2 bytes
        wf.setframerate(samplerate)
        wf.writeframes(data.tobytes())

    duration = len(data) / samplerate
    log.info("✅ 已保存 %s (%.1f秒, %dHz, %dch, %dKB)",
             filepath, duration, samplerate, actual_channels,
             len(data.tobytes()) // 1024)


def list_devices():
    """列出所有音频输入设备"""
    devices = get_audio_devices()
    if not devices:
        log.warning("未找到任何音频输入设备")
        return

    log.info("可用的音频输入设备:")
    for i, d in enumerate(devices):
        marker = " ◀ 推荐" if ("astra" in d["name"].lower() or "pro" in d["name"].lower()) else ""
        log.info("  [%d] %s%s", d["index"], d["name"], marker)
        log.info("       %dch, %dHz", d["max_input_channels"], int(d["default_samplerate"]))


# ────────────────────────────── 主入口 ──────────────────────────────


def main():
    args = parse_args()

    # 快速检测
    try:
        import sounddevice as sd  # noqa: F401
    except ImportError:
        log.error("❌ 需要 sounddevice 库: pip3 install sounddevice")
        sys.exit(1)
    except OSError as e:
        log.error("❌ PortAudio 未安装: %s", e)
        log.error("   请运行: sudo apt-get install -y libportaudio2")
        sys.exit(1)

    # 如果没有指定设备且 --list 标记
    if args.mode == "list":
        list_devices()
        return

    log.info("🎤 Orbbec 麦克风捕获工具")
    log.info("─" * 45)

    try:
        if args.mode == "record":
            mode_record(args)
        elif args.mode == "listen":
            mode_listen(args)
        elif args.mode == "stream":
            mode_stream(args)
    except KeyboardInterrupt:
        log.info("")
        log.info("用户中断")
    except Exception as e:
        log.error("错误: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
