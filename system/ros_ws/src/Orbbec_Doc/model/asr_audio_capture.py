#!/usr/bin/env python3
"""
音频录制 + ASR 语音识别工具
录制麦克风音频并自动进行语音转文字

用法:
  python3 asr_audio_capture.py                         # 录制并识别 (默认 5 秒)
  python3 asr_audio_capture.py -d 3                     # 录制 3 秒
  python3 asr_audio_capture.py -o my_speech.wav         # 保存录音
  python3 asr_audio_capture.py --continuous             # 持续监听模式
"""

import argparse
import logging
import os
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np

os.environ["GLOG_minloglevel"] = "2"

from asr import create_recognizer, decode_file, DEFAULT_MODEL_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("asr_capture")


def record_audio(
    duration: float = 5.0,
    sample_rate: int = 16000,
    output_path: Optional[str] = None,
) -> str:
    """
    录制麦克风音频，保存为 WAV 文件。

    Args:
        duration: 录制时长 (秒)
        sample_rate: 采样率
        output_path: 输出路径，None 则使用临时文件

    Returns:
        WAV 文件路径
    """
    try:
        import pyaudio
    except ImportError:
        logger.error("需要 pyaudio: pip install pyaudio")
        sys.exit(1)

    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix=".wav", prefix="asr_")
        os.close(fd)

    p = pyaudio.PyAudio()

    # 查找输入设备
    device_count = p.get_device_count()
    input_device = None
    for i in range(device_count):
        info = p.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0 and (
            "sysdefault" in info["name"].lower()
            or "default" in info["name"].lower()
            or "ac108" in info["name"].lower()
        ):
            input_device = i
            break
    if input_device is None:
        # 默认使用第一个输入设备
        for i in range(device_count):
            info = p.get_device_info_by_index(i)
            if info["maxInputChannels"] > 0:
                input_device = i
                break

    device_info = p.get_device_info_by_index(input_device) if input_device is not None else None
    logger.info(
        f"录音设备: {device_info['name'] if device_info else '默认'}"
        f" (采样率: {sample_rate}Hz, 时长: {duration}s)"
    )

    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=sample_rate,
        input=True,
        input_device_index=input_device,
        frames_per_buffer=1024,
    )

    frames = []
    total_samples = int(sample_rate * duration)
    samples_read = 0

    # 显示倒计时
    print()
    print(f"🎤 录音中... ({duration:.0f} 秒)")
    last_second = -1

    while samples_read < total_samples:
        chunk = 1024
        data = stream.read(chunk, exception_on_overflow=False)
        frames.append(data)
        samples_read += chunk

        current_second = int(samples_read / sample_rate)
        if current_second != last_second and current_second <= duration:
            remain = duration - current_second
            bar = "█" * current_second + "░" * int(remain)
            sys.stdout.write(f"\r  {bar} {current_second}/{duration:.0f}s")
            sys.stdout.flush()
            last_second = current_second

    print("\n✅ 录音完成")

    stream.stop_stream()
    stream.close()
    p.terminate()

    # 保存 WAV
    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(frames))

    file_size = Path(output_path).stat().st_size / 1024
    logger.info(f"保存: {output_path} ({file_size:.0f} KB)")
    return output_path


def continuous_listen(
    recognizer,
    silence_timeout: float = 1.5,
    min_utterance_duration: float = 0.5,
    max_utterance_duration: float = 30.0,
):
    """
    持续监听模式 - 自动检测说话并识别。

    Args:
        recognizer: OnlineRecognizer 实例
        silence_timeout: 静音超时 (秒)，超过此时间认为一句话结束
        min_utterance_duration: 最短语音时长
        max_utterance_duration: 最长语音时长
    """
    try:
        import pyaudio
    except ImportError:
        logger.error("需要 pyaudio: pip install pyaudio")
        sys.exit(1)

    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 16000
    CHUNK = int(RATE * 0.2)  # 200ms 块

    # 简单的 VAD (基于能量检测)
    ENERGY_THRESHOLD = 500

    p = pyaudio.PyAudio()
    stream = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )

    logger.info("🎤 持续监听模式启动")
    logger.info("  检测到语音自动开始录制，检测到静音自动停止")
    logger.info(f"  静音超时: {silence_timeout}s")
    logger.info("  按 Ctrl+C 退出")
    print("─" * 55)

    utterance_count = 0
    is_speaking = False
    silence_frames = 0
    frames = []
    silence_frames_needed = int(silence_timeout / 0.2)

    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            samples = np.frombuffer(data, dtype=np.int16)
            energy = np.abs(samples).mean()

            if energy > ENERGY_THRESHOLD:
                if not is_speaking:
                    is_speaking = True
                    frames = []
                    sys.stdout.write("\n🎯 检测到语音... ")
                    sys.stdout.flush()
                frames.append(data)
                silence_frames = 0
            else:
                if is_speaking:
                    frames.append(data)
                    silence_frames += 1
                    if silence_frames >= silence_frames_needed:
                        # 一句话结束，处理
                        utterance_count += 1
                        duration = len(frames) * 0.2

                        if duration >= min_utterance_duration:
                            # 保存临时 WAV 并识别
                            fd, tmp_path = tempfile.mkstemp(suffix=".wav")
                            os.close(fd)
                            with wave.open(tmp_path, "wb") as wf:
                                wf.setnchannels(1)
                                wf.setsampwidth(2)
                                wf.setframerate(RATE)
                                wf.writeframes(b"".join(frames))

                            text = decode_file(recognizer, tmp_path)
                            print(f"  [{utterance_count}] {text}")

                            try:
                                os.unlink(tmp_path)
                            except OSError:
                                pass
                        else:
                            print("  (语音过短，忽略)")

                        frames = []
                        is_speaking = False
                        silence_frames = 0
                        print()

    except KeyboardInterrupt:
        print("\n")
        logger.info(f"共识别 {utterance_count} 段语音")
        logger.info("监听结束")

    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="音频录制 + RK3588 ASR 语音识别工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s                              # 录制 5 秒并识别
  %(prog)s -d 3                          # 录制 3 秒
  %(prog)s -o speech.wav                 # 保存录音文件
  %(prog)s --continuous                  # 持续监听模式
  %(prog)s -m /path/to/model             # 指定模型
        """,
    )
    parser.add_argument(
        "-d", "--duration",
        type=float,
        default=5.0,
        help="录音时长 (秒)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="保存录音到文件",
    )
    parser.add_argument(
        "-m", "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
        help="模型目录路径",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="持续监听模式 (自动检测说话起止)",
    )
    parser.add_argument(
        "--silence-timeout",
        type=float,
        default=1.5,
        help="持续监听时，静音多少秒认为一句话结束 (默认: 1.5)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.continuous:
        recognizer = create_recognizer(model_dir=args.model_dir)
        continuous_listen(recognizer, silence_timeout=args.silence_timeout)
        return

    # 录制并识别
    wav_path = record_audio(
        duration=args.duration,
        output_path=args.output,
    )

    recognizer = create_recognizer(model_dir=args.model_dir)
    print()
    text = decode_file(recognizer, wav_path)
    print(f"\n📝 识别结果: {text}")
    print()

    # 非用户指定输出文件时清理临时文件
    if args.output is None:
        try:
            Path(wav_path).unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
