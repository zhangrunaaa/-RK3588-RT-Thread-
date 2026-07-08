#!/usr/bin/env python3
"""
RK3588 NPU 加速的语音识别 (ASR) 工具
基于 sherpa-onnx + RKNN，使用预转换的 Zipformer 流式模型

使用方法:
  python3 asr.py test.wav                    # 识别单个音频文件
  python3 asr.py test1.wav test2.wav         # 识别多个音频文件
  python3 asr.py -m /path/to/model test.wav   # 指定模型路径
  python3 asr.py --mic                         # 麦克风实时识别
"""

import argparse
import logging
import os
import sys
import time
import wave
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# 抑制 RKNN SetCoreMask 警告
os.environ["GLOG_minloglevel"] = "2"

import sherpa_onnx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("asr")

# ─── 默认模型路径 ───────────────────────────────────────────────
DEFAULT_MODEL_DIR = Path(__file__).parent / "sherpa-onnx-rk3588-streaming-zipformer-bilingual-zh-en-2023-02-20"


def create_recognizer(
    model_dir: str = str(DEFAULT_MODEL_DIR),
    num_threads: int = 1,
    provider: str = "rknn",
    decoding_method: str = "greedy_search",
) -> sherpa_onnx.OnlineRecognizer:
    """
    创建 RKNN 加速的 OnlineRecognizer 实例。

    Args:
        model_dir: 模型目录，包含 encoder.rknn, decoder.rknn, joiner.rknn, tokens.txt
        num_threads: NPU 核数 (1=自动, 0=核0, -1=核1, -2=核2, -3=核0+1, -4=全核)
        provider: 推理后端 (rknn/cpu)
        decoding_method: 解码方法 (greedy_search/modified_beam_search)

    Returns:
        配置好的 OnlineRecognizer 实例
    """
    model_dir = Path(model_dir)

    # 验证模型文件
    required_files = ["encoder.rknn", "decoder.rknn", "joiner.rknn", "tokens.txt"]
    for f in required_files:
        path = model_dir / f
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在: {path}")

    logger.info(f"加载模型: {model_dir}")
    logger.info(f"  推理后端: {provider}")
    logger.info(f"  NPU 核数: {num_threads}")

    t0 = time.time()
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(model_dir / "tokens.txt"),
        encoder=str(model_dir / "encoder.rknn"),
        decoder=str(model_dir / "decoder.rknn"),
        joiner=str(model_dir / "joiner.rknn"),
        num_threads=num_threads,
        provider=provider,
        decoding_method=decoding_method,
        sample_rate=16000,
        feature_dim=80,
    )
    elapsed = time.time() - t0
    logger.info(f"模型加载完成 ({elapsed:.2f}s)")
    return recognizer


def read_wave(wave_path: str) -> Tuple[np.ndarray, int]:
    """
    读取 WAV 文件，转换为 float32 [-1, 1] 格式。

    Args:
        wave_path: WAV 文件路径

    Returns:
        (samples_float32, sample_rate)
    """
    with wave.open(wave_path) as f:
        assert f.getnchannels() == 1, f"仅支持单声道音频，当前: {f.getnchannels()} 声道"
        assert f.getsampwidth() == 2, f"仅支持 16-bit 音频，当前: {f.getsampwidth()*8}-bit"

        samples = f.readframes(f.getnframes())
        samples_int16 = np.frombuffer(samples, dtype=np.int16)
        samples_float32 = samples_int16.astype(np.float32) / 32768.0

        return samples_float32, f.getframerate()


def decode_file(
    recognizer: sherpa_onnx.OnlineRecognizer,
    wave_path: str,
) -> str:
    """
    识别单个 WAV 文件并返回文本。

    Args:
        recognizer: OnlineRecognizer 实例
        wave_path: WAV 文件路径

    Returns:
        识别文本
    """
    samples, sample_rate = read_wave(wave_path)
    duration = len(samples) / sample_rate

    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, samples)

    # 尾部填充，确保尾部语音也被识别
    tail_padding = np.zeros(int(0.66 * sample_rate), dtype=np.float32)
    stream.accept_waveform(sample_rate, tail_padding)
    stream.input_finished()

    # 流式解码循环
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)

    result = recognizer.get_result(stream).strip()
    logger.info(f"  [{Path(wave_path).name}] ({duration:.1f}s) → {result}")
    return result


def decode_files(
    recognizer: sherpa_onnx.OnlineRecognizer,
    wave_paths: List[str],
) -> List[str]:
    """
    批量识别多个 WAV 文件。

    Args:
        recognizer: OnlineRecognizer 实例
        wave_paths: WAV 文件路径列表

    Returns:
        识别文本列表
    """
    # 并行加载所有音频
    all_samples = []
    total_duration = 0.0

    for path in wave_paths:
        samples, sr = read_wave(path)
        duration = len(samples) / sr
        total_duration += duration
        all_samples.append((samples, sr, duration))

    logger.info(f"开始解码 {len(wave_paths)} 个文件 (总时长: {total_duration:.1f}s)...")

    t0 = time.time()
    streams = []

    for samples, sr, _ in all_samples:
        s = recognizer.create_stream()
        s.accept_waveform(sr, samples)
        tail = np.zeros(int(0.66 * sr), dtype=np.float32)
        s.accept_waveform(sr, tail)
        s.input_finished()
        streams.append(s)

    # 批量解码
    while True:
        ready = [s for s in streams if recognizer.is_ready(s)]
        if not ready:
            break
        recognizer.decode_streams(ready)

    results = [recognizer.get_result(s).strip() for s in streams]
    elapsed = time.time() - t0
    rtf = elapsed / total_duration if total_duration > 0 else 0

    logger.info(f"解码完成 ({elapsed:.2f}s, RTF={rtf:.3f})")

    for path, text in zip(wave_paths, results):
        logger.info(f"  {Path(path).name}: {text}")

    return results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RK3588 NPU 加速语音识别 (ASR) 工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s test.wav                         # 识别单个文件
  %(prog)s file1.wav file2.wav              # 识别多个文件
  %(prog)s -m /path/to/model test.wav       # 指定模型目录
  %(prog)s --list-models                    # 列出可用的模型
        """,
    )
    parser.add_argument(
        "-m", "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
        help=f"模型目录路径 (默认: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=1,
        help="NPU 核数 (1=自动, 0=核0, -1=核1, -2=核2, -3=核0+1, -4=全核)",
    )
    parser.add_argument(
        "--provider",
        default="rknn",
        choices=["rknn", "cpu"],
        help="推理后端 (默认: rknn)",
    )
    parser.add_argument(
        "--decoding-method",
        default="greedy_search",
        choices=["greedy_search", "modified_beam_search"],
        help="解码方法 (默认: greedy_search)",
    )
    parser.add_argument(
        "--mic",
        action="store_true",
        help="使用麦克风实时识别 (需安装 pyaudio)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="列出可用的模型",
    )
    parser.add_argument(
        "wav_files",
        nargs="*",
        help="要识别的 WAV 文件",
    )
    return parser.parse_args(argv)


def list_models():
    """列出模型目录中可用的预训练模型"""
    models_dir = Path(__file__).parent
    for d in sorted(models_dir.iterdir()):
        if d.is_dir() and (d / "tokens.txt").exists():
            rknn_files = list(d.glob("*.rknn"))
            wav_count = len(list(d.glob("test_wavs/*.wav")))
            print(f"  {d.name}/")
            print(f"    模型文件: {', '.join(f.name for f in rknn_files)}")
            if wav_count:
                print(f"    测试音频: {wav_count} 个")
            print()
    print(f"默认模型: {DEFAULT_MODEL_DIR.name}")


def mic_realtime(recognizer):
    """使用麦克风实时语音识别 (需要 pyaudio)"""
    try:
        import pyaudio
    except ImportError:
        logger.error("实时麦克风输入需要 pyaudio: pip install pyaudio")
        sys.exit(1)

    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 16000
    CHUNK = int(RATE * 0.4)  # 400ms 每块

    audio = pyaudio.PyAudio()
    stream = audio.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )

    logger.info("麦克风实时识别启动 (按 Ctrl+C 停止)")
    logger.info(f"模型: {args.model_dir}")
    logger.info("─" * 50)

    # 创建流式识别流
    s = recognizer.create_stream()
    tail_length = int(0.5 * RATE)
    buffer = []
    utterance_count = 0

    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            s.accept_waveform(RATE, samples)

            while recognizer.is_ready(s):
                recognizer.decode_stream(s)

            text = recognizer.get_result(s).strip()
            if text:
                sys.stdout.write(f"\r当前识别: {text}")
                sys.stdout.flush()

            # 端点检测：检测到静音时输出一句话
            if recognizer.is_endpoint(s):
                result = recognizer.get_result_all(s)
                if result.text.strip():
                    utterance_count += 1
                    print()
                    logger.info(f"[{utterance_count}] {result.text.strip()}")
                recognizer.reset(s)

    except KeyboardInterrupt:
        print()
        # 处理最后一段
        tail = np.zeros(tail_length, dtype=np.float32)
        s.accept_waveform(RATE, tail)
        s.input_finished()
        while recognizer.is_ready(s):
            recognizer.decode_stream(s)
        result = recognizer.get_result(s).strip()
        if result:
            utterance_count += 1
            logger.info(f"[{utterance_count}] {result}")

        logger.info(f"共识别 {utterance_count} 段")
        logger.info("识别结束")

    finally:
        stream.stop_stream()
        stream.close()
        audio.terminate()


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)

    if args.list_models:
        list_models()
        return

    if args.mic:
        recognizer = create_recognizer(
            model_dir=args.model_dir,
            num_threads=args.num_threads,
            provider=args.provider,
            decoding_method=args.decoding_method,
        )
        mic_realtime(recognizer)
        return

    if not args.wav_files:
        logger.warning("请指定 WAV 文件 (使用 -h 查看帮助)")
        print()
        # 用 test_wavs 演示
        test_dir = Path(args.model_dir) / "test_wavs"
        if test_dir.exists():
            wavs = sorted(test_dir.glob("*.wav"))
            if wavs:
                logger.info(f"未指定文件，使用测试音频演示: {test_dir}")
                args.wav_files = [str(w) for w in wavs]

    if not args.wav_files:
        logger.error("未找到 WAV 文件")
        sys.exit(1)

    recognizer = create_recognizer(
        model_dir=args.model_dir,
        num_threads=args.num_threads,
        provider=args.provider,
        decoding_method=args.decoding_method,
    )

    if len(args.wav_files) == 1:
        text = decode_file(recognizer, args.wav_files[0])
        print(f"\n识别结果: {text}")
    else:
        results = decode_files(recognizer, args.wav_files)
        print("\n全部识别结果:")
        for path, text in zip(args.wav_files, results):
            print(f"  {Path(path).name}: {text}")


if __name__ == "__main__":
    main()
