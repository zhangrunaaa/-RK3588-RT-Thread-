#!/usr/bin/env python3
"""
VITS TTS 保存录音 Demo
=====================
输入一段文字 → 本地 VITS 模型合成语音 → 保存为 WAV 文件 → 打印用时

用法:
    # 默认文本
    python3 test/demo_tts_save.py

    # 自定义文本
    python3 test/demo_tts_save.py "你好，欢迎使用智能导航助手"

    # 指定输出文件名和说话人音色
    python3 test/demo_tts_save.py "今天天气真好" --output my_voice.wav --sid 5 --speed 1.2
"""

import sys
import os
import time
import argparse

# ── 路径设置 ───────────────────────────────────────────────────────────
_MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_MODEL_DIR, "vits-zh-hf-fanchen-C"))

import vits_tts
import sherpa_onnx
import numpy as np


def save_wav(filename: str, samples, sample_rate: int):
    """将 PCM float32 音频保存为 WAV 文件。"""
    try:
        from scipy.io.wavfile import write as wav_write
        # float32 [-1, 1] → int16
        samples_int16 = (np.array(samples) * 32767).astype(np.int16)
        wav_write(filename, sample_rate, samples_int16)
        return True
    except ImportError:
        pass

    # 纯标准库方案（无 scipy 时使用 wave + struct）
    import struct
    import wave
    with wave.open(filename, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        samples_int16 = (np.array(samples) * 32767).astype(np.int16)
        wf.writeframes(samples_int16.tobytes())
    return True


def main():
    parser = argparse.ArgumentParser(
        description="VITS TTS 保存录音 Demo — 文字转语音并保存为 WAV"
    )
    parser.add_argument("text", nargs="?", default=None,
                        help="要合成的文字（默认使用示例文本）")
    parser.add_argument("--output", "-o", default=None,
                        help="输出 WAV 文件路径（默认 output_sound/ 下自动命名）")
    parser.add_argument("--sid", type=int, default=0,
                        help="说话人 ID (0-186, 默认 0)")
    parser.add_argument("--speed", type=float, default=1.4,
                        help="语速 (默认 1.4, >1 加快, <1 放慢)")
    parser.add_argument("--noise-scale", type=float, default=None,
                        help="声音随机度 (0-1, 默认 0.667, 越大越有感情)")
    parser.add_argument("--noise-scale-w", type=float, default=None,
                        help="韵律变化度 (0-1, 默认 0.8, 越大起伏越大)")
    parser.add_argument("--length-scale", type=float, default=None,
                        help="整体语速 (默认 1.0, >1 更慢更清晰, <1 更快)")
    args = parser.parse_args()

    # ── 输入文字 ────────────────────────────────────────────────────
    text = args.text or "你好，欢迎使用智能语音导航助手。正在为您规划去食堂的路线，全程约五百米，预计需要八分钟。"

    # ── 输出路径 ────────────────────────────────────────────────────
    if args.output:
        output_path = args.output
    else:
        out_dir = os.path.join(_MODEL_DIR, "output_sound")
        os.makedirs(out_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(out_dir, f"tts_{timestamp}.wav")

    # ── 引擎加载 ────────────────────────────────────────────────────
    print("=" * 55)
    print("  VITS TTS 离线语音合成 — 保存录音 Demo")
    print("=" * 55)
    print(f"  文字: {text}")
    print(f"  说话人: sid={args.sid} | 语速: {args.speed}")
    if any(x is not None for x in (args.noise_scale, args.noise_scale_w, args.length_scale)):
        print(f"  noise_scale={args.noise_scale or 0.667} | "
              f"noise_scale_w={args.noise_scale_w or 0.8} | "
              f"length_scale={args.length_scale or 1.0}")
    print(f"  输出: {output_path}")
    print()

    t_load_start = time.time()
    try:
        if args.noise_scale is not None or args.noise_scale_w is not None or args.length_scale is not None:
            # 自定义 VITS 参数 → 创建独立引擎（不干扰单例）
            ns = args.noise_scale if args.noise_scale is not None else 0.667
            nsw = args.noise_scale_w if args.noise_scale_w is not None else 0.8
            ls_ = args.length_scale if args.length_scale is not None else 1.0
            vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=vits_tts._MODEL_PATH,
                tokens=vits_tts._TOKENS_PATH,
                lexicon=vits_tts._LEXICON_PATH,
                dict_dir=vits_tts._DICT_DIR,
                noise_scale=ns, noise_scale_w=nsw, length_scale=ls_,
            )
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                vits=vits_cfg, num_threads=4, provider="cpu",
            )
            tts_cfg = sherpa_onnx.OfflineTtsConfig(
                model=model_cfg, max_num_sentences=1, silence_scale=0.2,
            )
            engine = sherpa_onnx.OfflineTts(tts_cfg)
        else:
            engine = vits_tts._get_engine()
    except Exception as e:
        print(f"❌ 引擎加载失败: {e}")
        sys.exit(1)
    t_load_end = time.time()
    print(f"  ✅ 引擎加载: {t_load_end - t_load_start:.3f} 秒")
    print()

    # ── 合成 ────────────────────────────────────────────────────────
    print("  🔄 合成中 ...")
    t_synth_start = time.time()
    try:
        audio = engine.generate(text, sid=args.sid, speed=args.speed)
    except Exception as e:
        print(f"❌ 合成失败: {e}")
        sys.exit(1)
    t_synth_end = time.time()

    samples = audio.samples
    sample_rate = audio.sample_rate
    audio_duration = len(samples) / sample_rate
    synth_time = t_synth_end - t_synth_start
    rtf = synth_time / audio_duration if audio_duration > 0 else 0

    print(f"  ✅ 合成完成")
    print(f"     音频时长: {audio_duration:.2f} 秒")
    print(f"     合成耗时: {synth_time:.3f} 秒")
    print(f"     RTF:      {rtf:.3f}x ({'快于实时' if rtf < 1 else '慢于实时'})")

    if not samples:
        print("❌ 合成结果为空")
        sys.exit(1)

    # ── 保存 ────────────────────────────────────────────────────────
    print(f"\n  💾 保存中 ...")
    t_save_start = time.time()
    try:
        save_wav(output_path, samples, sample_rate)
    except Exception as e:
        print(f"❌ 保存失败: {e}")
        sys.exit(1)
    t_save_end = time.time()

    file_size = os.path.getsize(output_path)
    print(f"  ✅ 保存完成")
    print(f"     文件: {output_path}")
    print(f"     大小: {file_size / 1024:.1f} KB")
    print(f"     保存耗时: {t_save_end - t_save_start:.3f} 秒")

    # ── 总用时 ──────────────────────────────────────────────────────
    total = (t_synth_end - t_load_start) + (t_save_end - t_save_start)
    print()
    print(f"  ⏱  总用时: {total:.3f} 秒（不含引擎加载: {synth_time + (t_save_end - t_save_start):.3f} 秒）")
    print(f"  🔊 录音已保存至: {output_path}")
    print("=" * 55)


if __name__ == "__main__":
    main()
