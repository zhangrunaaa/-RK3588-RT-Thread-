#!/usr/bin/env python3
"""
VITS 音色对比工具
=================
快速对比不同 sid（说话人）的语音效果，帮助挑选合适的音色。

用法:
    # 对比 sid=0,1,2,3,4,5
    python3 test/demo_tts_compare.py "你好，欢迎使用" --sids 0 1 2 3 4 5

    # 对比指定范围
    python3 test/demo_tts_compare.py "导航去图书馆" --range 0 10

    # 同时调节语速
    python3 test/demo_tts_compare.py "今天天气真好" --sids 0 5 10 --speed 1.2
"""

import sys
import os
import time
import argparse

_MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_MODEL_DIR, "vits-zh-hf-fanchen-C"))

import vits_tts
import sherpa_onnx
import numpy as np


def save_wav(filename, samples, sample_rate):
    try:
        from scipy.io.wavfile import write as wav_write
        samples_int16 = (np.array(samples) * 32767).astype(np.int16)
        wav_write(filename, sample_rate, samples_int16)
        return True
    except ImportError:
        pass
    import wave
    with wave.open(filename, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples_int16 = (np.array(samples) * 32767).astype(np.int16)
        wf.writeframes(samples_int16.tobytes())
    return True


def main():
    parser = argparse.ArgumentParser(
        description="VITS 音色对比 — 快速试听不同说话人 ID"
    )
    parser.add_argument("text", nargs="?", default=None,
                        help="要合成的文字")
    parser.add_argument("--sids", nargs="+", type=int, default=None,
                        help="要对比的 sid 列表，如 0 1 2 3")
    parser.add_argument("--range", nargs=2, type=int, default=None,
                        metavar=("START", "END"),
                        help="sid 范围（含头含尾），如 0 10")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="语速 (默认 1.0)")
    parser.add_argument("--output", "-o", default=None,
                        help="输出目录（默认 output_sound/compare/）")
    args = parser.parse_args()

    # ── 确定要对比的 sid 列表 ─────────────────────────────────────
    if args.sids:
        sid_list = args.sids
    elif args.range:
        sid_list = list(range(args.range[0], args.range[1] + 1))
    else:
        sid_list = [0, 1, 2, 3, 5, 10, 20, 50, 100, 150]

    text = args.text or "你好，欢迎使用智能语音导航助手。"
    speed = args.speed

    out_dir = args.output or os.path.join(_MODEL_DIR, "output_sound", "compare")
    os.makedirs(out_dir, exist_ok=True)

    # ── 加载引擎 ──────────────────────────────────────────────────
    print("=" * 55)
    print("  VITS 音色对比工具")
    print("=" * 55)
    print(f"  文字: {text}")
    print(f"  语速: {speed}")
    print(f"  对比 sid: {sid_list}")
    print(f"  输出: {out_dir}/")
    print()

    print("  🔄 加载引擎中 ...", end=" ", flush=True)
    t0 = time.time()
    engine = vits_tts._get_engine()
    print(f"完成 ({time.time() - t0:.2f}s)")
    print()

    # ── 逐个合成 ──────────────────────────────────────────────────
    results = []
    for i, sid in enumerate(sid_list):
        print(f"  [{i+1}/{len(sid_list)}] sid={sid:3d} ...", end=" ", flush=True)
        try:
            t1 = time.time()
            audio = engine.generate(text, sid=sid, speed=speed)
            t2 = time.time()

            duration = len(audio.samples) / audio.sample_rate
            fname = f"sid{sid:03d}_spd{speed}.wav"
            fpath = os.path.join(out_dir, fname)
            save_wav(fpath, audio.samples, audio.sample_rate)

            print(f"✅ {duration:.1f}s 音频 → {fname}")
            results.append((sid, fpath, t2 - t1, duration))
        except Exception as e:
            print(f"❌ 失败: {e}")

    # ── 汇总 ──────────────────────────────────────────────────────
    print()
    print("-" * 55)
    print(f"  共合成 {len(results)}/{len(sid_list)} 个音色")
    print(f"  文件保存在: {out_dir}/")
    print()

    # 表格
    print(f"  {'sid':>4} | {'文件':<28} | {'合成耗时':>8} | {'音频时长':>8}")
    print(f"  {'-'*4}-+-{'-'*28}-+-{'-'*8}-+-{'-'*8}")
    for sid, fpath, t_synth, t_audio in results:
        fname = os.path.basename(fpath)
        print(f"  {sid:>4} | {fname:<28} | {t_synth:>7.2f}s | {t_audio:>7.2f}s")

    print()
    print("  💡 提示: 用 --sids 或 --range 参数指定要对比的音色")

    # 推荐
    best_idx = None
    for i, (sid, _, _, _) in enumerate(results):
        if 0 <= sid <= 10:
            best_idx = i
    if best_idx is not None:
        print(f"  💡 推荐: sid={results[best_idx][0]}（默认，标准女声）")
    print("=" * 55)


if __name__ == "__main__":
    main()
