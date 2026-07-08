#!/usr/bin/env python3
"""
流式语音识别 ROS 2 节点 — Streaming ASR Node for ROS 2 Foxy

基于 sherpa-onnx + RKNN NPU，在 Radxa ROCK 5B (RK3588) 上实现实时语音转文字。

从麦克风采集音频流，实时解码并发布识别结果到 ROS 2 话题。

音频后端使用 sounddevice（与 scripts/audio_capture.py 一致）。

切句策略（双保险）:
  1. sherpa-onnx 内置端点检测 (is_endpoint) — 快速切句
  2. 能量 VAD 静音超时 (默认 2s) — 兜底切句，避免两句话连在一起

Published Topics:
    /asr/partial   (std_msgs/String)  — 实时部分识别文本（逐句递增）
    /asr/utterance (std_msgs/String)  — 完整语句（端点检测/静音超时后输出）
    /asr/info      (std_msgs/String)  — 节点状态/诊断信息

Parameters:
    model_dir       (str)   — 模型目录路径 (默认: sherpa-onnx-rk3588-...)
    num_threads     (int)   — NPU 核数 (1=自动, 0=核0, -1=核1, -2=核2, -3=核0+1, -4=全核)
    provider        (str)   — 推理后端 (rknn / cpu)
    decoding_method (str)   — 解码方法 (greedy_search / modified_beam_search)
    sample_rate     (int)   — 采样率 (默认 16000 Hz)
    chunk_ms        (int)   — 每块音频时长毫秒 (默认 200 ms)
    mic_device_idx  (int)   — 指定麦克风设备索引 (-1=自动选择)
    silence_timeout (float) — 静音超时秒数，超过则自动切句 (默认 2.0)
    vad_threshold   (int)   — VAD 能量门限 (0-32768, 默认 500)

用法:
    # 直接运行 (自动从 model/.venv 加载 sherpa-onnx + sounddevice)
    python3 asr_node.py

    # 带参数覆盖
    python3 asr_node.py --ros-args \
        -p model_dir:=/path/to/model \
        -p num_threads:=-4 \
        -p decoding_method:=modified_beam_search \
        -p silence_timeout:=3.0
"""

import sys
import os
import threading
import time

# ── Auto-load sherpa-onnx + sounddevice from model/.venv ────────────
# 这样无需手动 source 虚拟环境，ROS 2 启动时自动找到所有依赖
_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
_VENV_SITE = os.path.join(
    _MODEL_DIR, ".venv", "lib",
    f"python{sys.version_info.major}.{sys.version_info.minor}",
    "site-packages",
)
if os.path.isdir(_VENV_SITE) and _VENV_SITE not in sys.path:
    sys.path.insert(0, _VENV_SITE)

# 抑制 RKNN 的 GLOG 警告
os.environ.setdefault("GLOG_minloglevel", "2")

import numpy as np
import sounddevice as sd
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import sherpa_onnx

# ── 音频滤波器 (可选，需要 scipy) ──────────────────────────────────
_FILTER_AVAILABLE = False
try:
    from scipy import signal as _sig

    _FILTER_AVAILABLE = True
except ImportError:
    pass


class StreamingASRNode(Node):
    """流式语音识别节点

    从麦克风采集音频流，通过 sherpa-onnx 进行实时语音识别，
    发布部分结果和完整语句到 ROS 2 话题。

    切句方式:
      1. sherpa-onnx 内置端点检测 (is_endpoint)
      2. 能量 VAD 静音超时 (silence_timeout 秒无语音则强制切句)
    """

    def __init__(self):
        super().__init__("asr_node")

        # ── 声明 ROS 2 参数 ──────────────────────────────────────
        default_model_dir = os.path.join(
            _MODEL_DIR,
            "sherpa-onnx-rk3588-streaming-zipformer-bilingual-zh-en-2023-02-20",
        )
        self.declare_parameter("model_dir", default_model_dir)
        self.declare_parameter("num_threads", 1)
        self.declare_parameter("provider", "rknn")
        self.declare_parameter("decoding_method", "greedy_search")
        self.declare_parameter("sample_rate", 16000)
        self.declare_parameter("chunk_ms", 200)
        self.declare_parameter("mic_device_idx", -1)
        self.declare_parameter("silence_timeout", 2.0)
        self.declare_parameter("vad_threshold", 500)
        self.declare_parameter("filter_enable", True)
        self.declare_parameter("filter_low", 100)
        self.declare_parameter("filter_high", 4000)

        model_dir = self.get_parameter("model_dir").value
        num_threads = self.get_parameter("num_threads").value
        provider = self.get_parameter("provider").value
        dec_method = self.get_parameter("decoding_method").value
        self._sample_rate = int(self.get_parameter("sample_rate").value)
        chunk_ms = int(self.get_parameter("chunk_ms").value)
        self._chunk_frames = int(self._sample_rate * chunk_ms / 1000)
        self._silence_timeout = float(self.get_parameter("silence_timeout").value)
        self._vad_threshold = int(self.get_parameter("vad_threshold").value)
        # 连续几块静音算超时
        self._silence_chunks_max = int(self._silence_timeout / (chunk_ms / 1000))

        # ── 语音带通滤波器 (仅保留人声频率范围) ────────────────
        self._filter_enable = self.get_parameter("filter_enable").value
        self._filter_sos = None
        if self._filter_enable and _FILTER_AVAILABLE:
            filter_low = int(self.get_parameter("filter_low").value)
            filter_high = int(self.get_parameter("filter_high").value)
            nyquist = self._sample_rate / 2
            self._filter_sos = _sig.butter(
                N=4,
                Wn=[filter_low / nyquist, filter_high / nyquist],
                btype="band",
                output="sos",
            )
            self.get_logger().info(
                f"🔊 带通滤波器: {filter_low}-{filter_high} Hz (scipy)"
            )
        elif self._filter_enable and not _FILTER_AVAILABLE:
            self.get_logger().warn("scipy 未安装，滤波器已禁用")
        else:
            self.get_logger().info("🔊 滤波器已禁用")

        # mic_device_idx: -1 表示自动选择
        self._mic_device = self.get_parameter("mic_device_idx").value
        if self._mic_device < 0:
            self._mic_device = None

        # ── 创建话题发布器 ────────────────────────────────────────
        self._pub_partial = self.create_publisher(String, "/asr/partial", 10)
        self._pub_utterance = self.create_publisher(String, "/asr/utterance", 10)
        self._pub_info = self.create_publisher(String, "/asr/info", 10)

        # ── 加载模型 ──────────────────────────────────────────────
        self._recognizer = None
        self._running = False
        self._utterance_count = 0
        self._last_partial = ""  # 上次发布的部分结果，避免重复发布
        self._silence_chunks = 0  # 连续静音块计数

        self._load_model(model_dir, num_threads, provider, dec_method)

        # ── 启动识别线程 ──────────────────────────────────────────
        self._thread = None
        self.start()

    # ───────────────────────── 模型加载 ─────────────────────────────

    def _load_model(self, model_dir, num_threads, provider, dec_method):
        """加载 sherpa-onnx OnlineRecognizer (RKNN NPU 加速)"""
        self.get_logger().info(f"加载 ASR 模型: {model_dir}")

        # 验证模型文件完整性
        for fname in ("encoder.rknn", "decoder.rknn", "joiner.rknn", "tokens.txt"):
            path = os.path.join(model_dir, fname)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"模型文件缺失: {path}")

        t0 = time.time()
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=os.path.join(model_dir, "tokens.txt"),
            encoder=os.path.join(model_dir, "encoder.rknn"),
            decoder=os.path.join(model_dir, "decoder.rknn"),
            joiner=os.path.join(model_dir, "joiner.rknn"),
            num_threads=num_threads,
            provider=provider,
            decoding_method=dec_method,
            sample_rate=self._sample_rate,
            feature_dim=80,
        )
        elapsed = time.time() - t0

        self.get_logger().info(
            f"模型加载完成 ({elapsed:.2f}s) | "
            f"provider={provider} num_threads={num_threads} "
            f"decoding={dec_method}"
        )
        self._publish_info(
            f"模型加载完成 ({elapsed:.2f}s) | "
            f"provider={provider} num_threads={num_threads} "
            f"decoding={dec_method}"
        )

    # ───────────────────────── 控制接口 ─────────────────────────────

    def start(self):
        """启动语音识别音频线程"""
        if self._running:
            self.get_logger().warn("ASR 已在运行中")
            return
        self._running = True
        self._thread = threading.Thread(target=self._audio_loop, daemon=True)
        self._thread.start()
        self.get_logger().info("🎤 流式语音识别已启动")
        self._publish_info("流式语音识别已启动")

    def stop(self):
        """停止语音识别音频线程"""
        self._running = False
        self.get_logger().info("🛑 流式语音识别已停止")
        self._publish_info("流式语音识别已停止")

    # ───────────────────────── 发布辅助 ─────────────────────────────

    def _publish_info(self, text):
        msg = String()
        msg.data = f"[{time.strftime('%H:%M:%S')}] {text}"
        self._pub_info.publish(msg)

    # ───────────────────── 设备选择 ─────────────────────────────────

    def _find_input_device(self):
        """选择最佳麦克风输入设备

        优先查找名称含 astra / pro / orbbec 的设备，
        否则返回第一个可用输入设备。
        """
        devices = sd.query_devices()
        candidates = []

        for i, dev in enumerate(devices):
            if dev["max_input_channels"] > 0:
                name = dev["name"].lower()
                score = 0
                if "astra" in name or "orbbec" in name:
                    score = 2
                elif "pro" in name:
                    score = 1
                candidates.append((score, i, dev))

        if not candidates:
            raise OSError("未找到可用的麦克风输入设备")

        # 按评分降序，优先 Orbbec 设备
        candidates.sort(key=lambda x: -x[0])
        best_score, best_idx, best_dev = candidates[0]
        return best_idx, best_dev

    # ───────────────────── 切句（静音超时触发） ─────────────────────

    def _flush_utterance(self, rec_stream):
        """强制将当前识别结果作为完整语句输出并重置流"""
        result = self._recognizer.get_result(rec_stream).strip()
        if result:
            self._utterance_count += 1
            self.get_logger().info(f"[{self._utterance_count}] {result}")
            msg = String()
            msg.data = result
            self._pub_utterance.publish(msg)

        self._recognizer.reset(rec_stream)
        self._last_partial = ""
        self._silence_chunks = 0

    # ───────────────────── 音频采集与识别循环 ───────────────────────

    def _audio_loop(self):
        """主循环: 采集音频 → 送入识别器 → 发布结果"""
        rec_stream = None
        tail_frames = int(self._sample_rate * 0.5)  # 500ms 尾部填充

        try:
            # 选择麦克风设备
            device_idx = self._mic_device
            if device_idx is None:
                device_idx, dev_info = self._find_input_device()
            else:
                dev_info = sd.query_devices(device_idx)

            self.get_logger().info(
                f"音频设备: {dev_info['name']} "
                f"(idx={device_idx}, sr={dev_info['default_samplerate']:.0f} Hz)"
            )
            self.get_logger().info(
                f"VAD 门限={self._vad_threshold}  "
                f"静音超时={self._silence_timeout}s "
                f"(约 {self._silence_chunks_max} 块)"
            )

            # 创建 sherpa-onnx 流
            rec_stream = self._recognizer.create_stream()

            self.get_logger().info("🎤 正在监听... (按 Ctrl+C 停止)")
            self._publish_info("正在监听...")

            # 打开 sounddevice InputStream (阻塞模式)
            with sd.InputStream(
                device=device_idx,
                samplerate=self._sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self._chunk_frames,
            ) as stream:
                while self._running and rclpy.ok():
                    # 1. 读取一块音频
                    data, overflowed = stream.read(self._chunk_frames)
                    samples_int16 = data.flatten()

                    if overflowed:
                        self.get_logger().warn("音频溢出")

                    # 2. VAD 静音检测 (在 int16 上判断能量)
                    energy = np.abs(samples_int16).mean()
                    if energy > self._vad_threshold:
                        self._silence_chunks = 0  # 有语音，重置静音计数
                    else:
                        self._silence_chunks += 1  # 静音，累加

                    # 3. int16 → float32
                    samples = samples_int16.astype(np.float32) / 32768.0

                    # 4. 带通滤波 (去除环境噪音，保留人声)
                    if self._filter_sos is not None:
                        samples = _sig.sosfilt(self._filter_sos, samples)

                    # 5. 送入识别器
                    rec_stream.accept_waveform(self._sample_rate, samples)

                    # 6. 解码
                    while self._recognizer.is_ready(rec_stream):
                        self._recognizer.decode_stream(rec_stream)

                    # 7. 发布部分结果 (仅有变化时才发布，避免重复)
                    partial = self._recognizer.get_result(rec_stream).strip()
                    if partial and partial != self._last_partial:
                        msg = String()
                        msg.data = partial
                        self._pub_partial.publish(msg)
                        self._last_partial = partial

                    # 8. 切句条件：二选一
                    #    A) sherpa-onnx 端点检测
                    #    B) 静音超时（VAD 兜底）
                    should_cut = False

                    if self._recognizer.is_endpoint(rec_stream):
                        should_cut = True
                    elif (
                        self._silence_chunks >= self._silence_chunks_max
                        and self._last_partial
                    ):
                        should_cut = True

                    if should_cut:
                        self._flush_utterance(rec_stream)

        except Exception as e:
            self.get_logger().error(f"音频采集异常: {e}")
            self._publish_info(f"异常: {e}")
            raise
        finally:
            # 处理尾部遗留语音 (仅在流已成功创建时)
            if self._recognizer is not None and rec_stream is not None:
                try:
                    tail = np.zeros(tail_frames, dtype=np.float32)
                    rec_stream.accept_waveform(self._sample_rate, tail)
                    rec_stream.input_finished()
                    while self._recognizer.is_ready(rec_stream):
                        self._recognizer.decode_stream(rec_stream)
                    final = self._recognizer.get_result(rec_stream).strip()
                    if final:
                        self._utterance_count += 1
                        self.get_logger().info(
                            f"[{self._utterance_count}] {final}"
                        )
                        msg = String()
                        msg.data = final
                        self._pub_utterance.publish(msg)
                except Exception:
                    pass

            self.get_logger().info(
                f"识别结束，共 {self._utterance_count} 段语句"
            )
            self._publish_info(f"识别结束，共 {self._utterance_count} 段语句")


# ───────────────────────── 入口 ─────────────────────────────────────


def main(args=None):
    rclpy.init(args=args)
    node = StreamingASRNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("用户中断")

    node.stop()
    # 等待音频线程结束
    if node._thread is not None and node._thread.is_alive():
        node._thread.join(timeout=2.0)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
