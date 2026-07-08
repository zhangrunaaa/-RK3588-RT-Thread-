#!/usr/bin/env python3
"""
taco_detect.py — 实时 TACO 垃圾分类检测（60 类）· RK3588 NPU

基于 TACO 数据集训练的 YOLOv5s 模型，通过 ctypes 调用 librknnrt.so
在 RK3588 NPU 上实现 USB 摄像头实时推理。

模型信息：
  - 架构：YOLOv5s（3 anchors，非 DFL）
  - 输入：1×3×640×640  float32  NCHW（mean=0, std=255, rgb2bgr=False）
  - 输出：3 个 tensor（stride 8/16/32），shape [1, 3, grid, grid, 65]
          65 = [tx, ty, tw, th, obj, cls0..cls59]
  - 类别：TACO 60 类生活垃圾
  - 编译版本：rknn 2.2.0

Usage:
  python3 taco_detect.py                                    # 默认 best 模型
  python3 taco_detect.py --device 0                         # 指定摄像头
  python3 taco_detect.py --conf 0.7                         # 提高置信度阈值
  python3 taco_detect.py --save --no-display                # 保存帧（无界面）
  python3 taco_detect.py --list-cameras                     # 列出可用摄像头
"""

import argparse
import ctypes
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

# ============================================================================
# RKNN C API 结构体定义（rknn 2.x API）
# ============================================================================

class RKNNInput(ctypes.Structure):
    _fields_ = [
        ('index',        ctypes.c_uint32),
        ('buf',          ctypes.c_void_p),
        ('size',         ctypes.c_uint32),
        ('pass_through', ctypes.c_uint8),
        ('type',         ctypes.c_uint32),
        ('fmt',          ctypes.c_uint32),
    ]

class RKNNOutput(ctypes.Structure):
    _fields_ = [
        ('want_float',  ctypes.c_uint8),
        ('is_prealloc', ctypes.c_uint8),
        ('index',       ctypes.c_uint32),
        ('buf',         ctypes.c_void_p),
        ('size',        ctypes.c_uint32),
    ]


class RKNNApi:
    """ctypes 封装 librknnrt.so 的 NPU 推理接口（2.x API）"""

    RKNN_TENSOR_UINT8  = 3
    RKNN_TENSOR_NHWC   = 1

    _LIB_CANDIDATES = [
        '/home/rock/Desktop/rock_ws/ros_ws/src/Orbbec_Doc/model/lib/librknnrt.so',
        '/usr/local/lib/librknnrt.so',
    ]

    def __init__(self, lib_path: str = None):
        if lib_path is None:
            lib_path = self._find_lib()
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"[RKNN] librknnrt.so 未找到: {lib_path}")
        self._lib = ctypes.CDLL(lib_path)
        self._ctx = ctypes.c_void_p(0)
        self._setup_prototypes()
        print(f"[RKNN] 运行库: {lib_path}")

    @staticmethod
    def _find_lib() -> str:
        for p in RKNNApi._LIB_CANDIDATES:
            if os.path.exists(p):
                return os.path.realpath(p)
        raise FileNotFoundError("[RKNN] 找不到 librknnrt.so")

    def _setup_prototypes(self):
        L = self._lib
        L.rknn_init.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                ctypes.c_void_p, ctypes.c_uint32,
                                ctypes.c_uint32, ctypes.c_void_p]
        L.rknn_init.restype = ctypes.c_int
        L.rknn_destroy.argtypes = [ctypes.c_void_p]
        L.rknn_destroy.restype = ctypes.c_int
        # 2.x API: rknn_inputs_set + rknn_run(ctx, None)
        L.rknn_inputs_set.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        L.rknn_inputs_set.restype = ctypes.c_int
        L.rknn_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.rknn_run.restype = ctypes.c_int
        L.rknn_outputs_get.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                       ctypes.c_void_p, ctypes.c_uint64]
        L.rknn_outputs_get.restype = ctypes.c_int
        L.rknn_outputs_release.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                           ctypes.c_void_p]
        L.rknn_outputs_release.restype = ctypes.c_int

    def load_model(self, model_path: str):
        with open(model_path, 'rb') as f:
            model_data = f.read()
        ret = self._lib.rknn_init(
            ctypes.byref(self._ctx),
            ctypes.c_char_p(model_data),
            len(model_data), 0, None
        )
        if ret != 0:
            raise RuntimeError(f"[RKNN] rknn_init 失败，错误码 {ret}")
        print(f"[RKNN] 模型加载: {os.path.basename(model_path)}  ({len(model_data) >> 10} KB)")

    def infer(self, input_image: np.ndarray, n_outputs: int = 3) -> list:
        """
        推理（2.x API 风格：rknn_inputs_set → rknn_run → rknn_outputs_get）。

        Args:
            input_image: uint8 NHWC (H, W, 3) RGB
            n_outputs: 输出 tensor 数量

        Returns:
            list[np.ndarray] float32 flat arrays
        """
        if input_image.dtype != np.uint8:
            input_image = input_image.astype(np.uint8)
        img_bytes = input_image.tobytes()

        inp = RKNNInput()
        inp.index = 0
        inp.buf = ctypes.cast(ctypes.c_char_p(img_bytes), ctypes.c_void_p)
        inp.size = input_image.nbytes
        inp.pass_through = 0
        inp.type = self.RKNN_TENSOR_UINT8
        inp.fmt  = self.RKNN_TENSOR_NHWC

        ret = self._lib.rknn_inputs_set(self._ctx, 1, ctypes.byref(inp))
        if ret != 0:
            raise RuntimeError(f"[RKNN] rknn_inputs_set 失败: {ret}")

        ret = self._lib.rknn_run(self._ctx, None)
        if ret != 0:
            raise RuntimeError(f"[RKNN] rknn_run 失败: {ret}")

        outputs_array = (RKNNOutput * n_outputs)()
        for i in range(n_outputs):
            outputs_array[i].want_float = 1
            outputs_array[i].index = i

        ret = self._lib.rknn_outputs_get(self._ctx, n_outputs, outputs_array, 0)
        if ret != 0:
            raise RuntimeError(f"[RKNN] rknn_outputs_get 失败: {ret}")

        results = []
        for i in range(n_outputs):
            out = outputs_array[i]
            ptr = ctypes.cast(out.buf, ctypes.POINTER(ctypes.c_ubyte * out.size))
            arr = np.frombuffer(ptr.contents, dtype=np.float32).copy()
            results.append(arr)

        self._lib.rknn_outputs_release(self._ctx, n_outputs, outputs_array)
        return results

    def release(self):
        if self._ctx:
            self._lib.rknn_destroy(self._ctx)
            self._ctx = ctypes.c_void_p(0)


# ============================================================================
# TACO 60 类标签
# ============================================================================

TACO_CLASSES = [
    "Aluminium blister pack",       # 0
    "Aluminium foil",               # 1
    "Aluminium soda can",           # 2
    "Ampoule",                      # 3
    "Apple core",                   # 4
    "Banana peel",                  # 5
    "Battery",                      # 6
    "Broken glass",                 # 7
    "Brown glass bottle",           # 8
    "Can",                          # 9
    "Cardboard box",                # 10
    "Carded blister pack",          # 11
    "Cigarette",                    # 12
    "Clear glass bottle",           # 13
    "Clear plastic bottle",         # 14
    "Clothing",                     # 15
    "Coffee cup lid",               # 16
    "Coffee cup",                   # 17
    "Coriander",                    # 18
    "Crisp packet",                 # 19
    "Disposable plastic cup",       # 20
    "Egg shell",                    # 21
    "Electric wire",                # 22
    "Foam cup",                     # 23
    "Foam food container",          # 24
    "Food can",                     # 25
    "Food waste",                   # 26
    "Glass bottle",                 # 27
    "Glass cup",                    # 28
    "Glass jar",                    # 29
    "Green glass bottle",           # 30
    "Lid",                          # 31
    "Metal bottle cap",             # 32
    "Metal can",                    # 33
    "Metal cup",                    # 34
    "Metal lid",                    # 35
    "Other plastic bottle",         # 36
    "Other plastic container",      # 37
    "Other plastic cup",            # 38
    "Other plastic wrapper",        # 39
    "Paper cup",                    # 40
    "Paper",                        # 41
    "Pear",                         # 42
    "Plastic bottle cap",           # 43
    "Plastic film",                 # 44
    "Plastic container",            # 45
    "Plastic cup lid",              # 46
    "Plastic lid",                  # 47
    "Plastic straw",                # 48
    "Plastic utensils",             # 49
    "Polypropylene bag",            # 50
    "Pizza box",                    # 51
    "Rusty metal can",              # 52
    "Sauce packet",                 # 53
    "Shoe",                         # 54
    "Single-use carrier bag",       # 55
    "Six pack ring",                # 56
    "Squeezable tube",              # 57
    "Styrofoam piece",              # 58
    "Tea bag",                      # 59
]

NUM_CLASSES = len(TACO_CLASSES)


def _generate_colors(n: int) -> list:
    """从 HSV 色环均匀采样 BGR 颜色"""
    colors = []
    for i in range(n):
        hue = i * 360 // n
        sat = 200 + (i % 5) * 10
        val = 220
        h = hue / 60.0
        s = sat / 255.0
        v = val / 255.0
        hi = int(h) % 6
        f = h - int(h)
        p = v * (1 - s)
        q = v * (1 - s * f)
        t = v * (1 - s * (1 - f))
        rgb_map = {0: (v, t, p), 1: (q, v, p), 2: (p, v, t),
                   3: (p, q, v), 4: (t, p, v), 5: (v, p, q)}
        r, g, b = rgb_map[hi]
        colors.append((int(b * 255), int(g * 255), int(r * 255)))
    return colors

TACO_COLORS = _generate_colors(NUM_CLASSES)


# ============================================================================
# 后处理（YOLOv5 Detect 头）
# ============================================================================

def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -100, 100)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def process_output_tensor(
    output: np.ndarray,
    grid_size: int,
    stride: int,
    conf_thresh: float,
    use_obj: bool = False,
) -> tuple:
    """
    处理一个 stride 的 YOLOv5 输出。

    output: (1, 3, grid, grid, 65) float32
      65 = [tx, ty, tw, th, obj, cls0..cls59]
      3 = anchors

    解码公式（YOLOv5 v6.0+ anchor-free 变体）：
      x_center = (sigmoid(tx) + grid_x) × stride
      y_center = (sigmoid(ty) + grid_y) × stride
      w_pixel  = (sigmoid(tw) × 2)² × stride
      h_pixel  = (sigmoid(th) × 2)² × stride

    置信度（该模型 obj 训练不充分，默认用 cls-only）：
      use_obj=True  → sigmoid(obj) × max(sigmoid(cls))
      use_obj=False → max(sigmoid(cls))
    """
    # [1, 3, gh, gw, 65] → [gh*gw*3, 65]
    out = output.reshape(1, 3, grid_size, grid_size, -1)[0]  # (3, gh, gw, 65)
    out = out.transpose(1, 2, 0, 3)                          # (gh, gw, 3, 65)
    out = out.reshape(-1, 65)                                 # (N, 65)

    tx, ty, tw, th = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    obj_raw = out[:, 4]
    cls_raw = out[:, 5:]

    # YOLOv5 解码
    tx_sig = sigmoid(tx)
    ty_sig = sigmoid(ty)
    tw_sig = sigmoid(tw)
    th_sig = sigmoid(th)
    cls_sig = sigmoid(cls_raw)
    obj_sig = sigmoid(obj_raw)

    # 置信度
    max_cls = cls_sig.max(axis=1)
    max_cls_id = cls_sig.argmax(axis=1)
    if use_obj:
        confidence = obj_sig * max_cls
    else:
        confidence = max_cls

    keep = confidence > conf_thresh
    if not keep.any():
        return [], [], []

    tx_sig = tx_sig[keep]
    ty_sig = ty_sig[keep]
    tw_sig = tw_sig[keep]
    th_sig = th_sig[keep]
    confidence = confidence[keep]
    max_cls_id = max_cls_id[keep]

    # 网格位置
    all_idx = np.arange(len(out))[keep]
    grid_x = (all_idx // 3) % grid_size
    grid_y = (all_idx // 3) // grid_size

    # YOLOv5 v6.0+ anchor-free 盒解码
    # 注意：不含 anchor 乘数，因为 RKNN 转换时可能已融合
    x_center = (grid_x.astype(np.float32) + tx_sig) * stride
    y_center = (grid_y.astype(np.float32) + ty_sig) * stride
    w_box = (tw_sig * 2) ** 2 * stride
    h_box = (th_sig * 2) ** 2 * stride

    # 也可以尝试 exp 解码（如果上面的公式不奏效）：
    # w_box = np.exp(tw_raw) * stride
    # h_box = np.exp(th_raw) * stride

    x1 = np.clip(x_center - w_box / 2, 0, 640).astype(np.float32)
    y1 = np.clip(y_center - h_box / 2, 0, 640).astype(np.float32)
    x2 = np.clip(x_center + w_box / 2, 0, 640).astype(np.float32)
    y2 = np.clip(y_center + h_box / 2, 0, 640).astype(np.float32)

    return np.stack([x1, y1, x2, y2], axis=1), confidence, max_cls_id


def nms_per_class(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray,
    iou_thresh: float = 0.45,
) -> list:
    if len(boxes) == 0:
        return []
    keep = []
    for c in np.unique(class_ids):
        mask = class_ids == c
        idx = cv2.dnn.NMSBoxes(
            boxes[mask].tolist(), scores[mask].tolist(),
            score_threshold=0.0, nms_threshold=iou_thresh,
        )
        if isinstance(idx, tuple):
            idx = list(idx)
        elif len(idx) > 0:
            idx = idx.flatten().tolist()
        else:
            idx = []
        keep.extend(np.where(mask)[0][idx].tolist())
    return keep


def postprocess(
    outputs: list,
    conf_thresh: float = 0.65,
    iou_thresh: float = 0.45,
    max_det: int = 50,
    min_box_size: int = 3,
    use_obj: bool = False,
) -> list:
    """
    YOLOv5 后处理主入口。

    Returns:
        [{'bbox': [x1,y1,x2,y2], 'score': float, 'class_id': int}, ...]
    """
    strides  = [8, 16, 32]
    grid_sizes = [80, 40, 20]
    all_boxes, all_scores, all_cls = [], [], []

    for i, stride in enumerate(strides):
        gs = grid_sizes[i]
        reshaped = outputs[i].reshape(1, 3, gs, gs, -1)
        boxes, scores, cls_ids = process_output_tensor(
            reshaped, gs, stride, conf_thresh, use_obj
        )
        if len(boxes) > 0:
            all_boxes.append(boxes)
            all_scores.append(scores)
            all_cls.append(cls_ids)

    if not all_boxes:
        return []

    boxes = np.vstack(all_boxes)
    scores = np.concatenate(all_scores)
    cls_ids = np.concatenate(all_cls)

    # 过滤极小框（噪点）
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    valid = (widths >= min_box_size) & (heights >= min_box_size)
    boxes, scores, cls_ids = boxes[valid], scores[valid], cls_ids[valid]
    if len(boxes) == 0:
        return []

    # 全局排序
    order = np.argsort(scores)[::-1]
    boxes, scores, cls_ids = boxes[order], scores[order], cls_ids[order]

    # NMS
    keep = nms_per_class(boxes, scores, cls_ids, iou_thresh)

    # Top-K
    keep = keep[:max_det]

    return [{
        'bbox': boxes[i].tolist(),
        'score': float(scores[i]),
        'class_id': int(cls_ids[i]),
    } for i in keep]


# ============================================================================
# 图像预处理
# ============================================================================

def letterbox(img: np.ndarray, target_size: int = 640) -> tuple:
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    x_off = (target_size - new_w) // 2
    y_off = (target_size - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas, scale, x_off, y_off


def scale_bbox_to_original(
    bbox: list, scale: float, x_off: int, y_off: int,
    orig_w: int, orig_h: int,
) -> list:
    """640×640 → 原图坐标，None 表示在 padding 区域"""
    x1, y1, x2, y2 = bbox
    x1 = (x1 - x_off) / scale
    y1 = (y1 - y_off) / scale
    x2 = (x2 - x_off) / scale
    y2 = (y2 - y_off) / scale
    if x2 <= 0 or y2 <= 0 or x1 >= orig_w or y1 >= orig_h:
        return None
    x1 = max(0, min(int(round(x1)), orig_w - 1))
    y1 = max(0, min(int(round(y1)), orig_h - 1))
    x2 = max(0, min(int(round(x2)), orig_w - 1))
    y2 = max(0, min(int(round(y2)), orig_h - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def draw_detections(frame: np.ndarray, detections: list):
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        cls_id = det['class_id']
        score = det['score']
        label = f"{TACO_CLASSES[cls_id] if cls_id < NUM_CLASSES else f'cls_{cls_id}'} {score:.0%}"
        color = TACO_COLORS[cls_id % len(TACO_COLORS)]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y1 - 5 if y1 - 5 > th else y1 + th + 5
        cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 4, ty), color, cv2.FILLED)
        cv2.putText(frame, label, (x1 + 2, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


# ============================================================================
# 摄像头工具
# ============================================================================

def probe_camera(idx: int) -> dict:
    """探测单个摄像头设备，返回信息字典。不打开设备时保持。"""
    info = {'index': idx, 'available': False, 'color': False,
            'width': 0, 'height': 0, 'fps': 0.0, 'label': ''}
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        return info
    # 尝试常用分辨率
    for w, h in [(640, 480), (320, 240), (1280, 720)]:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, 15)
        ret, frame = cap.read()
        if ret and frame is not None:
            info['available'] = True
            info['width'] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            info['height'] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            info['fps'] = cap.get(cv2.CAP_PROP_FPS)
            info['color'] = len(frame.shape) == 3 and frame.shape[2] >= 3
            color_emoji = '📷 彩色' if info['color'] else '⚫ 灰度'
            info['label'] = f"{color_emoji} {info['width']}x{info['height']} @{info['fps']:.0f}fps"
            break
    cap.release()
    return info


def list_camera_devices(max_devices: int = 10) -> list:
    """扫描可用摄像头，返回列表（按 /dev/video* 排序）"""
    found = []
    for i in range(max_devices):
        if not os.path.exists(f'/dev/video{i}'):
            continue
        info = probe_camera(i)
        if info['available']:
            found.append(info)
    return found


def open_camera(device_idx: int, width: int = 640, height: int = 480) -> cv2.VideoCapture:
    """打开摄像头，自动尝试备选分辨率"""
    cap = cv2.VideoCapture(device_idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开 /dev/video{device_idx}")

    # 设置 MJPG 格式（某些 USB 相机需要）
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))

    if not cap.set(cv2.CAP_PROP_FRAME_WIDTH, width):
        print(f"  [WARN] 不支持宽度 {width}")
    if not cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height):
        print(f"  [WARN] 不支持高度 {height}")
    cap.set(cv2.CAP_PROP_FPS, 15)

    # 验证实际分辨率
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if actual_w < 320 or actual_h < 240:
        cap.release()
        raise RuntimeError(f"摄像头分辨率过低: {actual_w}x{actual_h}")

    return cap


# ============================================================================
# 主程序
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="TACO 垃圾分类实时检测（RK3588 NPU · 60 类）"
    )
    parser.add_argument('--model', type=str, default=None,
                        help='RKNN 模型路径')
    parser.add_argument('--lib', type=str, default=None,
                        help='librknnrt.so 路径')
    parser.add_argument('--device', type=int, default=None,
                        help='摄像头设备号')
    parser.add_argument('--list-cameras', action='store_true',
                        help='列出可用摄像头')
    parser.add_argument('--width', type=int, default=640,
                        help='采集宽度')
    parser.add_argument('--height', type=int, default=480,
                        help='采集高度')
    parser.add_argument('--conf', type=float, default=0.65,
                        help='置信度阈值 (默认: 0.65)')
    parser.add_argument('--iou', type=float, default=0.45,
                        help='NMS IoU 阈值 (默认: 0.45)')
    parser.add_argument('--max-det', type=int, default=50,
                        help='最大检测数 (默认: 50)')
    parser.add_argument('--save', action='store_true',
                        help='保存带框帧')
    parser.add_argument('--no-display', action='store_true',
                        help='无 GUI 模式')
    parser.add_argument('--skip', type=int, default=2,
                        help='跳帧间隔 (默认: 2，每3帧处理1帧)')
    return parser.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # 模型路径
    # ------------------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = script_dir  # 脚本在 rknn_models/ 内，模型也在同一目录

    if args.model is None:
        for candidate in ['taco_s_640_best_fp16.rknn', 'taco_s_640_last_fp16.rknn']:
            p = os.path.join(model_dir, candidate)
            if os.path.exists(p):
                model_path = p
                break
        else:
            print(f"[ERROR] 未找到模型文件（需放在 {model_dir}/ 下）")
            sys.exit(1)
    else:
        model_path = args.model

    if not os.path.exists(model_path):
        print(f"[ERROR] 模型文件不存在: {model_path}")
        sys.exit(1)

    print("=" * 55)
    print("  TACO 垃圾分类检测 · RK3588 NPU")
    print(f"  模型: {os.path.basename(model_path)}")
    print("=" * 55)

    # ------------------------------------------------------------------
    # 加载模型
    # ------------------------------------------------------------------
    rknn = RKNNApi(lib_path=args.lib)
    rknn.load_model(model_path)
    print(f"[INFO] TACO {NUM_CLASSES} 类 | 阈值 conf={args.conf} iou={args.iou} max_det={args.max_det}")

    # ------------------------------------------------------------------
    # 摄像头
    # ------------------------------------------------------------------
    if args.list_cameras:
        print("\n可用摄像头:")
        for cam in list_camera_devices():
            print(f"  /dev/video{cam['index']}  →  {cam['label']}")
        rknn.release()
        return

    device_idx = args.device
    if device_idx is None:
        cams = list_camera_devices()
        color_cams = [c for c in cams if c['color']]
        if color_cams:
            device_idx = color_cams[0]['index']
            print(f"[CAM] 自动选择: /dev/video{device_idx}  ({color_cams[0]['label']})")
        else:
            print("[ERROR] 未找到可用彩色摄像头")
            rknn.release()
            sys.exit(1)

    print(f"[CAM] 打开 /dev/video{device_idx} ...")
    try:
        cap = open_camera(device_idx, args.width, args.height)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        rknn.release()
        sys.exit(1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[CAM] {actual_w}x{actual_h} @ ~15fps")

    # ------------------------------------------------------------------
    # 保存目录
    # ------------------------------------------------------------------
    save_dir = None
    if args.save:
        save_dir = os.path.join(script_dir, 'detections_taco')
        os.makedirs(save_dir, exist_ok=True)
        print(f"[SAVE] → {save_dir}/")

    # ------------------------------------------------------------------
    # 推理主循环
    # ------------------------------------------------------------------
    frame_count = 0
    fps_history = []
    fps = 0.0
    print("[INFO] 按 'q' 或 ESC 退出  |  共处理此帧才检测一次（跳帧）")
    print("─" * 55)

    try:
        while True:
            loop_start = time.perf_counter()

            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame_count += 1
            orig_h, orig_w = frame.shape[:2]

            # 跳帧：每 N 帧处理一次推理
            if frame_count % (args.skip + 1) != 0:
                # 仍然显示上一帧结果
                if not args.no_display:
                    cv2.imshow("TACO Trash Detection - RK3588 NPU", frame)
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                        break
                continue

            # 预处理
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_blob, scale, x_off, y_off = letterbox(img_rgb, 640)

            # 推理
            try:
                outputs = rknn.infer(input_blob, n_outputs=3)
            except RuntimeError as e:
                print(f"[ERROR] 推理失败: {e}")
                continue

            # 后处理（cls-only，obj 训练不充分）
            detections = postprocess(
                outputs, conf_thresh=args.conf, iou_thresh=args.iou,
                max_det=args.max_det, min_box_size=3, use_obj=False,
            )

            # 坐标映射
            valid = []
            for det in detections:
                bbox = scale_bbox_to_original(
                    det['bbox'], scale, x_off, y_off, orig_w, orig_h)
                if bbox is not None:
                    det['bbox'] = bbox
                    valid.append(det)
            detections = valid

            # 绘框
            draw_detections(frame, detections)

            # FPS
            dt = time.perf_counter() - loop_start
            inst_fps = 1.0 / dt if dt > 0 else 0
            fps_history.append(inst_fps)
            if len(fps_history) > 10:
                fps_history.pop(0)
            fps = sum(fps_history) / len(fps_history)

            # HUD
            cv2.putText(frame, f"FPS: {fps:.1f} | {len(detections)} obj",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 1, cv2.LINE_AA)

            counts = defaultdict(int)
            for d in detections:
                counts[d['class_id']] += 1
            y_hud = 48
            for cid, cnt in sorted(counts.items(), key=lambda x: -x[1])[:5]:
                name = TACO_CLASSES[cid] if cid < NUM_CLASSES else f'cls_{cid}'
                color = TACO_COLORS[cid % len(TACO_COLORS)]
                cv2.putText(frame, f"{name}: {cnt}", (8, y_hud),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                y_hud += 20

            # 显示
            if not args.no_display:
                cv2.imshow("TACO Trash Detection - RK3588 NPU", frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break

            # 日志
            if frame_count % 60 == 0:
                print(f"  帧 {frame_count:>6d} | {len(detections)} 目标 | FPS: {fps:.1f}")

            # 保存
            if save_dir:
                fname = f"taco_{frame_count:06d}.jpg"
                cv2.imwrite(os.path.join(save_dir, fname), frame)

    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
    finally:
        print("[CLEANUP] 释放资源...")
        cap.release()
        cv2.destroyAllWindows()
        rknn.release()
        print("[DONE]")


if __name__ == "__main__":
    main()
