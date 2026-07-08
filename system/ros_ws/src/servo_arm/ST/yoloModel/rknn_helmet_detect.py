#!/usr/bin/env python3
"""
rknn_helmet_detect.py — 实时安全帽检测（head / helmet）· RK3588 NPU

基于 YOLOv8 安全帽模型 best.rknn（ReLU 激活 + int8 量化），通过 ctypes
调用 librknnrt.so 在 NPU 上实现 USB 摄像头实时视频流推理。

Usage:
  python3 rknn_helmet_detect.py                         # 摄像头 /dev/video0
  python3 rknn_helmet_detect.py --device 2              # 使用 /dev/video2
  python3 rknn_helmet_detect.py --width 1280 --height 720
  python3 rknn_helmet_detect.py --save                  # 保存带框帧到 ./detections/

检测类别（共 2 类）：
  0: head    — 未戴安全帽的人头
  1: helmet  — 戴了安全帽

Requirements:
  - librknnrt.so（优先用项目自带的 2.3.2，降级到系统 /usr/local/lib/）
  - numpy, opencv-python
  - best.rknn、labels_list.txt 在同目录（或 --model 指定）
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
# RKNN C API 结构体定义（与 rknn_api.h 一致）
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

class RKNNTensorAttr(ctypes.Structure):
    _fields_ = [
        ('index',     ctypes.c_uint32),
        ('n_dims',    ctypes.c_uint32),
        ('dims',      ctypes.c_uint32 * 16),   # RKNN_MAX_DIMS = 16
        ('name',      ctypes.c_char * 256),     # RKNN_MAX_NAME_LEN = 256
        ('n_elems',   ctypes.c_uint32),
        ('size',      ctypes.c_uint32),
        ('fmt',       ctypes.c_uint32),
        ('type',      ctypes.c_uint32),
        ('qnt_type',  ctypes.c_uint32),
        ('fl',        ctypes.c_int8),
        ('zp',        ctypes.c_int32),
        ('scale',     ctypes.c_float),
        ('w_stride',  ctypes.c_uint32),
        ('size_with_stride', ctypes.c_uint32),
        ('pass_through', ctypes.c_uint8),
        ('h_stride',  ctypes.c_uint32),
    ]

class RKNNInputOutputNum(ctypes.Structure):
    _fields_ = [
        ('n_input',  ctypes.c_uint32),
        ('n_output', ctypes.c_uint32),
    ]

# ---------------------------------------------------------------------------
# 查询常量
# ---------------------------------------------------------------------------
RKNN_QUERY_IN_OUT_NUM  = 0
RKNN_QUERY_INPUT_ATTR  = 1
RKNN_QUERY_OUTPUT_ATTR = 2

# Tensor types (匹配 rknn_api.h 2.3.2 枚举)
RKNN_TENSOR_FLOAT32 = 0
RKNN_TENSOR_FLOAT16 = 1
RKNN_TENSOR_INT8    = 2
RKNN_TENSOR_UINT8   = 3

# Tensor formats (匹配 rknn_api.h 2.3.2 枚举)
RKNN_TENSOR_NCHW = 0
RKNN_TENSOR_NHWC = 1

# ============================================================================
# RKNNApi — librknnrt.so 的 ctypes 封装
# ============================================================================

class RKNNApi:
    """Thin wrapper around librknnrt.so C API (支持多输出)."""

    # 优先用项目自带的 2.3.2 版本，降级到 Orbbec / 系统库
    _DEFAULT_LIB_PATHS = [
        os.path.join(os.path.dirname(__file__),
                     '../../yolov8-helmet-rk3588-multithread-main/include/librknnrt.so'),
        os.path.join(os.path.dirname(__file__),
                     '../../../yolov8-helmet-rk3588-multithread-main/include/librknnrt.so'),
        '/home/rock/Desktop/yolov8-helmet-rk3588-multithread-main/include/librknnrt.so',
        '/home/rock/Desktop/rock_ws/ros_ws/src/Orbbec_Doc/model/lib/librknnrt.so',
        '/usr/local/lib/librknnrt.so',
    ]

    def __init__(self, lib_path: str = None):
        if lib_path is None:
            lib_path = self._find_lib()
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"librknnrt.so not found at {lib_path}")
        self._lib_path = lib_path
        print(f"[RKNN] 加载运行库: {lib_path}")
        self._lib = ctypes.CDLL(lib_path)
        self._ctx = ctypes.c_void_p(0)
        self._setup_prototypes()

        # 由 load_model 之后填充
        self.n_input  = 0
        self.n_output = 0
        self.input_attrs  = []   # list of RKNNTensorAttr
        self.output_attrs = []   # list of RKNNTensorAttr
        self.in_height  = 640
        self.in_width   = 640
        self.in_channel = 3

    @staticmethod
    def _find_lib() -> str:
        for p in RKNNApi._DEFAULT_LIB_PATHS:
            if os.path.exists(p):
                return os.path.realpath(p)
        raise FileNotFoundError(
            "librknnrt.so not found. 请编译 RK3588 NPU 运行库，或用 --lib 指定路径"
        )

    def _setup_prototypes(self):
        L = self._lib

        L.rknn_init.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_void_p,
        ]
        L.rknn_init.restype = ctypes.c_int

        L.rknn_destroy.argtypes = [ctypes.c_void_p]
        L.rknn_destroy.restype = ctypes.c_int

        L.rknn_query.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32,
        ]
        L.rknn_query.restype = ctypes.c_int

        L.rknn_inputs_set.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
        ]
        L.rknn_inputs_set.restype = ctypes.c_int

        L.rknn_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.rknn_run.restype = ctypes.c_int

        L.rknn_outputs_get.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint64,
        ]
        L.rknn_outputs_get.restype = ctypes.c_int

        L.rknn_outputs_release.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
        ]
        L.rknn_outputs_release.restype = ctypes.c_int

    # ------------------------------------------------------------------
    # 加载模型
    # ------------------------------------------------------------------
    def load_model(self, model_path: str):
        with open(model_path, 'rb') as f:
            model_data = f.read()

        ret = self._lib.rknn_init(
            ctypes.byref(self._ctx),
            ctypes.c_char_p(model_data),
            len(model_data), 0, None,
        )
        if ret != 0:
            raise RuntimeError(f"rknn_init failed with code {ret}")
        print(f"[RKNN] Model loaded: {os.path.basename(model_path)}")

        # ---- 查询 I/O 数量 ----
        io_num = RKNNInputOutputNum()
        ret = self._lib.rknn_query(
            self._ctx, RKNN_QUERY_IN_OUT_NUM,
            ctypes.byref(io_num), ctypes.sizeof(RKNNInputOutputNum),
        )
        if ret != 0:
            raise RuntimeError(f"rknn_query IN_OUT_NUM failed: {ret}")
        self.n_input  = io_num.n_input
        self.n_output = io_num.n_output
        print(f"  Inputs: {self.n_input}, Outputs: {self.n_output}")

        # ---- 查询输入张量属性 ----
        for i in range(self.n_input):
            attr = RKNNTensorAttr()
            attr.index = i
            ret = self._lib.rknn_query(
                self._ctx, RKNN_QUERY_INPUT_ATTR,
                ctypes.byref(attr), ctypes.sizeof(RKNNTensorAttr),
            )
            if ret != 0:
                raise RuntimeError(f"rknn_query INPUT_ATTR[{i}] failed: {ret}")
            self.input_attrs.append(attr)
            self._dump_attr(attr, f"  Input [{i}]")

        # ---- 查询输出张量属性 ----
        for i in range(self.n_output):
            attr = RKNNTensorAttr()
            attr.index = i
            ret = self._lib.rknn_query(
                self._ctx, RKNN_QUERY_OUTPUT_ATTR,
                ctypes.byref(attr), ctypes.sizeof(RKNNTensorAttr),
            )
            if ret != 0:
                raise RuntimeError(f"rknn_query OUTPUT_ATTR[{i}] failed: {ret}")
            self.output_attrs.append(attr)
            self._dump_attr(attr, f"  Output[{i}]")

        # 解析输入尺寸
        a0 = self.input_attrs[0]
        if a0.fmt == RKNN_TENSOR_NCHW:
            self.in_channel = a0.dims[1]
            self.in_height  = a0.dims[2]
            self.in_width   = a0.dims[3]
        else:  # NHWC
            self.in_height  = a0.dims[1]
            self.in_width   = a0.dims[2]
            self.in_channel = a0.dims[3]

    @staticmethod
    def _dump_attr(attr: RKNNTensorAttr, label: str):
        shape = "x".join(str(attr.dims[d]) for d in range(attr.n_dims))
        print(f"{label}: shape=[{shape}], zp={attr.zp}, scale={attr.scale:.6f}")

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------
    def infer(self, input_image: np.ndarray) -> list:
        """
        推理并返回 9 个 int8 输出张量.

        Args:
            input_image: uint8 NHWC RGB, shape (H, W, 3)

        Returns:
            list of np.ndarray (int8), 每个对应一个 output tensor
        """
        if input_image.dtype != np.uint8:
            input_image = input_image.astype(np.uint8)

        img_bytes = input_image.tobytes()

        # --- 设置输入 ---
        inp = RKNNInput()
        inp.index = 0
        inp.buf = ctypes.cast(ctypes.c_char_p(img_bytes), ctypes.c_void_p)
        inp.size = input_image.nbytes
        inp.pass_through = 0
        inp.type  = RKNN_TENSOR_UINT8   # =3
        inp.fmt   = RKNN_TENSOR_NHWC    # =1

        ret = self._lib.rknn_inputs_set(self._ctx, 1, ctypes.byref(inp))
        if ret != 0:
            raise RuntimeError(f"rknn_inputs_set failed: {ret}")

        # --- 推理 ---
        ret = self._lib.rknn_run(self._ctx, None)
        if ret != 0:
            raise RuntimeError(f"rknn_run failed: {ret}")

        # --- 获取 9 个 int8 输出 ---
        nout = self.n_output
        outputs = (RKNNOutput * nout)()
        for i in range(nout):
            outputs[i].want_float = 0   # int8

        ret = self._lib.rknn_outputs_get(self._ctx, nout, outputs, 0)
        if ret != 0:
            raise RuntimeError(f"rknn_outputs_get failed: {ret}")

        result_tensors = []
        for i in range(nout):
            buf_ptr = ctypes.cast(
                outputs[i].buf,
                ctypes.POINTER(ctypes.c_ubyte * outputs[i].size),
            )
            arr = np.frombuffer(buf_ptr.contents, dtype=np.uint8).copy()
            # 转成 int8 (view)
            result_tensors.append(arr.view(np.int8).reshape(arr.shape))

        self._lib.rknn_outputs_release(self._ctx, nout, outputs)
        return result_tensors

    # ------------------------------------------------------------------
    # 资源释放
    # ------------------------------------------------------------------
    def release(self):
        if self._ctx:
            self._lib.rknn_destroy(self._ctx)
            self._ctx = ctypes.c_void_p(0)


# ============================================================================
# YOLOv8 后处理（anchor-free / DFL）
# ============================================================================

# 类别标签（与 labels_list.txt 一致）
CLASS_NAMES = {0: "head", 1: "helmet"}
NUM_CLASSES = 2
DFL_LEN     = 16   # YOLOv8 固定

# 显示颜色 (BGR)
CLASS_COLORS = {
    0: (0, 0, 255),     # head   → 红色（危险）
    1: (0, 255, 0),     # helmet → 绿色（安全）
}


def quantize_f32_to_i8(v: float, zp: int, scale: float) -> int:
    """float → int8 量化."""
    q = (v / scale) + zp
    return int(max(-128, min(127, round(q))))


def dequantize_i8_to_f32(q: int, zp: int, scale: float) -> float:
    """int8 → float 反量化."""
    return (float(q) - float(zp)) * scale


def unsigmoid(y: float) -> float:
    """logit = -ln((1/y) - 1)."""
    if y <= 0 or y >= 1:
        return 0.0
    return -np.log((1.0 / y) - 1.0)


def compute_dfl_np(before_dfl: np.ndarray, dfl_len: int = DFL_LEN) -> np.ndarray:
    """
    DFL 解码：对 4 条边各 dfl_len 个 bin 做 softmax → 加权求期望.
    before_dfl: (4 * dfl_len,) float32
    returns: (4,) — [l, t, r, b] 边距
    """
    reshaped = before_dfl.reshape(4, dfl_len)   # (4, 16)
    exp_vals = np.exp(reshaped.astype(np.float64))
    softmax  = exp_vals / exp_vals.sum(axis=1, keepdims=True)
    indices  = np.arange(dfl_len, dtype=np.float64)
    return (softmax @ indices).astype(np.float32)


def process_stride(
    box_t:    np.ndarray,
    score_t:  np.ndarray,
    sum_t:    np.ndarray,
    box_zp:   int, box_scale:   float,
    score_zp: int, score_scale: float,
    sum_zp:   int, sum_scale:   float,
    grid_h: int, grid_w: int, stride: int,
    conf_thresh: float,
) -> tuple:
    """
    处理单个 stride 分支的输出.

    Tensor 布局均为 NCHW, N=1:
      box:   [1, 64, gh, gw]   — DFL 分布 (64 = DFL_LEN * 4)
      score: [1, C,  gh, gw]   — 各类别得分 (C=NUM_CLASSES)
      sum:   [1, 1,  gh, gw]   — 得分总和

    Returns: (boxes, probs, class_ids)
      boxes:    list of [x1, y1, w, h]
      probs:    list of float
      class_id: list of int
    """
    grid_len = grid_h * grid_w

    # 预计算 int8 域阈值
    sum_thres_i8   = quantize_f32_to_i8(conf_thresh, sum_zp, sum_scale)
    score_thres_i8 = quantize_f32_to_i8(unsigmoid(conf_thresh), score_zp, score_scale)

    # 展平为 [C, HW] / [64, HW] / [1, HW] 以便索引
    box_flat   = box_t.reshape(-1, grid_len)    # (64, HW)
    score_flat = score_t.reshape(-1, grid_len)  # (C,  HW)
    sum_flat   = sum_t.reshape(-1, grid_len)    # (1,  HW)

    boxes    = []
    probs    = []
    class_ids = []

    for idx in range(grid_len):
        # 1) score_sum 快速过滤（int8 域）
        if sum_flat[0, idx] < sum_thres_i8:
            continue

        # 2) 选择最佳类别（int8 域）
        max_cls  = -1
        max_val  = score_thres_i8
        for c in range(NUM_CLASSES):
            s = score_flat[c, idx]
            if s > max_val:
                max_val = s
                max_cls = c
        if max_cls < 0:
            continue

        # 3) DFL 解码取 bbox
        # box_flat[:, idx] 取所有 64 个通道在位置 idx 处的值
        before_dfl = np.array([
            dequantize_i8_to_f32(box_flat[k, idx], box_zp, box_scale)
            for k in range(DFL_LEN * 4)
        ], dtype=np.float32)
        dfl_out = compute_dfl_np(before_dfl, DFL_LEN)  # (4,)

        # 格子中心 + 边距 → 左上角 + 右下角
        cx = idx % grid_w
        cy = idx // grid_w
        l, t, r, b = dfl_out
        x1 = (-l + cx + 0.5) * stride
        y1 = (-t + cy + 0.5) * stride
        x2 = ( r + cx + 0.5) * stride
        y2 = ( b + cy + 0.5) * stride

        # 置信度：对 max_val 反量化 → sigmoid
        score_f = dequantize_i8_to_f32(max_val, score_zp, score_scale)
        prob    = 1.0 / (1.0 + np.exp(-score_f))

        boxes.append([x1, y1, x2 - x1, y2 - y1])  # x,y,w,h
        probs.append(prob)
        class_ids.append(max_cls)

    return boxes, probs, class_ids


def nms_per_class(
    boxes:      np.ndarray,
    scores:     np.ndarray,
    class_ids:  np.ndarray,
    iou_thresh: float = 0.45,
) -> list:
    """按类别分别做 NMS，返回保留的全局索引列表."""
    if len(boxes) == 0:
        return []
    keep_indices = []
    for c in np.unique(class_ids):
        mask = class_ids == c
        c_boxes = boxes[mask]
        c_scores = scores[mask]
        if len(c_boxes) == 0:
            continue
        idx = cv2.dnn.NMSBoxes(
            c_boxes.tolist(), c_scores.tolist(),
            score_threshold=0.0, nms_threshold=iou_thresh,
        )
        if isinstance(idx, tuple):  # 旧版 OpenCV
            idx = list(idx)
        elif len(idx) > 0:
            idx = idx.flatten().tolist()
        else:
            idx = []
        global_idx = np.where(mask)[0][idx].tolist()
        keep_indices.extend(global_idx)
    return keep_indices


def postprocess_yolov8(
    output_tensors: list,
    output_attrs:   list,
    conf_thresh: float = 0.25,
    nms_thresh:   float = 0.45,
) -> list:
    """
    YOLOv8 后处理主入口.

    Args:
        output_tensors: list of 9 int8 np.ndarray
        output_attrs:   list of RKNNTensorAttr (用于获取 zp / scale / shape)
        conf_thresh:    置信度阈值
        nms_thresh:     NMS IoU 阈值

    Returns:
        list of dict: [{ 'bbox': [x1,y1,x2,y2], 'score': float, 'class_id': int }]
    """
    if len(output_tensors) != 9:
        raise ValueError(f"Expected 9 outputs, got {len(output_tensors)}")

    strides = [8, 16, 32]
    all_boxes    = []
    all_scores   = []
    all_class_ids = []

    for s_idx, stride in enumerate(strides):
        bi = s_idx * 3 + 0   # box
        si = s_idx * 3 + 1   # score
        ui = s_idx * 3 + 2   # sum

        box_t   = output_tensors[bi]
        score_t = output_tensors[si]
        sum_t   = output_tensors[ui]

        box_attr   = output_attrs[bi]
        score_attr = output_attrs[si]
        sum_attr   = output_attrs[ui]

        # 从 tensor shape 推断 gh, gw
        # box shape: [1, 64, gh, gw]
        gh = box_attr.dims[2]
        gw = box_attr.dims[3]

        boxes, probs, cls_ids = process_stride(
            box_t, score_t, sum_t,
            box_attr.zp,   box_attr.scale,
            score_attr.zp, score_attr.scale,
            sum_attr.zp,   sum_attr.scale,
            gh, gw, stride, conf_thresh,
        )
        all_boxes.extend(boxes)
        all_scores.extend(probs)
        all_class_ids.extend(cls_ids)

    if len(all_boxes) == 0:
        return []

    # 排序（置信度从高到低）
    order = np.argsort(all_scores)[::-1]
    boxes_np    = np.array(all_boxes, dtype=np.float32)[order]
    scores_np   = np.array(all_scores, dtype=np.float32)[order]
    class_ids_np = np.array(all_class_ids, dtype=np.int32)[order]

    # NMS
    keep = nms_per_class(boxes_np, scores_np, class_ids_np, nms_thresh)

    results = []
    for i in keep:
        x1, y1, w, h = boxes_np[i]
        results.append({
            'bbox':     [float(x1), float(y1), float(x1 + w), float(y1 + h)],
            'score':    float(scores_np[i]),
            'class_id': int(class_ids_np[i]),
        })
    return results


def scale_bbox_to_original(
    bbox: list, scale: float, x_off: int, y_off: int,
    orig_w: int, orig_h: int,
) -> list:
    """
    将 bbox 从 letterbox-640 坐标映射回原始图像坐标.
    bbox: [x1, y1, x2, y2] in 640x640 letterbox space.
    """
    x1, y1, x2, y2 = bbox
    x1 = (x1 - x_off) / scale
    y1 = (y1 - y_off) / scale
    x2 = (x2 - x_off) / scale
    y2 = (y2 - y_off) / scale
    x1 = max(0, min(x1, orig_w - 1))
    y1 = max(0, min(y1, orig_h - 1))
    x2 = max(0, min(x2, orig_w - 1))
    y2 = max(0, min(y2, orig_h - 1))
    return [int(x1), int(y1), int(x2), int(y2)]


def letterbox(img: np.ndarray, target_size: int = 640) -> tuple:
    """等比例缩放 + padding 到 target_size×target_size."""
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


def draw_detections(frame: np.ndarray, detections: list):
    """绘框：head 红色、helmet 绿色，同色底块+白字."""
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        cls_id = det['class_id']
        score  = det['score']
        label = f"{CLASS_NAMES.get(cls_id, f'class_{cls_id}')} {score:.1%}"
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        # 文字背景色块
        ty = y1 - 5 if y1 - 5 > th else y1 + th + 5
        cv2.rectangle(frame,
                      (x1, ty - th - 4),
                      (x1 + tw + 4, ty),
                      color, cv2.FILLED)
        cv2.putText(frame, label, (x1 + 2, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


# ============================================================================
# 主程序
# ============================================================================

def list_camera_devices():
    """扫描所有 /dev/video* 设备，检测哪些是可用摄像头。"""
    import glob
    devices = sorted(glob.glob('/dev/video*'))
    found = []
    for d in devices:
        # 跳过 mpp 编解码设备
        if 'dec' in d or 'enc' in d or 'm2m' in d:
            continue
        idx = d.replace('/dev/video', '')
        try:
            idx_int = int(idx)
        except ValueError:
            continue
        cap = cv2.VideoCapture(idx_int, cv2.CAP_V4L2)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            ret, frame = cap.read()
            is_color = ret and len(frame.shape) == 3 and frame.shape[2] == 3
            desc = f"{'📷 彩色' if is_color else '⚫ 灰度'} {w}x{h} @{fps:.0f}fps"
            found.append((idx_int, desc, is_color))
            cap.release()
    return found


def parse_args():
    parser = argparse.ArgumentParser(
        description="RK3588 YOLOv8 安全帽实时检测 (head / helmet)"
    )
    parser.add_argument('--model', type=str,
                        default=os.path.join(os.path.dirname(__file__), 'best.rknn'),
                        help='RKNN 模型路径 (默认: best.rknn)')
    parser.add_argument('--lib', type=str, default=None,
                        help='librknnrt.so 路径 (默认: 自动查找)')
    parser.add_argument('--labels', type=str,
                        default=os.path.join(os.path.dirname(__file__), 'labels_list.txt'),
                        help='标签文件路径 (默认: labels_list.txt)')
    parser.add_argument('--device', type=int, default=None,
                        help='摄像头设备号 (默认: 自动检测深度相机的彩色流)')
    parser.add_argument('--list-cameras', action='store_true',
                        help='列出所有可用摄像头设备')
    parser.add_argument('--width', type=int, default=640,
                        help='采集宽度 (默认: 640)')
    parser.add_argument('--height', type=int, default=480,
                        help='采集高度 (默认: 480)')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='置信度阈值 (默认: 0.25)')
    parser.add_argument('--iou', type=float, default=0.45,
                        help='NMS IoU 阈值 (默认: 0.45)')
    parser.add_argument('--save', action='store_true',
                        help='保存带框帧到 ./detections/')
    parser.add_argument('--no-display', action='store_true',
                        help='无 GUI 模式 (远程 SSH)')
    return parser.parse_args()


def main():
    args = parse_args()

    # -------------------------------------------------------------------
    # 1. 加载 RKNN 模型
    # -------------------------------------------------------------------
    print("=" * 50)
    print("RK3588 YOLOv8 安全帽检测")
    print("=" * 50)

    if not os.path.exists(args.model):
        print(f"[ERROR] 模型文件不存在: {args.model}")
        sys.exit(1)

    rknn = RKNNApi(lib_path=args.lib)
    rknn.load_model(args.model)
    print(f"[INFO] 检测类别: head (未戴安全帽) / helmet (戴了安全帽)")

    # -------------------------------------------------------------------
    # 2. 自动检测摄像头
    # -------------------------------------------------------------------
    if args.list_cameras:
        print("\n可用摄像头设备:")
        for idx, desc, _ in list_camera_devices():
            print(f"  /dev/video{idx}  →  {desc}")
        print()
        rknn.release()
        return

    device_idx = args.device
    if device_idx is None:
        # 自动选择第一个彩色流
        devices = list_camera_devices()
        color_devs = [d for d in devices if d[2]]
        if color_devs:
            device_idx = color_devs[0][0]
            print(f"[CAM] 自动选择彩色摄像头: /dev/video{device_idx}  ({color_devs[0][1]})")
        else:
            print("[ERROR] 未找到可用摄像头")
            rknn.release()
            sys.exit(1)
    else:
        # 验证指定的设备号
        devices = list_camera_devices()
        avail = [d[0] for d in devices]
        if device_idx not in avail:
            print(f"[WARN] /dev/video{device_idx} 不存在于可用设备 {avail} 中，尝试强制打开...")
        else:
            info = next(d[1] for d in devices if d[0] == device_idx)
            print(f"[CAM] /dev/video{device_idx}  → {info}")

    print(f"[CAM] 打开摄像头 /dev/video{device_idx} ...")
    cap = cv2.VideoCapture(device_idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[ERROR] 无法打开摄像头 /dev/video{device_idx}")
        rknn.release()
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[CAM] 摄像头已打开: {actual_w}x{actual_h}")
    print(f"[CAM] 提示: 深度相机的彩色流用于 YOLO 检测，深度数据未使用")

    # -------------------------------------------------------------------
    # 3. 保存目录
    # -------------------------------------------------------------------
    if args.save:
        save_dir = os.path.join(os.path.dirname(__file__), 'detections')
        os.makedirs(save_dir, exist_ok=True)
        print(f"[SAVE] 保存帧到 {save_dir}/")

    # -------------------------------------------------------------------
    # 4. 推理主循环
    # -------------------------------------------------------------------
    frame_count = 0
    fps_history = []
    fps = 0.0
    print("[INFO] 按 'q' 或 ESC 退出")
    print("─" * 50)

    try:
        while True:
            loop_start = time.perf_counter()

            # --- 读取摄像头帧 ---
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            orig_h, orig_w = frame.shape[:2]

            # --- 预处理: BGR → RGB + letterbox 到 640×640 ---
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_blob, scale, x_off, y_off = letterbox(img_rgb, 640)

            # --- 推理 ---
            outputs = rknn.infer(input_blob)

            # --- 后处理 ---
            detections = postprocess_yolov8(
                outputs, rknn.output_attrs,
                conf_thresh=args.conf, nms_thresh=args.iou,
            )

            # --- 坐标映射回原图 ---
            for det in detections:
                det['bbox'] = scale_bbox_to_original(
                    det['bbox'], scale, x_off, y_off, orig_w, orig_h,
                )

            # --- 绘框 ---
            draw_detections(frame, detections)

            # --- FPS 计算（指数滑动平均） ---
            loop_time = time.perf_counter() - loop_start
            inst_fps = 1.0 / loop_time if loop_time > 0 else 0
            fps_history.append(inst_fps)
            if len(fps_history) > 15:
                fps_history.pop(0)
            fps = sum(fps_history) / len(fps_history)

            # --- 叠加 HUD ---
            cv2.putText(frame, f"FPS: {fps:.1f}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)

            # 各类别计数
            counts = defaultdict(int)
            for d in detections:
                counts[d['class_id']] += 1
            y_off_hud = 48
            for cid, cnt in sorted(counts.items()):
                label = f"{CLASS_NAMES.get(cid, '?' )}: {cnt}"
                color = CLASS_COLORS.get(cid, (255, 255, 255))
                cv2.putText(frame, label, (8, y_off_hud),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                y_off_hud += 20

            # --- 显示 ---
            frame_count += 1
            if not args.no_display:
                cv2.imshow("YOLOv8 Helmet Detection - RK3588 NPU", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    print("[INFO] 用户退出")
                    break

            # 每 30 帧打印状态
            if frame_count % 30 == 0:
                print(f"  帧 {frame_count} | {len(detections)} 个目标 | FPS: {fps:.1f}")

            # --- 保存（可选） ---
            if args.save:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                fname = f"helmet_{timestamp}_{frame_count:06d}.jpg"
                cv2.imwrite(os.path.join(save_dir, fname), frame)

    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
    finally:
        print("[CLEANUP] 释放资源...")
        cap.release()
        cv2.destroyAllWindows()
        rknn.release()
        print("[DONE] 已退出")


if __name__ == "__main__":
    main()
