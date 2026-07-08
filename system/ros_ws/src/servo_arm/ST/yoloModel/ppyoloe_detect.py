#!/usr/bin/env python3
"""
ppyoloe_detect.py — 实时 PP-YOLO-E 目标检测（COCO 80 类）· RK3588 NPU

基于 PP-YOLO-E 模型 ppyoloe_s.rknn，通过 ctypes 调用 librknnrt.so
配合深度相机彩色流实现实时目标检测。

Usage:
  python3 ppyoloe_detect.py                        # 自动检测相机，加载 Desktop/1/ppyoloe_s.rknn
  python3 ppyoloe_detect.py --model path/to/model.rknn
  python3 ppyoloe_detect.py --device 0
  python3 ppyoloe_detect.py --list-cameras         # 列出可用摄像头
  python3 ppyoloe_detect.py --save                 # 保存带框帧
  python3 ppyoloe_detect.py --no-display           # 无界面模式（远程/脚本）

模型信息：
  - 架构：PP-YOLO-E（PaddleDetection → RKNN）
  - 输入：640×640 RGB uint8 NHWC
  - 输出：9 个 float32 tensor（3 strides × {reg[68], cls[80], obj[1]}）
  - 数据集：COCO 80 类

Requirements:
  - librknnrt.so（项目自带 2.3.2 > 系统 /usr/local/lib/）
  - numpy, opencv-python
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
# RKNN C API 结构体定义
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
    """ctypes 封装 librknnrt.so 的 NPU 推理接口"""

    def __init__(self, lib_path: str = None):
        if lib_path is None:
            lib_path = self._find_lib()
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"[RKNN] librknnrt.so 未找到: {lib_path}")
        self.lib_path = lib_path
        self._lib = ctypes.CDLL(lib_path)
        self._ctx = ctypes.c_void_p(0)
        self._setup_prototypes()
        print(f"[RKNN] librknnrt.so: {lib_path}")

    @staticmethod
    def _find_lib() -> str:
        """优先使用项目自带的 2.3.2，降级到 Orbbec / 系统库"""
        candidates = [
            "/home/rock/Desktop/yolov8-helmet-rk3588-multithread-main/include/librknnrt.so",
            "/home/rock/Desktop/rock_ws/ros_ws/src/Orbbec_Doc/model/lib/librknnrt.so",
            "/usr/local/lib/librknnrt.so",
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        raise FileNotFoundError("[RKNN] 找不到 librknnrt.so")

    def _setup_prototypes(self):
        L = self._lib
        L.rknn_init.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                ctypes.c_void_p, ctypes.c_uint32,
                                ctypes.c_uint32, ctypes.c_void_p]
        L.rknn_init.restype = ctypes.c_int

        L.rknn_destroy.argtypes = [ctypes.c_void_p]
        L.rknn_destroy.restype = ctypes.c_int

        L.rknn_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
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
        print(f"[RKNN] 模型加载: {os.path.basename(model_path)}  ({len(model_data)>>10} KB)")

    def infer(self, input_image: np.ndarray, n_outputs: int = 9) -> list:
        """
        推理单帧。

        参数:
            input_image: uint8 NHWC (1, 640, 640, 3) RGB
            n_outputs: 返回 tensor 数量

        返回:
            list[np.ndarray] — 每个 float32 flat array
        """
        if input_image.dtype != np.uint8:
            input_image = input_image.astype(np.uint8)
        img_bytes = input_image.tobytes()

        inp = RKNNInput()
        inp.index = 0
        inp.buf = ctypes.cast(ctypes.c_char_p(img_bytes), ctypes.c_void_p)
        inp.size = input_image.nbytes
        inp.pass_through = 0
        inp.type = 3   # RKNN_TENSOR_UINT8
        inp.fmt = 1    # RKNN_TENSOR_NHWC

        ret = self._lib.rknn_run(self._ctx, ctypes.byref(inp), 1)
        if ret != 0:
            raise RuntimeError(f"[RKNN] rknn_run 失败，错误码 {ret}")

        # 创建 n_outputs 个 RKNNOutput
        outputs_array = (RKNNOutput * n_outputs)()
        for i in range(n_outputs):
            outputs_array[i].want_float = 1
            outputs_array[i].index = i

        ret = self._lib.rknn_outputs_get(self._ctx, n_outputs, outputs_array, 0)
        if ret != 0:
            raise RuntimeError(f"[RKNN] rknn_outputs_get 失败，错误码 {ret}")

        results = []
        for i in range(n_outputs):
            out = outputs_array[i]
            buf_ptr = ctypes.cast(out.buf, ctypes.POINTER(ctypes.c_ubyte * out.size))
            arr = np.frombuffer(buf_ptr.contents, dtype=np.float32).copy()
            results.append(arr)

        self._lib.rknn_outputs_release(self._ctx, n_outputs, outputs_array)
        return results

    def release(self):
        if self._ctx:
            self._lib.rknn_destroy(self._ctx)
            self._ctx = ctypes.c_void_p(0)

# ============================================================================
# PP-YOLO-E 后处理
# ============================================================================

COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush',
]

COCO_COLORS = [
    (54, 67, 244), (99, 30, 233), (176, 39, 156), (183, 58, 103),
    (181, 81, 63), (165, 107, 38), (136, 130, 31), (108, 147, 40),
    (82, 158, 61), (60, 163, 91), (44, 163, 126), (36, 158, 161),
    (37, 149, 192), (47, 137, 216), (64, 122, 232), (86, 105, 239),
    (110, 87, 236), (134, 69, 224), (156, 53, 203), (173, 42, 176),
]

STRIDES = [32, 16, 8]
NUM_CLASSES = 80
NUM_BINS = 17  # DFL bins per edge


def dfl_decode(reg_dist: np.ndarray) -> np.ndarray:
    """
    DFL（Distribution Focal Loss）解码。

    参数:
        reg_dist: (1, 68, H, W) 每边 17-bin 分布

    返回:
        (1, 4, H, W) 每边的期望距离（网格单元单位）
    """
    # (1, 68, H, W) → (1, 4, 17, H, W)
    bs, c, h, w = reg_dist.shape
    reg_dist = reg_dist.reshape(bs, 4, NUM_BINS, h, w)
    # Softmax over bins
    reg_dist = np.exp(reg_dist - reg_dist.max(axis=2, keepdims=True))
    reg_dist = reg_dist / reg_dist.sum(axis=2, keepdims=True)
    # Weighted sum of bin indices = expected offset
    bins = np.arange(NUM_BINS, dtype=np.float32).reshape(1, 1, NUM_BINS, 1, 1)
    return (reg_dist * bins).sum(axis=2)  # (1, 4, H, W)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """数值稳定的 sigmoid"""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def process_ppyoloe_outputs(
    outputs: list,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.6,
) -> list:
    """
    PP-YOLO-E 后处理主函数。

    参数:
        outputs: 9 个 float32 flat array（reg0, cls0, obj0, reg1, cls1, obj1, reg2, cls2, obj2）
        conf_thresh: 置信度阈值
        iou_thresh: NMS IoU 阈值

    返回:
        [{'bbox': [x1,y1,x2,y2], 'score': float, 'class_id': int}, ...]
        坐标在 640×640 letterbox 空间
    """
    all_boxes, all_scores, all_class_ids = [], [], []

    for idx, stride in enumerate(STRIDES):
        reg_flat = outputs[idx * 3]      # eg output[0] = reg @ stride=32
        cls_flat = outputs[idx * 3 + 1]  # eg output[1] = cls @ stride=32
        obj_flat = outputs[idx * 3 + 2]  # eg output[2] = obj @ stride=32

        grid_size = 640 // stride  # 20, 40, 80

        # Reshape to CHW
        reg = reg_flat.reshape(1, 4 * NUM_BINS, grid_size, grid_size)   # (1, 68, H, W)
        cls = cls_flat.reshape(1, NUM_CLASSES, grid_size, grid_size)    # (1, 80, H, W)
        obj = obj_flat.reshape(1, 1, grid_size, grid_size)              # (1, 1, H, W)

        # DFL decode → (1, 4, H, W) 距离（网格单元）
        dist = dfl_decode(reg)

        # 构建网格（中心点坐标 + 0.5）
        grid_y, grid_x = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing='ij')
        grid_x = grid_x.astype(np.float32) + 0.5
        grid_y = grid_y.astype(np.float32) + 0.5

        # 解码边界框（网格单元 → 像素坐标）
        x1 = (grid_x - dist[0, 0]) * stride  # (H, W)
        y1 = (grid_y - dist[0, 1]) * stride
        x2 = (grid_x + dist[0, 2]) * stride
        y2 = (grid_y + dist[0, 3]) * stride

        # 置信度 = raw(obj) × sigmoid(cls)
        # 注：RKNN 模型的 obj 输出已经过 sigmoid（值域 [0,1]），
        #     cls 输出为 raw logit，需要手动 sigmoid
        obj_score_raw = obj[0, 0]                               # (H, W)  已 sigmoid
        cls_score = sigmoid(cls[0])                              # (80, H, W) raw → sigmoid

        # 展开评分
        obj_flat = obj_score_raw.ravel()                         # (N,)
        cls_flat = cls_score.reshape(NUM_CLASSES, -1).T          # (N, 80)
        score = obj_flat[:, None] * cls_flat                     # (N, 80)

        max_score = score.max(axis=1)           # (N,)
        max_cls = score.argmax(axis=1)          # (N,)

        # 阈值过滤
        mask = max_score > conf_thresh
        if not mask.any():
            continue

        # 收集
        all_boxes.append(np.stack([
            x1.ravel()[mask], y1.ravel()[mask],
            x2.ravel()[mask], y2.ravel()[mask],
        ], axis=1))
        all_scores.append(max_score[mask])
        all_class_ids.append(max_cls[mask])

    if not all_boxes:
        return []

    boxes = np.vstack(all_boxes)
    scores = np.concatenate(all_scores)
    class_ids = np.concatenate(all_class_ids)

    # Clip to [0, 640]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 640)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 640)

    # 全类 NMS
    keep = nms(boxes, scores, iou_thresh)

    return [{
        'bbox': boxes[i].tolist(),
        'score': float(scores[i]),
        'class_id': int(class_ids[i]),
    } for i in keep]


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.6) -> list:
    """纯 NumPy NMS（跨类全局 NMS）"""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        ovr = w * h / (areas[i] + areas[order[1:]] - w * h)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


# ============================================================================
# 图像预处理
# ============================================================================

def letterbox(img: np.ndarray, target_size: int = 640) -> tuple:
    """
    Resize + pad 到 target_size × target_size，保持宽高比。
    填充色为 0（黑边），与 PP-YOLO-E 训练一致。

    返回:
        (padded, scale, pad_left, pad_top)
    """
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return padded, scale, left, top


def preprocess(frame: np.ndarray, target_size: int = 640) -> tuple:
    """
    相机 BGR 帧 → NPU 输入。

    返回:
        (blob, scale, left, top)
          blob: (1, 640, 640, 3) uint8 NHWC RGB
    """
    # BGR → RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Letterbox
    padded, scale, left, top = letterbox(rgb, target_size)
    # Add batch dim → (1, H, W, 3) uint8 NHWC
    blob = padded[None, ...]  # type: ignore
    return blob, scale, left, top


def scale_bbox_to_original(bbox, scale, left, top, orig_w, orig_h):
    """将 640×640 坐标映射回原始图像坐标"""
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(round((x1 - left) / scale)), orig_w - 1))
    y1 = max(0, min(int(round((y1 - top) / scale)), orig_h - 1))
    x2 = max(0, min(int(round((x2 - left) / scale)), orig_w - 1))
    y2 = max(0, min(int(round((y2 - top) / scale)), orig_h - 1))
    return [x1, y1, x2, y2]


def draw_detections(frame, detections):
    """画边界框 + 标签 + 置信度"""
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        cls_id = det['class_id']
        score = det['score']
        label = f"{COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f'cls_{cls_id}'} {score:.2f}"
        color = COCO_COLORS[cls_id % len(COCO_COLORS)]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


# ============================================================================
# 摄像头检测
# ============================================================================

def list_camera_devices(max_devices: int = 8) -> list:
    """扫描 /dev/video*，识别可用相机及其类型"""
    available = []
    for i in range(max_devices):
        path = f"/dev/video{i}"
        if not os.path.exists(path):
            continue
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            is_color = len(frame.shape) == 3 and frame.shape[2] >= 3
            if is_color:
                fps = cap.get(cv2.CAP_PROP_FPS)
                label = f"/dev/video{i}  —  📷 彩色 {w}×{h}  @ {fps:.0f} fps"
            else:
                label = f"/dev/video{i}  —  ⚫ 灰度 {w}×{h}"
            available.append({'index': i, 'label': label, 'color': is_color,
                              'width': w, 'height': h})
        cap.release()
    return available


def select_camera(device_idx: int = -1) -> int:
    """选择摄像头设备。未指定时自动选第一个彩色流。"""
    cams = list_camera_devices(8)
    if not cams:
        print("[CAM] ❌ 未检测到任何摄像头")
        sys.exit(1)

    if device_idx >= 0:
        if any(c['index'] == device_idx for c in cams):
            print(f"[CAM] 使用指定设备: /dev/video{device_idx}")
            return device_idx
        else:
            print(f"[WARN] 设备 /dev/video{device_idx} 不可用，尝试自动选择")
            device_idx = -1

    if device_idx < 0:
        # 首选彩色相机
        color_cams = [c for c in cams if c['color']]
        if color_cams:
            cam = color_cams[0]
            print(f"[CAM] 自动选择: {cam['label']}")
            return cam['index']
        # 降级到第一个可用
        cam = cams[0]
        print(f"[CAM] 自动选择（降级）: {cam['label']}")
        return cam['index']


# ============================================================================
# 主程序
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="PP-YOLO-E 实时目标检测（RK3588 NPU · COCO 80 类）"
    )
    parser.add_argument('--model', type=str,
                        default=os.path.expanduser('~/Desktop/1/ppyoloe_s.rknn'),
                        help='RKNN 模型路径（默认: ~/Desktop/1/ppyoloe_s.rknn）')
    parser.add_argument('--device', type=int, default=-1,
                        help='摄像头设备索引（默认: 自动选择）')
    parser.add_argument('--conf', type=float, default=0.35,
                        help='置信度阈值（默认: 0.35）')
    parser.add_argument('--iou', type=float, default=0.6,
                        help='NMS IoU 阈值（默认: 0.6）')
    parser.add_argument('--save', action='store_true',
                        help='保存带框帧到 ./detections/')
    parser.add_argument('--no-display', action='store_true',
                        help='无界面模式')
    parser.add_argument('--list-cameras', action='store_true',
                        help='列出可用摄像头并退出')
    parser.add_argument('--lib', type=str, default=None,
                        help='librknnrt.so 路径（默认自动查找）')
    return parser.parse_args()


def main():
    args = parse_args()

    # --list-cameras
    if args.list_cameras:
        cams = list_camera_devices(8)
        if not cams:
            print("[CAM] ❌ 未检测到摄像头")
        else:
            print(f"[CAM] 发现 {len(cams)} 个摄像头:")
            for c in cams:
                print(f"  {c['label']}")
        return

    # -------------------------------------------------------------------
    # 1. Init RKNN
    # -------------------------------------------------------------------
    print("[RKNN] 初始化 NPU 运行时...")
    rknn = RKNNApi(lib_path=args.lib)
    if not os.path.exists(args.model):
        print(f"[ERROR] 模型文件不存在: {args.model}")
        sys.exit(1)
    rknn.load_model(args.model)

    # -------------------------------------------------------------------
    # 2. Open camera
    # -------------------------------------------------------------------
    cam_idx = select_camera(args.device)
    print(f"[CAM] 打开 /dev/video{cam_idx} ...")
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[ERROR] 无法打开摄像头 /dev/video{cam_idx}")
        rknn.release()
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[CAM] 已打开: {actual_w}×{actual_h} @ ~30 fps")

    # 深度相机提示
    print("[NOTE] 深度相机的彩色流用于 YOLO 检测，深度数据未使用")

    # -------------------------------------------------------------------
    # 3. Save directory
    # -------------------------------------------------------------------
    if args.save:
        save_dir = os.path.join(os.path.dirname(__file__), 'detections_ppyoloe')
        os.makedirs(save_dir, exist_ok=True)
        print(f"[SAVE] → {save_dir}/")

    # -------------------------------------------------------------------
    # 4. Inference loop
    # -------------------------------------------------------------------
    frame_count = 0
    fps_ema = 0.0
    alpha = 0.1
    print("[INFO] 运行中... 按 'q' 或 ESC 退出")
    print("─" * 55)

    try:
        while True:
            t0 = time.perf_counter()

            # --- Read frame ---
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            orig_h, orig_w = frame.shape[:2]

            # --- Preprocess ---
            blob, scale, pad_left, pad_top = preprocess(frame, 640)

            # --- Inference (9 outputs) ---
            outputs = rknn.infer(blob, n_outputs=9)

            # --- Post-process ---
            detections = process_ppyoloe_outputs(
                outputs,
                conf_thresh=args.conf,
                iou_thresh=args.iou,
            )

            # --- Scale boxes to original image ---
            for det in detections:
                det['bbox'] = scale_bbox_to_original(
                    det['bbox'], scale, pad_left, pad_top, orig_w, orig_h
                )

            # --- Draw ---
            draw_detections(frame, detections)

            # --- FPS ---
            t1 = time.perf_counter()
            current_fps = 1.0 / (t1 - t0) if (t1 - t0) > 0 else 999
            if frame_count == 0:
                fps_ema = current_fps
            else:
                fps_ema = alpha * current_fps + (1 - alpha) * fps_ema

            # --- HUD overlay ---
            cv2.putText(frame, f"PP-YOLO-E FPS: {fps_ema:.1f}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)

            counts = defaultdict(int)
            for d in detections:
                counts[d['class_id']] += 1
            y_offset = 48
            for cid, cnt in sorted(counts.items(), key=lambda x: -x[1])[:8]:  # top-8
                name = COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else f'cls_{cid}'
                color = COCO_COLORS[cid % len(COCO_COLORS)]
                cv2.putText(frame, f"{name}: {cnt}", (8, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                y_offset += 20

            frame_count += 1

            # --- Display ---
            if not args.no_display:
                cv2.imshow("PP-YOLO-E Detection - RK3588 NPU", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    print("[INFO] 用户退出")
                    break

            # --- Log ---
            if frame_count % 30 == 0:
                print(f"  Frame {frame_count:>5d} | {len(detections)} objects | FPS: {fps_ema:.1f}")

            # --- Save ---
            if args.save:
                fname = f"ppyoloe_{frame_count:06d}.jpg"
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
