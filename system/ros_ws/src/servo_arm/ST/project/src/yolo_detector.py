#!/usr/bin/env python3
"""
yolo_detector.py — 共享 YOLO 检测模块 (RK3588 NPU + USB 相机)

同时支持 yolo11.rknn (YOLOv8/v11) 和 yolov5s.rknn (YOLOv5) 模型，
统一预处理/后处理接口，供 web_control.py 及独立检测脚本调用。

用法:
    from yolo_detector import YOLODetector
    detector = YOLODetector()
    detections = detector.detect(frame)           # → list of dicts
    frame = detector.draw(frame, detections)      # 画框（原地修改）
    # 或一步完成:
    detections = detector.detect_and_draw(frame)
    detector.release()

依赖:
    - librknnrt.so （通过 ctypes 绑定，无需 rknn-toolkit2）
    - numpy, opencv-python
"""

import ctypes
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# RKNN C API 绑定 (ctypes)
# ---------------------------------------------------------------------------

class _RKNNInput(ctypes.Structure):
    _fields_ = [
        ('index', ctypes.c_uint32),
        ('buf', ctypes.c_void_p),
        ('size', ctypes.c_uint32),
        ('pass_through', ctypes.c_uint8),
        ('type', ctypes.c_uint32),
        ('fmt', ctypes.c_uint32),
    ]


class _RKNNOutput(ctypes.Structure):
    _fields_ = [
        ('want_float', ctypes.c_uint8),
        ('is_precise', ctypes.c_uint8),
        ('buf', ctypes.c_void_p),
        ('size', ctypes.c_uint32),
        ('id', ctypes.c_uint64),
    ]


class _RKNNApi:
    """轻量 librknnrt.so 封装 — 与原始 yolo_detect.py 保持一致。"""

    TENSOR_UINT8 = 1
    TENSOR_FLOAT16 = 7
    TENSOR_FLOAT32 = 9
    TENSOR_NHWC = 0
    TENSOR_NCHW = 1

    def __init__(self, lib_path: str = "/usr/local/lib/librknnrt.so"):
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"librknnrt.so 未找到: {lib_path}")
        self._lib = ctypes.CDLL(lib_path)
        self._ctx = ctypes.c_void_p(0)
        self._setup_prototypes()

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
        L.rknn_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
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

    def load_model(self, model_path: str):
        with open(model_path, 'rb') as f:
            model_data = f.read()
        ret = self._lib.rknn_init(
            ctypes.byref(self._ctx),
            ctypes.c_char_p(model_data),
            len(model_data), 0, None,
        )
        if ret != 0:
            raise RuntimeError(f"rknn_init 失败, code={ret}")
        print(f"[RKNN] 模型已加载: {os.path.basename(model_path)}")

    def infer(self, input_image: np.ndarray) -> np.ndarray:
        """输入: uint8 NHWC 图像 → 输出: float32 数组"""
        if input_image.dtype != np.uint8:
            input_image = input_image.astype(np.uint8)
        img_bytes = input_image.tobytes()

        inp = _RKNNInput()
        inp.index = 0
        inp.buf = ctypes.cast(ctypes.c_char_p(img_bytes), ctypes.c_void_p)
        inp.size = input_image.nbytes
        inp.pass_through = 0
        inp.type = self.TENSOR_UINT8
        inp.fmt = self.TENSOR_NHWC

        ret = self._lib.rknn_run(self._ctx, ctypes.byref(inp), 1)
        if ret != 0:
            raise RuntimeError(f"rknn_run 失败, code={ret}")

        out = _RKNNOutput()
        out.want_float = 1
        ret = self._lib.rknn_outputs_get(self._ctx, 1, ctypes.byref(out), 0)
        if ret != 0:
            raise RuntimeError(f"rknn_outputs_get 失败, code={ret}")

        buf_ptr = ctypes.cast(out.buf, ctypes.POINTER(ctypes.c_ubyte * out.size))
        result = np.frombuffer(buf_ptr.contents, dtype=np.float32).copy()
        self._lib.rknn_outputs_release(self._ctx, 1, ctypes.byref(out))
        return result

    def release(self):
        if self._ctx:
            self._lib.rknn_destroy(self._ctx)
            self._ctx = ctypes.c_void_p(0)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

CLASS_NAMES = {0: "Glass", 1: "Metal", 2: "Paper", 3: "Plastic", 4: "Waste"}

CLASS_COLORS = {
    0: (200, 200, 0),    # Glass — 青
    1: (0, 200, 200),    # Metal — 黄
    2: (0, 200, 0),      # Paper — 绿
    3: (200, 0, 200),    # Plastic — 品红
    4: (100, 100, 200),  # Waste — 橙
}

_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir, os.pardir, "yoloModel",
)

_DEFAULT_MODEL_CANDIDATES = [
    os.path.join(_MODEL_DIR, "yolo11.rknn"),
    os.path.join(_MODEL_DIR, "yolov5s.rknn"),
]

# ---------------------------------------------------------------------------
# 预处理 / 后处理
# ---------------------------------------------------------------------------


def letterbox(img: np.ndarray, target_size: int = 640):
    """等比例缩放 + 填充到 target_size×target_size, 返回 (padded, scale, x_off, y_off)。"""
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


def non_max_suppression(boxes, scores, class_ids, iou_thresh=0.5, score_thresh=0.68):
    """基于 OpenCV 的类别感知 NMS。"""
    if len(boxes) == 0:
        return []
    indices = cv2.dnn.NMSBoxes(
        boxes.tolist(), scores.tolist(), score_thresh, iou_thresh,
    )
    if isinstance(indices, tuple):
        return list(indices)
    return indices.flatten().tolist() if len(indices) > 0 else []


def _parse_yolo11_output(output: np.ndarray, conf_thresh=0.68, iou_thresh=0.5):
    """
    解析 YOLOv8/v11 单输出格式 (1, 9, 8400)。
    9 = cx, cy, w, h + 5 类得分 (已 sigmoid)。
    """
    preds = output.reshape(1, 9, -1)[0].T  # (8400, 9)
    bbox = preds[:, :4]      # cx, cy, w, h (relative 0..1)
    scores = preds[:, 4:]    # class probabilities

    # xywh → xyxy (relative)
    boxes_xyxy = np.zeros_like(bbox)
    boxes_xyxy[:, 0] = bbox[:, 0] - bbox[:, 2] / 2
    boxes_xyxy[:, 1] = bbox[:, 1] - bbox[:, 3] / 2
    boxes_xyxy[:, 2] = bbox[:, 0] + bbox[:, 2] / 2
    boxes_xyxy[:, 3] = bbox[:, 1] + bbox[:, 3] / 2

    max_scores = scores.max(axis=1)
    class_ids = scores.argmax(axis=1)

    keep = max_scores > conf_thresh
    if not keep.any():
        return []

    boxes_xyxy = boxes_xyxy[keep]
    scores_keep = max_scores[keep]
    class_ids_keep = class_ids[keep]

    # 相对坐标 → 640 像素坐标
    boxes_xyxy *= 640

    indices = non_max_suppression(
        boxes_xyxy, scores_keep, class_ids_keep,
        iou_thresh=iou_thresh, score_thresh=conf_thresh,
    )
    return [{
        'bbox': boxes_xyxy[idx].tolist(),
        'score': float(scores_keep[idx]),
        'class_id': int(class_ids_keep[idx]),
    } for idx in indices]


# ---------------------------------------------------------------------------
# YOLODetector 主类
# ---------------------------------------------------------------------------


class YOLODetector:
    """
    统一的 YOLO 检测器。

    - 自动寻找 yoloModel/ 下的 .rknn 模型 (优先 yolo11.rknn)
    - 自动识别模型类型 (yolo11 / yolov5) 并应用对应后处理
    - 提供 detect() / draw() / detect_and_draw() 接口
    - 提供 auto_camera() 静态方法自动检测 USB 相机索引
    """

    def __init__(self, model_path: str = None,
                 conf_thresh: float = 0.68,
                 iou_thresh: float = 0.5):
        # ---- 自动寻找模型 ----
        if model_path is None:
            for c in _DEFAULT_MODEL_CANDIDATES:
                if os.path.exists(c):
                    model_path = c
                    break
        if not model_path or not os.path.exists(model_path):
            candidates = _DEFAULT_MODEL_CANDIDATES
            raise FileNotFoundError(
                f"未找到 RKNN 模型文件。请将 .rknn 放入 {_MODEL_DIR}/\n"
                f"  尝试路径: {candidates}"
            )

        self.model_path = model_path
        self.model_name = os.path.basename(model_path).lower()
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.input_size = 640
        self._need_bgr2rgb = "yolov5" in self.model_name  # YOLOv5 需 RGB

        print(f"[YOLO] 初始化检测器… 模型={self.model_name}")
        self._rknn = _RKNNApi()
        self._rknn.load_model(model_path)
        print(f"[YOLO] 检测器就绪 (conf={conf_thresh}, iou={iou_thresh})")

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> list:
        """
        对 BGR 帧运行检测。
        返回 [{ 'bbox':[x1,y1,x2,y2], 'score':float, 'class_id':int }, ...]
        """
        orig_h, orig_w = frame.shape[:2]

        # BGR → RGB (仅 YOLOv5 需要)
        img = frame
        if self._need_bgr2rgb:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Letterbox → 640×640
        input_blob, scale, x_off, y_off = letterbox(img, self.input_size)

        # 推理
        outputs = self._rknn.infer(input_blob)

        # 后处理 (模型格式自动识别)
        if "yolov5" in self.model_name:
            detections = self._parse_yolov5_output(
                outputs, self.conf_thresh, self.iou_thresh,
            )
        else:
            detections = _parse_yolo11_output(
                outputs, self.conf_thresh, self.iou_thresh,
            )

        # 坐标缩放回原始图像
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            x1 = max(0, min((x1 - x_off) / scale, orig_w - 1))
            y1 = max(0, min((y1 - y_off) / scale, orig_h - 1))
            x2 = max(0, min((x2 - x_off) / scale, orig_w - 1))
            y2 = max(0, min((y2 - y_off) / scale, orig_h - 1))
            det['bbox'] = [int(x1), int(y1), int(x2), int(y2)]

        return detections

    def draw(self, frame: np.ndarray, detections: list):
        """在帧上绘制检测框和标签（原地修改 frame）。"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cls_id = det['class_id']
            score = det['score']
            label = f"{CLASS_NAMES.get(cls_id, f'cls_{cls_id}')} {score:.2f}"
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    def detect_and_draw(self, frame: np.ndarray) -> list:
        """检测 + 画框一步完成。返回检测结果列表。"""
        detections = self.detect(frame)
        self.draw(frame, detections)
        return detections

    def release(self):
        """释放 NPU 资源。"""
        self._rknn.release()

    # ------------------------------------------------------------------
    # YOLOv5 特化后处理
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_yolov5_output(output: np.ndarray, conf_thresh=0.65, iou_thresh=0.5):
        """
        解析 YOLOv5 输出 (25200, 10)。
        10 = [cx, cy, w, h, obj_conf, cls0, cls1, cls2, cls3, cls4]
        所有值已过 sigmoid，坐标已是绝对 640×640 像素。
        """
        preds = output.reshape(1, -1, 10)[0]

        cx, cy, w, h = (preds[:, i] for i in range(4))
        objness = preds[:, 4]
        class_scores = preds[:, 5:]

        cls_ids = np.argmax(class_scores, axis=1)
        cls_max = class_scores[np.arange(len(class_scores)), cls_ids]
        scores = objness * cls_max

        keep = scores > conf_thresh
        if not keep.any():
            return []

        cx, cy, w, h = cx[keep], cy[keep], w[keep], h[keep]
        scores = scores[keep]
        cls_ids = cls_ids[keep]

        # cx,cy,w,h → x1,y1,x2,y2 （已在 640 像素空间）
        x1 = np.clip(cx - w / 2, 0, 640)
        y1 = np.clip(cy - h / 2, 0, 640)
        x2 = np.clip(cx + w / 2, 0, 640)
        y2 = np.clip(cy + h / 2, 0, 640)
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        # 逐类 NMS
        keep_indices = []
        for c in np.unique(cls_ids):
            mask = cls_ids == c
            c_boxes = boxes[mask]
            c_scores = scores[mask]
            nms_keep = non_max_suppression(
                c_boxes, c_scores, np.full(len(c_boxes), c),
                iou_thresh=iou_thresh, score_thresh=0.0,
            )
            global_idx = np.where(mask)[0][nms_keep]
            keep_indices.extend(global_idx.tolist())

        if not keep_indices:
            return []

        keep_indices = np.array(keep_indices)
        return [{
            'bbox': boxes[keep_indices][i].tolist(),
            'score': float(scores[keep_indices][i]),
            'class_id': int(cls_ids[keep_indices][i]),
        } for i in range(len(keep_indices))]

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    @staticmethod
    def auto_camera(max_index: int = 4) -> int:
        """
        自动检测 USB 相机设备索引。
        依次 /dev/video0~{max_index-1}, 返回第一个能读到帧的设备。
        均失败则返回 0。
        """
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None and frame.size > 0:
                    print(f"[CAM] 检测到 USB 相机: /dev/video{i}")
                    return i
                print(f"[CAM] /dev/video{i} 已打开但无法读取帧")
            else:
                print(f"[CAM] /dev/video{i} 无法打开")
        print("[CAM] 未检测到可用相机, 默认使用 /dev/video0")
        return 0

    @staticmethod
    def find_available_model() -> str:
        """查找 yoloModel/ 下第一个可用的 .rknn 模型, 返回路径或 None。"""
        for c in _DEFAULT_MODEL_CANDIDATES:
            if os.path.exists(c):
                return c
        return None


# ---------------------------------------------------------------------------
# 简易命令行入口 (调试用)
# ---------------------------------------------------------------------------

def _demo():
    """独立运行: python3 yolo_detector.py [--device N]"""
    import argparse

    parser = argparse.ArgumentParser(description="YOLO Detector 调试")
    parser.add_argument('--device', type=int, default=None,
                        help='相机索引 (默认自动检测)')
    parser.add_argument('--conf', type=float, default=0.68)
    parser.add_argument('--model', type=str, default=None)
    args = parser.parse_args()

    device = args.device if args.device is not None else YOLODetector.auto_camera()

    print(f"[INFO] 使用相机 /dev/video{device}")

    model_path = args.model or YOLODetector.find_available_model()
    detector = YOLODetector(model_path, conf_thresh=args.conf)

    cap = cv2.VideoCapture(device)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)

    print("[INFO] 按 q 退出, d 切换检测开关")
    enabled = True
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            if enabled:
                detector.detect_and_draw(frame)

            # FPS
            frame_count += 1
            cv2.putText(frame, f"{'DET' if enabled else 'PASS'} | f:{frame_count}",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

            cv2.imshow("YOLO Detector Debug", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                enabled = not enabled
                print(f"[INFO] 检测: {'ON' if enabled else 'OFF'}")

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.release()
        print("[DONE]")


if __name__ == "__main__":
    _demo()
