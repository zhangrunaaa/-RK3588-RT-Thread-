#!/usr/bin/env python3
"""
yolov5_detect.py — Real-time YOLOv5 detection using RKNN NPU (RK3588)

FIXED VERSION — 修复了3个关键bug:
  1. 移除双重sigmoid（ONNX输出已经是sigmoid后的值）
  2. 添加BGR→RGB转换
  3. 移除坐标重复缩放（坐标已在绝对像素空间）

Usage:
  python3 yolov5_detect_fixed.py
  python3 yolov5_detect_fixed.py --device 2 --conf 0.65

Labels: 0:Glass  1:Metal  2:Paper  3:Plastic  4:Waste
"""

import argparse
import ctypes
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# RKNN C API
# ---------------------------------------------------------------------------

class RKNNInput(ctypes.Structure):
    _fields_ = [
        ('index', ctypes.c_uint32),
        ('buf', ctypes.c_void_p),
        ('size', ctypes.c_uint32),
        ('pass_through', ctypes.c_uint8),
        ('type', ctypes.c_uint32),
        ('fmt', ctypes.c_uint32),
    ]

class RKNNOutput(ctypes.Structure):
    _fields_ = [
        ('want_float', ctypes.c_uint8),
        ('is_precise', ctypes.c_uint8),
        ('buf', ctypes.c_void_p),
        ('size', ctypes.c_uint32),
        ('id', ctypes.c_uint64),
    ]


class RKNNApi:
    def __init__(self, lib_path=None):
        if lib_path is None:
            lib_path = self._find_lib()
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"librknnrt.so not found at {lib_path}")
        self._lib = ctypes.CDLL(lib_path)
        self._ctx = ctypes.c_void_p(0)
        self._setup_prototypes()

    @staticmethod
    def _find_lib() -> str:
        candidates = [
            "/usr/local/lib/librknnrt.so",
            "/home/rock/Desktop/rock_ws/ros_ws/src/Orbbec_Doc/model/lib/librknnrt.so",
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        raise FileNotFoundError("librknnrt.so not found in any expected path")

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
            raise RuntimeError(f"rknn_init failed with code {ret}")
        print(f"[RKNN] Model loaded: {os.path.basename(model_path)}")

    def infer(self, input_image: np.ndarray) -> np.ndarray:
        """
        input_image: uint8 NHWC (640, 640, 3) RGB image
        Returns: float32 output array
        """
        if input_image.dtype != np.uint8:
            input_image = input_image.astype(np.uint8)
        img_bytes = input_image.tobytes()

        inp = RKNNInput()
        inp.index = 0
        inp.buf = ctypes.cast(ctypes.c_char_p(img_bytes), ctypes.c_void_p)
        inp.size = input_image.nbytes
        inp.pass_through = 0
        inp.type = 1   # UINT8
        inp.fmt = 0    # NHWC

        ret = self._lib.rknn_run(self._ctx, ctypes.byref(inp), 1)
        if ret != 0:
            raise RuntimeError(f"rknn_run failed with code {ret}")

        out = RKNNOutput()
        out.want_float = 1
        ret = self._lib.rknn_outputs_get(self._ctx, 1, ctypes.byref(out), 0)
        if ret != 0:
            raise RuntimeError(f"rknn_outputs_get failed with code {ret}")

        buf_ptr = ctypes.cast(out.buf, ctypes.POINTER(ctypes.c_ubyte * out.size))
        result = np.frombuffer(buf_ptr.contents, dtype=np.float32).copy()
        self._lib.rknn_outputs_release(self._ctx, 1, ctypes.byref(out))
        return result

    def release(self):
        if self._ctx:
            self._lib.rknn_destroy(self._ctx)
            self._ctx = ctypes.c_void_p(0)


# ---------------------------------------------------------------------------
# YOLOv5 post-processing
# ---------------------------------------------------------------------------

CLASS_NAMES = {0: "Glass", 1: "Metal", 2: "Paper", 3: "Plastic", 4: "Waste"}
CLASS_COLORS = {
    0: (200, 200, 0),
    1: (0, 200, 200),
    2: (0, 200, 0),
    3: (200, 0, 200),
    4: (100, 100, 200),
}


def letterbox(img: np.ndarray, target_size: int = 640) -> tuple:
    """Resize + pad to target_size, preserving aspect ratio. Like run_onnx.py."""
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    dw = (target_size - new_w) / 2
    dh = (target_size - new_h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, scale, (dw, dh)


def non_max_suppression(boxes, scores, class_ids, iou_thresh=0.5, score_thresh=0.65):
    if len(boxes) == 0:
        return []
    indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), score_thresh, iou_thresh)
    if isinstance(indices, tuple):
        return list(indices)
    return indices.flatten().tolist() if len(indices) > 0 else []


def parse_yolov5_output(
    output: np.ndarray,
    conf_thresh: float = 0.65,
    iou_thresh: float = 0.5,
) -> list:
    """
    Parse YOLOv5 ONNX/RKNN output.

    Output shape: (252000,) = 1 × 25200 × 10
    10 = [cx, cy, w, h, obj_conf, cls_0, cls_1, cls_2, cls_3, cls_4]

    CRITICAL: All values (obj_conf, class scores) are ALREADY through sigmoid
    in the ONNX model's Detect layer. Coordinates are ALREADY in absolute
    640×640 pixel space. Do NOT apply sigmoid again and do NOT scale coords!
    """
    preds = output.reshape(1, -1, 10)[0]  # (25200, 10)

    # Split — values are ALREADY sigmoided (from ONNX Detect layer)
    boxes_cxcywh = preds[:, :4]    # cx, cy, w, h — absolute 640×640 coords
    objness = preds[:, 4]          # objectness — already sigmoided
    class_scores = preds[:, 5:]    # class scores — already sigmoided

    # Confidence = objectness × max(class_score)
    cls_ids = np.argmax(class_scores, axis=1)
    cls_max = class_scores[np.arange(len(class_scores)), cls_ids]
    scores = objness * cls_max

    # Filter by confidence
    keep = scores > conf_thresh
    boxes_cxcywh = boxes_cxcywh[keep]
    scores = scores[keep]
    cls_ids = cls_ids[keep]

    if len(boxes_cxcywh) == 0:
        return []

    # Convert cx,cy,w,h → x1,y1,x2,y2 (already in absolute 640×640 coords)
    cx, cy, w, h = (boxes_cxcywh[:, i] for i in range(4))
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    # Clip to image bounds
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 640)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 640)

    # Per-class NMS
    keep_indices = []
    for c in np.unique(cls_ids):
        cls_mask = cls_ids == c
        c_boxes = boxes[cls_mask]
        c_scores = scores[cls_mask]
        nms_keep = non_max_suppression(c_boxes, c_scores, np.full(len(c_boxes), c),
                                       iou_thresh=iou_thresh, score_thresh=0.0)
        global_idx = np.where(cls_mask)[0][nms_keep]
        keep_indices.extend(global_idx.tolist())

    if not keep_indices:
        return []

    keep_indices = np.array(keep_indices)
    return [{
        'bbox': boxes[keep_indices][i].tolist(),
        'score': float(scores[keep_indices][i]),
        'class_id': int(cls_ids[keep_indices][i]),
    } for i in range(len(keep_indices))]


def scale_bbox_to_original(bbox, scale, pad, orig_w, orig_h):
    """Map boxes from 640×640 back to original image size (matches run_onnx.py)."""
    dw, dh = pad
    x1, y1, x2, y2 = bbox
    x1 = (x1 - dw) / scale
    y1 = (y1 - dh) / scale
    x2 = (x2 - dw) / scale
    y2 = (y2 - dh) / scale
    w_orig, h_orig = orig_w, orig_h
    x1 = max(0, min(int(x1), w_orig - 1))
    y1 = max(0, min(int(y1), h_orig - 1))
    x2 = max(0, min(int(x2), w_orig - 1))
    y2 = max(0, min(int(y2), h_orig - 1))
    return [x1, y1, x2, y2]


def draw_detections(frame, detections):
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv5 real-time detection (RK3588 NPU)")
    parser.add_argument('--model', type=str,
                        default=os.path.join(os.path.dirname(__file__), 'model', 'yolov5s.rknn'),
                        help='YOLOv5 RKNN model path')
    parser.add_argument('--device', type=int, default=0, help='Camera device index')
    parser.add_argument('--width', type=int, default=640, help='Capture width')
    parser.add_argument('--height', type=int, default=480, help='Capture height')
    parser.add_argument('--conf', type=float, default=0.65, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.5, help='NMS IoU threshold')
    parser.add_argument('--save', action='store_true', help='Save frames')
    parser.add_argument('--no-display', action='store_true', help='Headless mode')
    return parser.parse_args()


def main():
    args = parse_args()

    # --- RKNN ---
    print("[YOLOv5] Initializing RK3588 NPU...")
    rknn = RKNNApi()
    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        sys.exit(1)
    rknn.load_model(args.model)

    # --- Camera ---
    print(f"[CAM] Opening /dev/video{args.device} ...")
    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.device}")
        rknn.release(); sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 15)
    print(f"[CAM] Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    # --- Save dir ---
    if args.save:
        save_dir = os.path.join(os.path.dirname(__file__), 'detections')
        os.makedirs(save_dir, exist_ok=True)
        print(f"[SAVE] → {save_dir}/")

    # --- Loop ---
    frame_count = 0
    fps_history = []
    fps = 0.0
    print("[YOLOv5] Running... press 'q' or ESC to quit")
    print("─" * 50)

    try:
        while True:
            t0 = time.perf_counter()

            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            orig_h, orig_w = frame.shape[:2]

            # FIX 1: BGR → RGB conversion (match ONNX preprocessing)
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Preprocess: letterbox to 640×640 (uint8, NHWC, RGB)
            input_blob, scale, pad = letterbox(img_rgb, 640)
            # input_blob is uint8 NHWC RGB — RKNN handles /255 via mean/std config

            # Inference
            outputs = rknn.infer(input_blob)  # (252000,) float32

            # Post-process (FIX 2 & 3 inside: no sigmoid, no *= 640)
            detections = parse_yolov5_output(outputs, conf_thresh=args.conf, iou_thresh=args.iou)

            # Scale boxes back to original frame
            for det in detections:
                det['bbox'] = scale_bbox_to_original(
                    det['bbox'], scale, pad, orig_w, orig_h
                )

            # Draw (frame is BGR from OpenCV, works for display)
            draw_detections(frame, detections)

            # FPS
            t1 = time.perf_counter()
            fps_history.append(1.0 / (t1 - t0) if (t1 - t0) > 0 else 0)
            if len(fps_history) > 30:
                fps_history.pop(0)
            fps = sum(fps_history) / len(fps_history)

            cv2.putText(frame, f"YOLOv5 FPS: {fps:.1f}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
            counts = defaultdict(int)
            for d in detections:
                counts[d['class_id']] += 1
            y = 48
            for cid, cnt in sorted(counts.items()):
                cv2.putText(frame, f"{CLASS_NAMES.get(cid, '?')}: {cnt}", (8, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLASS_COLORS.get(cid, (255, 255, 255)), 1, cv2.LINE_AA)
                y += 20

            frame_count += 1
            if not args.no_display:
                cv2.imshow("YOLOv5 - RK3588 NPU", frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break

            if frame_count % 30 == 0:
                print(f"  Frame {frame_count} | {len(detections)} objects | FPS: {fps:.1f}")

            if args.save:
                cv2.imwrite(os.path.join(save_dir, f"v5_{frame_count:06d}.jpg"), frame)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        rknn.release()
        print("[DONE]")


if __name__ == "__main__":
    main()
