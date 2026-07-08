#!/usr/bin/env python3
"""
yolo_detect.py — Real-time YOLO detection on camera using RKNN NPU (RK3588)

Usage:
  python3 yolo_detect.py                        # Camera /dev/video0, 640x480
  python3 yolo_detect.py --device 2             # Use /dev/video2
  python3 yolo_detect.py --width 1280 --height 720
  python3 yolo_detect.py --save                 # Save annotated frames to ./detections/

Requirements:
  - librknnrt.so  (in LD_LIBRARY_PATH or /usr/local/lib/)
  - numpy, opencv-python
  - yolo11.rknn in same directory (or specify --model)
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
# RKNN C API bindings (via ctypes, avoids rknn-toolkit2 Python package)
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
    """Thin wrapper around librknnrt.so C API."""

    # Tensor types
    TENSOR_UINT8 = 1
    TENSOR_FLOAT16 = 7
    TENSOR_FLOAT32 = 9

    # Tensor formats
    TENSOR_NHWC = 0
    TENSOR_NCHW = 1

    def __init__(self, lib_path: str = None):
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
            len(model_data),
            0, None
        )
        if ret != 0:
            raise RuntimeError(f"rknn_init failed with code {ret}")
        print(f"[RKNN] Model loaded: {os.path.basename(model_path)}")

    def infer(self, input_image: np.ndarray) -> np.ndarray:
        """Run inference on a uint8 NHWC image. Returns float32 output array."""
        if input_image.dtype != np.uint8:
            input_image = input_image.astype(np.uint8)
        img_bytes = input_image.tobytes()

        inp = RKNNInput()
        inp.index = 0
        inp.buf = ctypes.cast(ctypes.c_char_p(img_bytes), ctypes.c_void_p)
        inp.size = input_image.nbytes
        inp.pass_through = 0
        inp.type = self.TENSOR_UINT8
        inp.fmt = self.TENSOR_NHWC

        ret = self._lib.rknn_run(self._ctx, ctypes.byref(inp), 1)
        if ret != 0:
            raise RuntimeError(f"rknn_run failed with code {ret}")

        # Get single output (YOLOv11 style)
        out = RKNNOutput()
        out.want_float = 1  # auto-convert to float32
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
# YOLO post-processing
# ---------------------------------------------------------------------------

CLASS_NAMES = {0: "Glass", 1: "Metal", 2: "Paper", 3: "Plastic", 4: "Waste"}
NUM_CLASSES = 5
# COCO class colors (BGR) — assigned per class index
CLASS_COLORS = {
    0: (200, 200, 0),    # Glass — cyan-ish
    1: (0, 200, 200),    # Metal — yellow
    2: (0, 200, 0),      # Paper — green
    3: (200, 0, 200),    # Plastic — magenta
    4: (100, 100, 200),  # Waste — orange
}


def letterbox(img: np.ndarray, target_size: int = 640) -> tuple:
    """Resize image with padded letterbox to target_size x target_size."""
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    x_off = (target_size - new_w) // 2
    y_off = (target_size - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas, scale, x_off, y_off


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def non_max_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_thresh: float = 0.5,
    score_thresh: float = 0.68,
) -> list:
    """Class-aware NMS using OpenCV's NMSBoxes."""
    if len(boxes) == 0:
        return []
    indices = cv2.dnn.NMSBoxes(
        boxes.tolist(), scores.tolist(), score_thresh, iou_thresh
    )
    if isinstance(indices, tuple):  # older OpenCV returns tuple
        return list(indices)
    return indices.flatten().tolist() if len(indices) > 0 else []


def parse_yolo_output(
    output: np.ndarray,
    conf_thresh: float = 0.68,
    iou_thresh: float = 0.5,
) -> list:
    """
    Parse YOLOv8/v11 single-output format.
    Output shape: (75600,) = 1 × 9 × 8400  (9 = cx,cy,w,h + 5 class scores)
    Returns list of dicts: [{ 'bbox': [x1,y1,x2,y2], 'score': float, 'class_id': int }]
    """
    # Reshape to (1, 9, 8400) then squeeze → (9, 8400) → transpose → (8400, 9)
    predictions = output.reshape(1, 9, -1)[0]  # (9, 8400)
    predictions = predictions.T  # (8400, 9)

    bbox = predictions[:, :4]   # (8400, 4)  cx, cy, w, h
    scores = predictions[:, 4:]  # (8400, 5) class scores (post-sigmoid probabilities)

    # Convert xywh → xyxy (relative coords 0..1)
    boxes_xyxy = np.zeros_like(bbox)
    boxes_xyxy[:, 0] = bbox[:, 0] - bbox[:, 2] / 2  # x1
    boxes_xyxy[:, 1] = bbox[:, 1] - bbox[:, 3] / 2  # y1
    boxes_xyxy[:, 2] = bbox[:, 0] + bbox[:, 2] / 2  # x2
    boxes_xyxy[:, 3] = bbox[:, 1] + bbox[:, 3] / 2  # y2

    # Per-class confidence (model outputs probabilities directly)
    max_scores = scores.max(axis=1)
    class_ids = scores.argmax(axis=1)

    # Filter by confidence threshold
    keep = max_scores > conf_thresh
    if not keep.any():
        return []

    boxes_xyxy = boxes_xyxy[keep]
    scores_keep = max_scores[keep]
    class_ids_keep = class_ids[keep]

    # Convert to pixel coords (0..1 relative to 640) → absolute
    # The model was trained on 640x640 letterbox, so coords are relative to the
    # padded image. We'll scale back to original later.
    boxes_xyxy *= 640

    # NMS (in pixel coords at 640 scale)
    boxes_list = boxes_xyxy.tolist()
    indices = non_max_suppression(
        np.array(boxes_list),
        scores_keep,
        class_ids_keep,
        iou_thresh=iou_thresh,
        score_thresh=conf_thresh,
    )

    results = []
    for idx in indices:
        x1, y1, x2, y2 = boxes_xyxy[idx]
        results.append({
            'bbox': [float(x1), float(y1), float(x2), float(y2)],
            'score': float(scores_keep[idx]),
            'class_id': int(class_ids_keep[idx]),
        })
    return results


def scale_bbox_to_original(
    bbox: list, scale: float, x_off: int, y_off: int, orig_w: int, orig_h: int
) -> list:
    """
    Convert bbox from letterbox-640 coords back to original image coords.
    bbox: [x1, y1, x2, y2] in 640x640 letterbox space.
    """
    x1, y1, x2, y2 = bbox
    # Remove padding offset
    x1 = (x1 - x_off) / scale
    y1 = (y1 - y_off) / scale
    x2 = (x2 - x_off) / scale
    y2 = (y2 - y_off) / scale
    # Clamp to image boundaries
    x1 = max(0, min(x1, orig_w - 1))
    y1 = max(0, min(y1, orig_h - 1))
    x2 = max(0, min(x2, orig_w - 1))
    y2 = max(0, min(y2, orig_h - 1))
    return [int(x1), int(y1), int(x2), int(y2)]


def draw_detections(frame: np.ndarray, detections: list):
    """Draw bounding boxes and labels on the frame."""
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        cls_id = det['class_id']
        score = det['score']
        label = f"{CLASS_NAMES.get(cls_id, f'class_{cls_id}')} {score:.2f}"
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Camera + main loop
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="RK3588 YOLO real-time detection")
    parser.add_argument('--model', type=str,
                        default=os.path.join(os.path.dirname(__file__), 'yolo11.rknn'),
                        help='Path to RKNN model file')
    parser.add_argument('--device', type=int, default=0,
                        help='Camera device index (default: 0)')
    parser.add_argument('--width', type=int, default=640,
                        help='Camera capture width (default: 640)')
    parser.add_argument('--height', type=int, default=480,
                        help='Camera capture height (default: 480)')
    parser.add_argument('--input-size', type=int, default=640,
                        help='Model input size (default: 640)')
    parser.add_argument('--conf', type=float, default=0.68,
                        help='Confidence threshold (default: 0.68)')
    parser.add_argument('--iou', type=float, default=0.5,
                        help='NMS IoU threshold (default: 0.5)')
    parser.add_argument('--save', action='store_true',
                        help='Save annotated frames to ./detections/')
    parser.add_argument('--no-display', action='store_true',
                        help='Run headless (no GUI window — for remote use)')
    return parser.parse_args()


def main():
    args = parse_args()

    # -----------------------------------------------------------------------
    # 1. Initialize RKNN
    # -----------------------------------------------------------------------
    print("[RKNN] Initializing NPU runtime...")
    rknn = RKNNApi()
    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        sys.exit(1)
    rknn.load_model(args.model)
    print("[RKNN] Ready for inference")

    # -----------------------------------------------------------------------
    # 2. Open camera (same as web_control.py: cv2.VideoCapture(0))
    # -----------------------------------------------------------------------
    print(f"[CAM] Opening camera /dev/video{args.device} ...")
    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera device {args.device}")
        rknn.release()
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 15)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[CAM] Camera opened: {actual_w}x{actual_h} @ ~15 FPS")

    # -----------------------------------------------------------------------
    # 3. Optional: save directory
    # -----------------------------------------------------------------------
    if args.save:
        save_dir = os.path.join(os.path.dirname(__file__), 'detections')
        os.makedirs(save_dir, exist_ok=True)
        print(f"[SAVE] Saving frames to {save_dir}/")

    # -----------------------------------------------------------------------
    # 4. Inference loop
    # -----------------------------------------------------------------------
    frame_count = 0
    fps_history = []
    fps = 0.0
    print("[INFO] Press 'q' or ESC to quit")
    print("─" * 50)

    try:
        while True:
            loop_start = time.perf_counter()

            # --- Read frame ---
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARN] Failed to grab frame")
                time.sleep(0.1)
                continue

            orig_h, orig_w = frame.shape[:2]

            # --- Preprocess: letterbox resize to 640x640 ---
            input_blob, scale, x_off, y_off = letterbox(frame, args.input_size)

            # --- Inference ---
            outputs = rknn.infer(input_blob)

            # --- Post-process ---
            detections = parse_yolo_output(outputs, conf_thresh=args.conf, iou_thresh=args.iou)

            # --- Scale bboxes back to original image ---
            for det in detections:
                det['bbox'] = scale_bbox_to_original(
                    det['bbox'], scale, x_off, y_off, orig_w, orig_h
                )

            # --- Draw ---
            draw_detections(frame, detections)

            # --- FPS overlay ---
            loop_time = time.perf_counter() - loop_start
            fps_history.append(1.0 / loop_time if loop_time > 0 else 0)
            if len(fps_history) > 30:
                fps_history.pop(0)
            fps = sum(fps_history) / len(fps_history)
            cv2.putText(frame, f"FPS: {fps:.1f}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)

            # Class counts
            counts = defaultdict(int)
            for d in detections:
                counts[d['class_id']] += 1
            y_offset = 48
            for cid, cnt in sorted(counts.items()):
                label = f"{CLASS_NAMES.get(cid, '?')}: {cnt}"
                cv2.putText(frame, label, (8, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLASS_COLORS.get(cid, (255, 255, 255)), 1, cv2.LINE_AA)
                y_offset += 20

            # --- Show / Log ---
            frame_count += 1
            if not args.no_display:
                cv2.imshow("YOLO Detection - RK3588 NPU", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):  # q or ESC
                    print("[INFO] User quit")
                    break

            # Status line every 30 frames
            if frame_count % 30 == 0:
                print(f"  Frame {frame_count} | {len(detections)} objects | FPS: {fps:.1f}")

            # --- Save ---
            if args.save:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                fname = f"det_{timestamp}_{frame_count:06d}.jpg"
                cv2.imwrite(os.path.join(save_dir, fname), frame)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    finally:
        print("[CLEANUP] Releasing resources...")
        cap.release()
        cv2.destroyAllWindows()
        rknn.release()
        print("[DONE] Exited cleanly")


if __name__ == "__main__":
    main()
