#!/usr/bin/env python3
"""
yolo_onnx_detect.py — Real-time YOLO detection on camera using ONNX Runtime (CPU)

Usage:
  python3 yolo_onnx_detect.py
  python3 yolo_onnx_detect.py --device 2
  python3 yolo_onnx_detect.py --conf 0.5 --save

Requirements:
  pip install onnxruntime numpy opencv-python
"""

import argparse
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# ONNX session
# ---------------------------------------------------------------------------

def create_session(model_path: str):
    """Create ONNX Runtime inference session."""
    import onnxruntime as ort
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    print(f"[ONNX] Model loaded: {os.path.basename(model_path)}")
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    print(f"  Input:  {inp.name}  shape={inp.shape}  type={inp.type}")
    print(f"  Output: {out.name} shape={out.shape}  type={out.type}")
    return sess, inp.name, out.name


# ---------------------------------------------------------------------------
# YOLO post-processing
# ---------------------------------------------------------------------------

CLASS_NAMES = {0: "Glass", 1: "Metal", 2: "Paper", 3: "Plastic", 4: "Waste"}
NUM_CLASSES = 5
CLASS_COLORS = {
    0: (200, 200, 0),    # Glass — cyan
    1: (0, 200, 200),    # Metal — yellow
    2: (0, 200, 0),      # Paper — green
    3: (200, 0, 200),    # Plastic — magenta
    4: (100, 100, 200),  # Waste — orange
}


def letterbox(img: np.ndarray, target_size: int = 640) -> tuple:
    """Resize image with padded letterbox to target_size × target_size."""
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    x_off = (target_size - new_w) // 2
    y_off = (target_size - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas, scale, x_off, y_off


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
    if isinstance(indices, tuple):
        return list(indices)
    return indices.flatten().tolist() if len(indices) > 0 else []


def parse_yolo_output(
    output: np.ndarray,
    conf_thresh: float = 0.68,
    iou_thresh: float = 0.5,
) -> list:
    """
    Parse YOLOv8/v11 ONNX output.
    Output shape: (1, 9, 8400) → squeeze → (9, 8400) → transpose → (8400, 9)
    9 = cx, cy, w, h + 5 class scores
    """
    predictions = output[0]  # (9, 8400)
    predictions = predictions.T  # (8400, 9)

    bbox = predictions[:, :4]
    scores = predictions[:, 4:]

    # xywh → xyxy
    boxes_xyxy = np.zeros_like(bbox)
    boxes_xyxy[:, 0] = bbox[:, 0] - bbox[:, 2] / 2  # x1
    boxes_xyxy[:, 1] = bbox[:, 1] - bbox[:, 3] / 2  # y1
    boxes_xyxy[:, 2] = bbox[:, 0] + bbox[:, 2] / 2  # x2
    boxes_xyxy[:, 3] = bbox[:, 1] + bbox[:, 3] / 2  # y2

    max_scores = scores.max(axis=1)
    class_ids = scores.argmax(axis=1)

    keep = max_scores > conf_thresh
    if not keep.any():
        return []

    boxes_xyxy = boxes_xyxy[keep]
    scores_keep = max_scores[keep]
    class_ids_keep = class_ids[keep]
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


def scale_bbox_to_original(
    bbox: list, scale: float, x_off: int, y_off: int, orig_w: int, orig_h: int
) -> list:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min((x1 - x_off) / scale, orig_w - 1))
    y1 = max(0, min((y1 - y_off) / scale, orig_h - 1))
    x2 = max(0, min((x2 - x_off) / scale, orig_w - 1))
    y2 = max(0, min((y2 - y_off) / scale, orig_h - 1))
    return [int(x1), int(y1), int(x2), int(y2)]


def draw_detections(frame: np.ndarray, detections: list):
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        cls_id = det['class_id']
        score = det['score']
        label = f"{CLASS_NAMES.get(cls_id, f'class_{cls_id}')} {score:.2f}"
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Preprocess for ONNX
# ---------------------------------------------------------------------------

def preprocess(frame: np.ndarray, target_size: int = 640) -> tuple:
    """
    Convert camera frame → ONNX input blob.
    Returns (blob, scale, x_off, y_off)
      blob: (1, 3, 640, 640) float32, normalized [0,1]
    """
    # Letterbox resize
    padded, scale, x_off, y_off = letterbox(frame, target_size)
    # HWC → CHW, normalize, add batch dim
    blob = padded.astype(np.float32) / 255.0                # [H,W,C] float [0,1]
    blob = np.transpose(blob, (2, 0, 1))                    # [C,H,W]
    blob = np.expand_dims(blob, axis=0)                     # [1,C,H,W]
    return blob, scale, x_off, y_off


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="YOLO ONNX real-time detection")
    parser.add_argument('--model', type=str,
                        default=os.path.join(os.path.dirname(__file__), 'best_model.onnx'),
                        help='Path to ONNX model file')
    parser.add_argument('--device', type=int, default=0, help='Camera device index')
    parser.add_argument('--width', type=int, default=640, help='Capture width')
    parser.add_argument('--height', type=int, default=480, help='Capture height')
    parser.add_argument('--input-size', type=int, default=640, help='Model input size')
    parser.add_argument('--conf', type=float, default=0.68, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.5, help='NMS IoU threshold')
    parser.add_argument('--save', action='store_true', help='Save frames to ./detections/')
    parser.add_argument('--no-display', action='store_true', help='Headless mode')
    return parser.parse_args()


def main():
    args = parse_args()

    # --- ONNX session ---
    sess, input_name, output_name = create_session(args.model)

    # --- Camera ---
    print(f"[CAM] Opening /dev/video{args.device} ...")
    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.device}")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 15)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[CAM] Camera opened: {actual_w}x{actual_h} @ ~15 FPS")

    # --- Save dir ---
    if args.save:
        save_dir = os.path.join(os.path.dirname(__file__), 'detections')
        os.makedirs(save_dir, exist_ok=True)
        print(f"[SAVE] → {save_dir}/")

    # --- Loop ---
    frame_count = 0
    fps_history = []
    fps = 0.0
    print("[INFO] Press 'q' or ESC to quit")
    print("─" * 50)

    try:
        while True:
            t0 = time.perf_counter()

            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            orig_h, orig_w = frame.shape[:2]

            # Preprocess → inference → post-process
            blob, scale, x_off, y_off = preprocess(frame, args.input_size)
            outputs = sess.run([output_name], {input_name: blob})[0]
            detections = parse_yolo_output(outputs, conf_thresh=args.conf, iou_thresh=args.iou)

            # Scale bboxes back to original image
            for det in detections:
                det['bbox'] = scale_bbox_to_original(
                    det['bbox'], scale, x_off, y_off, orig_w, orig_h
                )

            # Draw
            draw_detections(frame, detections)

            # FPS
            t1 = time.perf_counter()
            fps_history.append(1.0 / (t1 - t0) if (t1 - t0) > 0 else 0)
            if len(fps_history) > 30:
                fps_history.pop(0)
            fps = sum(fps_history) / len(fps_history)

            # Overlay
            cv2.putText(frame, f"FPS: {fps:.1f} (CPU)", (8, 24),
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
                cv2.imshow("YOLO Detection - ONNX CPU", frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break

            if frame_count % 30 == 0:
                print(f"  Frame {frame_count} | {len(detections)} objects | FPS: {fps:.1f}")

            if args.save:
                cv2.imwrite(os.path.join(save_dir, f"det_{frame_count:06d}.jpg"), frame)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[DONE]")


if __name__ == "__main__":
    main()
