"""
YOLO Object Detector
====================
Wrapper for YOLO-based garbage detection on RK3588 NPU (via RKNN) or
OpenCV DNN fallback. Corresponds to the visual detection stage in
document section 2.3.2.6:

  图像帧输入至部署于 RK3588 NPU 的 YOLO 模型，
  通过 RKNN 目标检测执行推理，并经过 NMS 后处理剔除冗余框，
  精准输出垃圾类别与边界框坐标。

Also runs as a standalone ROS 2 node publishing detection results.
"""

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

# Garbage class names (COCO subset + custom garbage classes)
GARBAGE_CLASSES = {
    0: 'bottle', 1: 'can', 2: 'paper', 3: 'plastic_bag',
    4: 'banana_peel', 5: 'cup', 6: 'food_waste', 7: 'other',
}

# COCO class IDs that map to garbage
COCO_GARBAGE_IDS = {39: 'bottle', 44: 'bottle', 46: 'cup', 47: 'cup',
                    41: 'cup', 76: 'scissors', 74: 'book', 73: 'book'}


def xywh2xyxy(x):
    """Convert [x, y, w, h] to [x1, y1, x2, y2]."""
    y = np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def nms(boxes, scores, iou_threshold=0.45):
    """Non-Maximum Suppression — removes redundant boxes (document Eq.22)."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


class YOLODetector:
    """
    YOLO garbage detector — wraps RKNN runtime or OpenCV DNN backend.

    Usage:
        detector = YOLODetector(model_path='model.rknn', use_rknn=True)
        results = detector.detect(frame)
        for r in results:
            print(r['class_name'], r['bbox'], r['confidence'])
    """

    def __init__(self, model_path: str = '', confidence: float = 0.5,
                 nms_threshold: float = 0.45, use_rknn: bool = False,
                 class_filter: list = None):
        self.confidence = confidence
        self.nms_threshold = nms_threshold
        self.class_filter = class_filter or list(GARBAGE_CLASSES.keys())
        self.model_path = model_path
        self._model = None
        self._input_width = 640
        self._input_height = 640

        if use_rknn:
            self._load_rknn(model_path)
        else:
            self._load_opencv_dnn()

    def _load_rknn(self, model_path: str):
        """Load RKNN model for NPU inference (RK3588)."""
        try:
            from rknnlite import RKNNLite
            self._rknn = RKNNLite()
            ret = self._rknn.load_rknn(model_path)
            if ret != 0:
                raise RuntimeError(f'RKNN load failed: {ret}')
            ret = self._rknn.init_runtime(core_mask=3)  # All three cores
            if ret != 0:
                raise RuntimeError(f'RKNN init failed: {ret}')
            self._backend = 'rknn'
        except ImportError:
            print('[YOLO] RKNN not available, falling back to OpenCV DNN')
            self._load_opencv_dnn()

    def _load_opencv_dnn(self):
        """Fallback: load with OpenCV DNN."""
        if cv2 is None:
            raise RuntimeError('OpenCV not available')
        self._backend = 'opencv'
        # If model path provided and ends with .onnx, load it
        if self.model_path and self.model_path.endswith('.onnx'):
            try:
                self._model = cv2.dnn.readNetFromONNX(self.model_path)
            except Exception as e:
                print(f'[YOLO] OpenCV DNN load failed: {e}')
                self._model = None

    def detect(self, frame: np.ndarray):
        """
        Run detection on a BGR frame.

        Returns:
            list of dict: [{'class_id': int, 'class_name': str,
                           'bbox': (x1,y1,x2,y2), 'confidence': float}, ...]
        """
        if frame is None:
            return []

        if self._backend == 'rknn':
            return self._detect_rknn(frame)
        else:
            return self._detect_opencv(frame)

    def _detect_rknn(self, frame):
        """RKNN inference path."""
        try:
            # Preprocess: resize to model input size
            img = cv2.resize(frame, (self._input_width, self._input_height))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Inference
            outputs = self._rknn.inference(inputs=[img])

            # Post-process
            return self._postprocess(outputs[0], frame.shape)
        except Exception as e:
            print(f'[YOLO] RKNN inference error: {e}')
            return []

    def _detect_opencv(self, frame):
        """OpenCV DNN inference path (for development/testing)."""
        if self._model is None:
            # No model loaded; return empty results (for testing)
            return []

        try:
            blob = cv2.dnn.blobFromImage(
                frame, 1/255.0, (self._input_width, self._input_height),
                swapRB=True, crop=False)
            self._model.setInput(blob)
            outputs = self._model.forward()
            return self._postprocess(outputs, frame.shape)
        except Exception as e:
            print(f'[YOLO] OpenCV inference error: {e}')
            return []

    def _postprocess(self, output, frame_shape):
        """
        Post-process raw model output.

        Applies confidence filtering and NMS (document Eq.22).
        """
        if isinstance(output, list):
            output = output[0]
        if output.ndim == 3:
            output = output[0]

        frame_h, frame_w = frame_shape[:2]

        boxes = []
        scores = []
        class_ids = []

        # YOLOv8 output: [num_detections, 6] or [84, num_detections]
        if output.shape[0] == 84:
            output = output.T

        for det in output:
            if len(det) < 6:
                continue
            x, y, w, h = det[:4]
            conf = det[4]
            if conf < self.confidence:
                continue

            class_scores = det[5:]
            class_id = np.argmax(class_scores)
            score = class_scores[class_id] * conf

            if score < self.confidence:
                continue
            if class_id not in self.class_filter:
                continue

            # Scale to original frame
            x *= frame_w / self._input_width
            y *= frame_h / self._input_height
            w *= frame_w / self._input_width
            h *= frame_h / self._input_height

            x1 = max(0, int(x - w / 2))
            y1 = max(0, int(y - h / 2))
            x2 = min(frame_w, int(x + w / 2))
            y2 = min(frame_h, int(y + h / 2))

            boxes.append([x1, y1, x2, y2])
            scores.append(float(score))
            class_ids.append(class_id)

        if len(boxes) == 0:
            return []

        boxes = np.array(boxes)
        scores = np.array(scores)

        # NMS
        keep = nms(boxes, scores, self.nms_threshold)

        results = []
        for i in keep:
            results.append({
                'class_id': int(class_ids[i]),
                'class_name': GARBAGE_CLASSES.get(class_ids[i], f'class_{class_ids[i]}'),
                'bbox': tuple(boxes[i].astype(int)),
                'confidence': float(scores[i]),
            })

        return results

    def cleanup(self):
        """Release model resources."""
        if self._backend == 'rknn' and hasattr(self, '_rknn'):
            self._rknn.release()


def main(args=None):
    """Standalone YOLO detector ROS 2 node."""
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import Header
    from cv_bridge import CvBridge

    class YOLODetectorNode(YOLODetector, Node):
        def __init__(self):
            Node.__init__(self, 'yolo_detector')
            self.declare_parameter('camera_topic', '/camera/image_raw')
            self.declare_parameter('confidence_threshold', 0.5)
            self.declare_parameter('nms_threshold', 0.45)
            self.declare_parameter('model_path', '')
            self.declare_parameter('use_rknn', False)

            YOLODetector.__init__(
                self,
                model_path=self.get_parameter('model_path').value or '',
                confidence=self.get_parameter('confidence_threshold').value,
                nms_threshold=self.get_parameter('nms_threshold').value,
                use_rknn=self.get_parameter('use_rknn').value,
            )

            self._bridge = CvBridge()
            self._pub = self.create_publisher(Header, '/garbage_collection/detections', 10)

            camera_topic = self.get_parameter('camera_topic').value
            self._sub = self.create_subscription(
                Image, camera_topic, self._image_callback, 10)
            self.get_logger().info(f'YOLO detector started, subscribing to {camera_topic}')

        def _image_callback(self, msg):
            try:
                frame = self._bridge.imgmsg_to_cv2(msg, 'bgr8')
            except Exception as e:
                self.get_logger().warn(f'CV bridge error: {e}')
                return
            results = self.detect(frame)
            if results:
                self.get_logger().info(
                    f'Detected {len(results)} object(s): '
                    + ', '.join(f"{r['class_name']}({r['confidence']:.2f})" for r in results))

    rclpy.init(args=args)
    node = YOLODetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cleanup()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
