"""Real-Time Cat & Dog Detector using multiple engines: OpenCV DNN (default), optional ONNX Runtime, or Hugging Face transformers."""
from __future__ import annotations
import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import config as cfg

@dataclass
class Detection:
    box: Tuple[int, int, int, int]
    label: str
    score: float

class CatDogDetector:
    def __init__(self, model_name: str = cfg.DEFAULT_MODEL, confidence_threshold: float = cfg.CONFIDENCE_THRESHOLD, engine: str = "opencv") -> None:
        self.model_name = model_name
        self.confidence_threshold = float(confidence_threshold)
        self.engine = engine.lower().strip()

        if self.engine == "onnx":
            print("Trying ONNX engine...")
            try:
                self._init_onnx_yolov5()
                print("ONNX YOLOv5n model ready!")
            except Exception as e:
                print(f"[WARN] Could not initialize ONNX engine: {e}")
                print("Falling back to OpenCV DNN engine.")
                self.engine = "opencv"
                self._init_opencv_dnn()
                print("OpenCV DNN MobileNet-SSD engine ready!")
        elif self.engine == "hf":
            try:
                print(f"Trying Hugging Face model '{model_name}'...")
                from PIL import Image  # type: ignore
                import torch  # type: ignore
                from transformers import AutoImageProcessor, AutoModelForObjectDetection  # type: ignore
                self.Image = Image
                self.torch = torch
                self.processor = AutoImageProcessor.from_pretrained(model_name)
                self.model = AutoModelForObjectDetection.from_pretrained(model_name)
                if cfg.USE_GPU and torch.cuda.is_available():
                    self.device = torch.device("cuda")
                    self.model.to(self.device)
                    print("Using GPU (CUDA)")
                else:
                    self.device = torch.device("cpu")
                    print("Using CPU")
                self.model.eval()
                print("Transformers model loaded successfully!")
                self.id2label: Dict[int, str] = self.model.config.id2label
            except Exception as e:
                print(f"[WARN] Could not initialize Hugging Face engine: {e}")
                print("Falling back to OpenCV DNN engine.")
                self.engine = "opencv"
                self._init_opencv_dnn()
                print("OpenCV DNN MobileNet-SSD engine ready!")
        else:
            print("Using default OpenCV DNN MobileNet-SSD engine...")
            self._init_opencv_dnn()
            print("OpenCV DNN MobileNet-SSD engine ready!")

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        """Run object detection for cats and dogs on a single frame.

        Steps:
            1) Convert BGR frame to RGB PIL Image
            2) Preprocess with image processor
            3) Run model and post-process results
            4) Filter by confidence and label (cat/dog)

        Args:
            frame_bgr: OpenCV frame in BGR format.

        Returns:
            List of `Detection` objects for cats and dogs only.
        """
        if self.engine == "opencv":
            return self._detect_opencv(frame_bgr)
        elif self.engine == "onnx":
            return self._detect_onnx(frame_bgr)
        else:
            # Convert BGR -> RGB for PIL
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_image = self.Image.fromarray(frame_rgb)

            # Prepare inputs; some processors may require padding only when batching.
            try:
                inputs = self.processor(images=pil_image, return_tensors="pt")
            except ValueError as err:
                if "padding" in str(err).lower():
                    inputs = self.processor(images=pil_image, return_tensors="pt", padding=True)
                else:
                    raise
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            torch = self.torch
            with torch.no_grad():
                outputs = self.model(**inputs)

            target_sizes = torch.tensor([frame_bgr.shape[:2]], device=self.device)
            results = self.processor.post_process_object_detection(
                outputs, threshold=self.confidence_threshold, target_sizes=target_sizes
            )[0]

            detections: List[Detection] = []
            boxes = results["boxes"].detach().cpu().numpy().astype(np.int32)
            scores = results["scores"].detach().cpu().numpy().tolist()
            labels = results["labels"].detach().cpu().numpy().tolist()

            for box, score, label_id in zip(boxes, scores, labels):
                label_str = self.id2label.get(int(label_id), "")
                if not label_str:
                    continue
                normalized = label_str.lower()
                if normalized not in cfg.TARGET_LABELS:
                    continue
                x1, y1, x2, y2 = map(int, box)
                detections.append(Detection(box=(x1, y1, x2, y2), label=normalized, score=float(score)))

            return detections

    def draw_detections(self, frame_bgr: np.ndarray, detections: List[Detection]) -> None:
        """Draw bounding boxes and labels on the frame in-place.

        Rendering spec:
            - Cats: Green boxes, dogs: Blue boxes (BGR colors from config)
            - Label format: "Cat: 0.85" or "Dog: 0.92"
            - Font: cv2.FONT_HERSHEY_SIMPLEX, size 0.6, thickness 2
            - Text has a filled rectangle as background using the same color as the box

        Args:
            frame_bgr: Frame to draw onto (modified in-place).
            detections: List of detections to render.
        """
        font = cv2.FONT_HERSHEY_SIMPLEX

        for det in detections:
            color = cfg.LABEL_TO_COLOR.get(det.label, (0, 255, 255))  # default fallback: yellow
            x1, y1, x2, y2 = det.box

            # Draw bounding box
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, cfg.BOX_THICKNESS)

            # Prepare label text
            label_title = det.label.capitalize()
            caption = f"{label_title}: {det.score:.2f}"
            (text_w, text_h), _ = cv2.getTextSize(caption, font, cfg.TEXT_SIZE, cfg.TEXT_THICKNESS)

            # Text background rectangle (filled), anchored at top-left of the box
            bg_x2 = x1 + text_w + 6
            bg_y2 = y1 + text_h + 6
            cv2.rectangle(frame_bgr, (x1, y1), (bg_x2, bg_y2), color, thickness=-1)

            # Put white text on top of the colored rectangle
            cv2.putText(
                frame_bgr,
                caption,
                (x1 + 3, y1 + text_h + 2),
                font,
                cfg.TEXT_SIZE,
                (255, 255, 255),
                cfg.TEXT_THICKNESS,
                lineType=cv2.LINE_AA,
            )

    # -----------------------------
    # Minimal engine: OpenCV DNN SSD
    # -----------------------------
    def _init_opencv_dnn(self) -> None:
        """Initialize MobileNet-SSD (Caffe) via OpenCV DNN with auto-download.

        Downloads files to `models/` if missing:
          - MobileNetSSD_deploy.prototxt
          - MobileNetSSD_deploy.caffemodel
        """
        self.models_dir = os.path.join(os.path.dirname(__file__), "models")
        os.makedirs(self.models_dir, exist_ok=True)

        self.ssd_proto = os.path.join(self.models_dir, "MobileNetSSD_deploy.prototxt")
        self.ssd_weights = os.path.join(self.models_dir, "MobileNetSSD_deploy.caffemodel")

        if not os.path.exists(self.ssd_proto) or not os.path.exists(self.ssd_weights):
            print("Downloading MobileNet-SSD model files (once)...")
            import urllib.request
            from urllib.error import URLError, HTTPError

            download_plan = {
                self.ssd_proto: [
                    "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/MobileNetSSD_deploy.prototxt",
                    "https://cdn.jsdelivr.net/gh/chuanqi305/MobileNet-SSD@master/MobileNetSSD_deploy.prototxt",
                ],
                self.ssd_weights: [
                    "https://github.com/chuanqi305/MobileNet-SSD/raw/master/MobileNetSSD_deploy.caffemodel",
                    "https://cdn.jsdelivr.net/gh/chuanqi305/MobileNet-SSD@master/MobileNetSSD_deploy.caffemodel",
                ],
            }

            for local_path, url_list in download_plan.items():
                if os.path.exists(local_path):
                    continue
                last_err = None
                for url in url_list:
                    try:
                        urllib.request.urlretrieve(url, local_path)
                        break
                    except (URLError, HTTPError) as e:
                        last_err = e
                        continue
                if not os.path.exists(local_path):
                    print(
                        f"Error: Could not download '{os.path.basename(local_path)}'.\n"
                        "Please download it manually from one of these URLs and place it here:\n  "
                        + "\n  ".join(url_list)
                        + f"\nTarget path: {local_path}"
                    )
                    raise RuntimeError(f"Failed to download {os.path.basename(local_path)}: {last_err}")

        self.opencv_net = cv2.dnn.readNetFromCaffe(self.ssd_proto, self.ssd_weights)
        # VOC labels for this model
        self.opencv_labels = [
            "background","aeroplane","bicycle","bird","boat","bottle","bus","car","cat","chair",
            "cow","diningtable","dog","horse","motorbike","person","pottedplant","sheep","sofa","train","tvmonitor"
        ]
        self.model_name = "opencv-mobilenet-ssd"

    def _detect_opencv(self, frame_bgr: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(frame_bgr, scalefactor=0.007843, size=(300, 300), mean=(127.5, 127.5, 127.5), swapRB=False, crop=False)
        self.opencv_net.setInput(blob)
        detections_mat = self.opencv_net.forward()

        detections: List[Detection] = []
        # detections_mat shape: [1, 1, N, 7]
        for i in range(detections_mat.shape[2]):
            conf = float(detections_mat[0, 0, i, 2])
            if conf < self.confidence_threshold:
                continue
            class_id = int(detections_mat[0, 0, i, 1])
            if class_id < 0 or class_id >= len(self.opencv_labels):
                continue
            label = self.opencv_labels[class_id].lower()
            if label not in cfg.TARGET_LABELS:
                continue

            x1 = int(detections_mat[0, 0, i, 3] * w)
            y1 = int(detections_mat[0, 0, i, 4] * h)
            x2 = int(detections_mat[0, 0, i, 5] * w)
            y2 = int(detections_mat[0, 0, i, 6] * h)
            detections.append(Detection(box=(x1, y1, x2, y2), label=label, score=conf))

        return detections

    # -----------------------------
    # Minimal engine: ONNX YOLOv5n
    # -----------------------------
    def _init_onnx_yolov5(self) -> None:
        self.models_dir = os.path.join(os.path.dirname(__file__), "models")
        os.makedirs(self.models_dir, exist_ok=True)

        self.onnx_path = os.path.join(self.models_dir, "yolov5n.onnx")
        if not os.path.exists(self.onnx_path):
            print("Downloading YOLOv5n ONNX (once)...")
            import urllib.request
            from urllib.error import URLError, HTTPError

            url_candidates = [
                "https://github.com/ultralytics/yolov5/releases/download/v6.0/yolov5n.onnx",
                "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx",
            ]
            last_err = None
            for url in url_candidates:
                try:
                    urllib.request.urlretrieve(url, self.onnx_path)
                    break
                except (URLError, HTTPError) as e:
                    last_err = e
                    continue
            if not os.path.exists(self.onnx_path):
                print(
                    "Error: Could not download 'yolov5n.onnx'. Please download manually from:\n  "
                    + "\n  ".join(url_candidates)
                    + f"\nTarget path: {self.onnx_path}"
                )
                raise RuntimeError(f"Failed to download yolov5n.onnx: {last_err}")

        # Use ONNX Runtime for broad compatibility
        try:
            import onnxruntime as ort  # type: ignore
            self.ort_session = ort.InferenceSession(self.onnx_path, providers=["CPUExecutionProvider"])  # CPU-only
            self.ort_input_name = self.ort_session.get_inputs()[0].name
        except ImportError as e:
            print(f"ONNX Runtime not available: {e}")
            print("Falling back to OpenCV DNN MobileNet-SSD...")
            self.engine = "opencv"
            self._init_opencv_dnn()
            return
        self.onnx_input_size = 640  # 640x640
        # COCO classes for cat/dog filtering
        self.coco_names = [
            'person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair','couch','potted plant','bed','dining table','toilet','tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven','toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear','hair drier','toothbrush'
        ]

    def _detect_onnx(self, frame_bgr: np.ndarray) -> List[Detection]:
        h0, w0 = frame_bgr.shape[:2]
        size = self.onnx_input_size
        # Preprocess: resize to 640x640, BGR->RGB, scale to [0,1]
        img = cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        inp = (img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]  # (1,3,H,W)
        try:
            outputs = self.ort_session.run(None, {self.ort_input_name: inp})
            out = outputs[0]
            # Expected shape: (1, 25200, 85)
            out = out[0] if out.ndim == 3 else out
        except Exception as e:
            print(f"ONNX inference failed: {e}")
            return []

        boxes: List[List[int]] = []
        confidences: List[float] = []
        labels: List[str] = []

        for row in out:
            x, y, w, h = row[0], row[1], row[2], row[3]
            obj = row[4]
            class_scores = row[5:]
            class_id = int(np.argmax(class_scores))
            class_score = float(class_scores[class_id])
            score = float(obj) * class_score
            if score < self.confidence_threshold:
                continue
            name = self.coco_names[class_id] if 0 <= class_id < len(self.coco_names) else ""
            if name not in ("cat", "dog"):
                continue
            # Convert from center x,y,w,h (normalized to 640) to xyxy in original image scale
            cx, cy, bw, bh = x, y, w, h
            x1 = int((cx - bw/2) * (w0 / size))
            y1 = int((cy - bh/2) * (h0 / size))
            x2 = int((cx + bw/2) * (w0 / size))
            y2 = int((cy + bh/2) * (h0 / size))
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(score)
            labels.append(name)

        # NMS
        idxs = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, 0.45)
        detections: List[Detection] = []
        if len(idxs) > 0:
            for i in (idxs.flatten() if hasattr(idxs, 'flatten') else idxs):
                x, y, w, h = boxes[i]
                detections.append(Detection(box=(int(x), int(y), int(x+w), int(h+y)), label=labels[i], score=float(confidences[i])))
        return detections

    def run_image(self, image_path: str, show_window: bool = True, save_overlay: Optional[str] = None) -> List[Detection]:
        """Run detection on a static image file and optionally display/save the result.

        Args:
            image_path: Path to the input image file.
            show_window: If True, display the overlay in a window.
            save_overlay: Optional output path to save the overlay image.

        Returns:
            List of `Detection` objects for the image.
        """
        # Read image using OpenCV (BGR)
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not read image at '{image_path}'.")
            return []

        detections = self.detect(frame)
        self.draw_detections(frame, detections)

        # Overlay simple info text
        info = f"Model: {self.model_name} | Conf: {self.confidence_threshold:.2f} | Dets: {len(detections)}"
        cv2.putText(frame, info, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        if save_overlay:
            if cv2.imwrite(save_overlay, frame):
                print(f"Saved output: {save_overlay}")
            else:
                print("Error: Failed to save output image.")

        if show_window:
            try:
                cv2.imshow("Cat & Dog Detector — Image", frame)
                print("Press any key to close the image window...")
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            except cv2.error as _:
                # Headless/HighGUI-unavailable fallback: always save file
                out_path = save_overlay or (image_path.rsplit('.', 1)[0] + "_overlay.png")
                cv2.imwrite(out_path, frame)
                print(f"Display unavailable. Saved overlay to: {out_path}")

        return detections

    def run_webcam(self, camera_id: int = cfg.DEFAULT_CAMERA_ID, width: int = cfg.FRAME_WIDTH, height: int = cfg.FRAME_HEIGHT, display: bool = True) -> None:
        """Start webcam loop, run detection at intervals, draw results, and handle input.

        Keyboard:
            - 'q': Quit
            - 's': Save a screenshot (PNG) with timestamp

        Args:
            camera_id: Index of the camera device.
            width: Desired capture width.
            height: Desired capture height.
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"Error: Could not open webcam with camera_id={camera_id}.")
            return

        # Try to set resolution; not all cameras will honor this.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if display:
            print("Webcam started! Press 'q' to quit, 's' to save a screenshot.")
        else:
            print("Webcam started (no display). Press Ctrl+C to stop.")

        frame_count = 0
        last_detections: List[Detection] = []
        last_infer_time_ms = 0.0
        start_time = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("Warning: Failed to read frame from webcam.")
                    continue

                frame_count += 1

                # Run detection every N frames for performance
                if frame_count % cfg.DETECTION_INTERVAL == 0:
                    t0 = time.time()
                    last_detections = self.detect(frame)
                    last_infer_time_ms = (time.time() - t0) * 1000.0

                    # Print detection count to console (update in place)
                    print(f"\rDetections: {len(last_detections)} | Infer: {last_infer_time_ms:.1f} ms  ", end="", flush=True)

                # Draw last detections for every displayed frame
                self.draw_detections(frame, last_detections)

                # Overlay info text
                fps = (frame_count / max(time.time() - start_time, 1e-6))
                info_lines = [
                    f"Model: {self.model_name}",
                    f"Confidence: {self.confidence_threshold:.2f}",
                    f"Interval: {cfg.DETECTION_INTERVAL} frames",
                    f"FPS: {fps:.1f} | Infer: {last_infer_time_ms:.1f} ms",
                    f"Detections: {len(last_detections)}",
                ]
                y = 24
                for line in info_lines:
                    cv2.putText(frame, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                    y += 20

                if display:
                    try:
                        cv2.imshow("Cat & Dog Detector", frame)
                        key = cv2.waitKey(1) & 0xFF
                    except cv2.error:
                        key = 255  # no-op
                    if key == ord('q'):
                        print("\nCleanup and exit requested.")
                        break
                    elif key == ord('s'):
                        filename = f"screenshot_{int(time.time())}.png"
                        if cv2.imwrite(filename, frame):
                            print(f"\nSaved screenshot: {filename}")
                        else:
                            print("\nError: Failed to save screenshot.")
        finally:
            cap.release()
            if display:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
            print("Resources cleaned up. Goodbye!")

    def self_test(self, verbose: bool = True) -> bool:
        ok = True
        print("Self-test for CatDogDetector:")
        print("- Python:", sys.version.replace("\n", " "))
        # OpenCV import
        try:
            import cv2
            v = cv2.__version__
            print(f"- OpenCV: {v}")
        except Exception as e:
            print(f"[FAIL] OpenCV: {e}"); ok = False
        # NumPy import
        try:
            import numpy
            v = numpy.__version__
            print(f"- NumPy: {v}")
        except Exception as e:
            print(f"[FAIL] NumPy: {e}"); ok = False
        # ONNXRuntime import
        try:
            import onnxruntime
            v = onnxruntime.__version__
            print(f"- ONNX Runtime: {v}")
        except Exception as e:
            print(f"- ONNX Runtime not available: {e}")
        # HF/torch import
        try:
            import torch; import transformers
            print(f"- torch: {torch.__version__}, transformers: {transformers.__version__}")
        except Exception as e:
            print(f"- torch/transformers not available: {e}")
        # Camera test (optional)
        try:
            cam = cv2.VideoCapture(0)
            if cam.isOpened():
                print("- Webcam[0] available!")
                cam.release()
            else:
                print("- Webcam[0] not available.")
        except Exception as e:
            print(f"- Webcam test error: {e}")
        print("Self-test complete. If all required engines look OK above, you can proceed to run.")
        return ok


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-Time Cat & Dog Detector (multi-engine)")
    parser.add_argument("--model", type=str, default=cfg.DEFAULT_MODEL, help="Hugging Face model id (default: hustvl/yolos-tiny)")
    parser.add_argument("--confidence", type=float, default=cfg.CONFIDENCE_THRESHOLD, help="Confidence threshold in [0,1] (default: 0.3)")
    parser.add_argument("--camera", type=int, default=cfg.DEFAULT_CAMERA_ID, help="Camera device id (default: 0)")
    parser.add_argument("--width", type=int, default=cfg.FRAME_WIDTH, help="Capture width (default: 640)")
    parser.add_argument("--height", type=int, default=cfg.FRAME_HEIGHT, help="Capture height (default: 480)")
    parser.add_argument("--image", type=str, default=None, help="Optional path to a static image for testing.")
    parser.add_argument("--engine", type=str, default="opencv", choices=["opencv", "onnx", "hf"], help="Inference engine: 'opencv' (minimal, default), 'onnx', 'hf' (transformers)")
    parser.add_argument("--no-display", action="store_true", help="Run without GUI windows (headless)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test to verify required packages and camera.")
    return parser.parse_args()

AVAILABLE_ENGINES = [
    ("opencv", "OpenCV DNN with MobileNet-SSD (default minimal, no PyTorch/ONNX required)"),
    ("onnx", "ONNX Runtime with YOLOv5n (requires onnxruntime, yolov5n.onnx)"),
    ("hf", "Hugging Face transformers (requires torch, transformers)")
]

def main() -> None:
    args = parse_args()
    print("Available engines:")
    for e, desc in AVAILABLE_ENGINES:
        print(f"  {e:7s}: {desc}")
    if args.selftest:
        CatDogDetector().self_test()
        return
    detector = CatDogDetector(model_name=args.model, confidence_threshold=args.confidence, engine=args.engine)
    if args.image:
        base_out = args.image.rsplit('.', 1)[0] + "_overlay.png"
        detector.run_image(args.image, show_window=not args.no_display, save_overlay=base_out)
        return
    print("Choose mode: (w)ebcam or (i)mage?")
    choice = input("Enter 'w' or 'i': ").strip().lower()
    if choice == 'i':
        image_path = input("Enter image path: ").strip()
        if not image_path:
            print("No image path provided. Exiting.")
            return
        base_out = image_path.rsplit('.', 1)[0] + "_overlay.png"
        detector.run_image(image_path, show_window=not args.no_display, save_overlay=base_out)
    else:
        detector.run_webcam(camera_id=args.camera, width=args.width, height=args.height, display=not args.no_display)

if __name__ == "__main__":
    main()


