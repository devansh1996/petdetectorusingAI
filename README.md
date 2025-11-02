# 🐱🐶 Real-Time Cat & Dog Detector

A lightweight, production-ready Python app that detects cats and dogs from your webcam in real time using Hugging Face object detection models.

---

## ✨ Features
- ✅ **Real-time detection** with efficient frame throttling
- 🧠 **Hugging Face models** (YOLOS / DETR family)
- 🎯 **Cats and dogs only** with configurable confidence threshold
- 🖼️ **Overlay visuals**: colored boxes, labels, confidence scores
- 💾 **Screenshot** capture with one key press
- ⚙️ **Config-driven** behavior and visuals
- 🧪 **GPU auto-detection** for acceleration when available

---

## 🧩 Engines and Models
- Minimal engine (default): OpenCV DNN with YOLOv5n ONNX — no PyTorch
- Optional engine: OpenCV DNN with MobileNet-SSD (legacy)
- Advanced engine: Hugging Face (YOLOS/DETR family) — requires PyTorch/Transformers

Advanced models (if using `--engine hf`):
- `hustvl/yolos-tiny`
- `hustvl/yolos-small`
- `facebook/detr-resnet-50`
- `facebook/detr-resnet-50-panoptic`

> Note: First run downloads model weights automatically (~30MB for `yolos-tiny`). Models are cached in `~/.cache/huggingface/` and work offline after download.

---

## 📦 Installation

### Prerequisites
- Python 3.9+
- Webcam
- Optional: NVIDIA GPU + CUDA for acceleration

### Create a virtual environment

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies (minimal)
```bash
pip install -r requirements.txt
```

To use the advanced Hugging Face engine later, additionally install PyTorch and Transformers (CPU wheels recommended on Windows):

### If model auto-download fails (ONNX engine)
Download `yolov5n.onnx` and place it under `cat-dog-detector/models/`:
- `https://github.com/ultralytics/yolov5/releases/download/v6.0/yolov5n.onnx`
- `https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx`

The ONNX model runs via `onnxruntime` for maximum compatibility (no PyTorch needed).

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install "transformers>=4.35,<5.0"
```

Optional (CUDA builds for PyTorch — pick what matches your system):
```bash
# See: https://pytorch.org/get-started/locally/
# Example for CUDA 12.1 wheels:
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
```

---

## 🚀 Usage

### Basic (prompted mode, minimal ONNX engine)
```bash
python detector.py
```

At startup you'll be prompted to choose webcam or static image mode.

### Static image mode (minimal ONNX engine)
```bash
python detector.py --image path/to/pet.jpg
```

### Advanced (all arguments)
```bash
python detector.py --engine onnx --confidence 0.3 --camera 0 --width 640 --height 480
```

### Use the Hugging Face engine
```bash
python detector.py --engine hf --model hustvl/yolos-tiny --confidence 0.3
```

### Keyboard Controls

| Key | Action                |
|-----|------------------------|
| q   | Quit                   |
| s   | Save screenshot (PNG)  |

### Command-line Arguments

| Argument     | Default               | Description                                     |
|--------------|-----------------------|-------------------------------------------------|
| --model      | hustvl/yolos-tiny     | Hugging Face model id                           |
| --confidence | 0.3                   | Minimum detection confidence (0.0 – 1.0)        |
| --camera     | 0                     | Webcam device index                             |
| --width      | 640                   | Capture width                                   |
| --height     | 480                   | Capture height                                  |
| --image      | None                  | Run on a static image instead of webcam         |
| --engine     | onnx                  | 'onnx' (minimal), 'opencv' (legacy), 'hf'       |

---

## 🛠️ How It Works (High Level)
1. Load image processor and object detection model from Hugging Face.
2. Open the webcam stream and set desired resolution.
3. For performance, run model inference every N frames (default: 15).
4. Post-process predictions, keep only labels `cat` and `dog` above threshold.
5. Draw colored boxes and labels, display live feed, and accept keyboard input.

---

## ⚡ Performance Tips
- Use `yolos-tiny` for fastest inference on CPU.
- Reduce frame size (e.g., `--width 480 --height 360`) to increase FPS.
- Keep `DETECTION_INTERVAL` ≥ 10 for smoother UI.
- Enable GPU (automatic when CUDA is available) for big speedups.

---

## 🧰 Troubleshooting
- "Could not open webcam": Try a different `--camera` index; check permissions.
- Slow performance: Lower resolution and increase detection interval.
- First run is slow: Model downloads on first run, then cached locally.
- Screenshot not saved: Ensure write permissions in the working directory.

---

## 🖥️ System Requirements

### Minimum
- CPU with AVX support
- 4 GB RAM
- Integrated webcam

### Recommended
- 6+ core CPU or NVIDIA GPU with CUDA 11+/12+
- 8 GB RAM
- 720p or higher webcam

---

## 📁 Project Structure
```
cat-dog-detector/
├── detector.py
├── config.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🔬 Technical Details
- Minimal engine: OpenCV DNN YOLOv5n ONNX via `cv2.dnn`
- Advanced engine: `transformers` with `AutoImageProcessor` + `AutoModelForObjectDetection`
- Colors (BGR): Cat `(0, 255, 0)`, Dog `(255, 0, 0)`, Text `(255, 255, 255)`
- Fonts: `cv2.FONT_HERSHEY_SIMPLEX`, size `0.6`, thickness `2`
- Inference: `torch.no_grad()`; interval-based to reduce CPU/GPU load
- Cleanup: Proper resource release and window destruction on exit

---

## 📜 License
MIT License. See repository license or header where applicable.

---

## 🙌 Credits
- Models by Hugging Face community (YOLOS/DETR)
- OpenCV for real-time video handling

---

## 🔮 Future Enhancements
- [ ] Record video with overlay
- [ ] Add tracking (e.g., SORT/DeepSORT) for stable IDs
- [ ] Configurable output directory for screenshots
- [ ] Optional audio alerts on detection

---

## ℹ️ Notes
- First run downloads model weights automatically (~30MB for `yolos-tiny`).
- Works offline after first model download; models cached at `~/.cache/huggingface/`.
- No API key required.
- Screenshots saved to current directory.
- Supports multiple camera devices via `--camera`.
- GPU acceleration is automatic if CUDA is available.
