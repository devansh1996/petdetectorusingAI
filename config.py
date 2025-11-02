"""Configuration for the Real-Time Cat & Dog Detector.

All values are centralized here for easy tuning and reuse across the project.
Each constant includes a short description to explain its purpose.
"""

from typing import Dict, Tuple


# ============================
# Model Configuration
# ============================
# DEFAULT_MODEL: Hugging Face model identifier used for object detection.
DEFAULT_MODEL: str = "hustvl/yolos-tiny"

# CONFIDENCE_THRESHOLD: Minimum confidence score [0.0, 1.0] to accept a detection.
CONFIDENCE_THRESHOLD: float = 0.3


# ============================
# Camera Configuration
# ============================
# DEFAULT_CAMERA_ID: Default camera index for cv2.VideoCapture. 0 is usually the built-in webcam.
DEFAULT_CAMERA_ID: int = 0

# FRAME_WIDTH: Desired width of the webcam frames.
FRAME_WIDTH: int = 640

# FRAME_HEIGHT: Desired height of the webcam frames.
FRAME_HEIGHT: int = 480


# ============================
# Detection Configuration
# ============================
# DETECTION_INTERVAL: Run model inference every N frames to improve performance.
DETECTION_INTERVAL: int = 15

# TARGET_LABELS: Labels to keep from model predictions (lowercase as produced by models).
TARGET_LABELS = {"cat", "dog"}


# ============================
# Visual Configuration
# ============================
# Colors are BGR tuples compatible with OpenCV drawing APIs.
# CAT_COLOR: Bounding box and text background color for cats (Green in BGR).
CAT_COLOR: Tuple[int, int, int] = (0, 255, 0)

# DOG_COLOR: Bounding box and text background color for dogs (Blue in BGR).
DOG_COLOR: Tuple[int, int, int] = (255, 0, 0)

# BOX_THICKNESS: Line thickness for bounding boxes.
BOX_THICKNESS: int = 2

# TEXT_SIZE: Font scale for OpenCV text rendering.
TEXT_SIZE: float = 0.6

# TEXT_THICKNESS: Font thickness for OpenCV text rendering.
TEXT_THICKNESS: int = 2


# ============================
# Performance Configuration
# ============================
# USE_GPU: When True and CUDA is available, inference runs on GPU for speedup.
USE_GPU: bool = True


# Derived mapping to color by label for convenience in drawing.
LABEL_TO_COLOR: Dict[str, Tuple[int, int, int]] = {
    "cat": CAT_COLOR,
    "dog": DOG_COLOR,
}




