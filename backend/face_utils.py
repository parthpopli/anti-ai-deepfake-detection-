"""Face detection + cropping shared by training (extract_faces.py) and inference.

Using the *same* code in both places is the single most important thing for
video accuracy: the model must see the same kind of input at prediction time
that it saw during training.

Detector: OpenCV YuNet (small ONNX model, auto-downloaded once). Falls back to
the Haar cascade bundled with OpenCV if the download is not possible.
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

import cv2
import numpy as np

FACE_SIZE = 224
FACE_MARGIN = 1.3  # crop box = face box scaled by this factor (keeps some context)

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = Path(__file__).resolve().parent / "weights" / "face_detection_yunet_2023mar.onnx"


class FaceDetector:
    def __init__(self, score_threshold: float = 0.6):
        self.yunet = None
        self.haar = None

        if hasattr(cv2, "FaceDetectorYN"):
            try:
                if not YUNET_PATH.exists():
                    YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
                    urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
                self.yunet = cv2.FaceDetectorYN.create(
                    str(YUNET_PATH), "", (320, 320), score_threshold, 0.3, 5000
                )
            except Exception as error:  # offline / old OpenCV
                print(f"[face_utils] YuNet unavailable ({error}); using Haar cascade")

        if self.yunet is None:
            cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(str(cascade))

    def largest_face(self, frame_bgr: np.ndarray):
        """Return (x, y, w, h) of the largest face, or None."""
        height, width = frame_bgr.shape[:2]

        if self.yunet is not None:
            self.yunet.setInputSize((width, height))
            _, faces = self.yunet.detect(frame_bgr)
            if faces is None or len(faces) == 0:
                return None
            best = max(faces, key=lambda f: f[2] * f[3])
            return tuple(int(v) for v in best[:4])

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.haar.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        if len(faces) == 0:
            return None
        return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


def crop_square(frame_bgr: np.ndarray, box, margin: float = FACE_MARGIN, size: int = FACE_SIZE):
    """Square crop around box (scaled by margin), resized to size x size. Returns RGB."""
    height, width = frame_bgr.shape[:2]
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * margin

    x1 = int(max(0, cx - side / 2))
    y1 = int(max(0, cy - side / 2))
    x2 = int(min(width, cx + side / 2))
    y2 = int(min(height, cy + side / 2))

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def center_crop(frame_bgr: np.ndarray, size: int = FACE_SIZE):
    height, width = frame_bgr.shape[:2]
    side = min(height, width)
    return crop_square(frame_bgr, ((width - side) // 2, (height - side) // 2, side, side), 1.0, size)


def read_frames(video_path: str, num_frames: int):
    """Evenly sample up to num_frames BGR frames (sequential read: robust to bad seeking)."""
    capture = cv2.VideoCapture(video_path)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        capture.release()
        return []

    wanted = set(np.linspace(0, total - 1, num_frames, dtype=int).tolist())
    last_wanted = max(wanted)
    frames = []
    index = 0
    while index <= last_wanted:
        if index in wanted:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        elif not capture.grab():
            break
        index += 1
    capture.release()
    return frames


def extract_face_crops(video_path: str, num_frames: int, detector: FaceDetector, size: int = FACE_SIZE):
    """Return a list of RGB face crops (numpy HxWx3). Falls back to center crop if no face found."""
    frames = read_frames(video_path, num_frames)
    crops = []
    last_box = None
    for frame in frames:
        box = detector.largest_face(frame) or last_box
        if box is None:
            continue
        last_box = box
        crop = crop_square(frame, box, size=size)
        if crop is not None:
            crops.append(crop)

    if not crops:  # no face anywhere: still return something usable
        crops = [c for c in (center_crop(f, size) for f in frames) if c is not None]
    return crops
