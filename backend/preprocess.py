"""File -> model input tensor. Every transform here must match its training script."""

import base64
from pathlib import Path
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import librosa
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from face_utils import FaceDetector, extract_face_crops

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

IMAGE_SIZE = 224
SEQUENCE_LENGTH = 16  # must match --eval-frames in training/train_video.py

# Must match training/train_audio.py
SAMPLE_RATE = 16000
AUDIO_SECONDS = 4
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_face_detector = None


def get_face_detector() -> FaceDetector:
    global _face_detector
    if _face_detector is None:
        _face_detector = FaceDetector()
    return _face_detector


def get_file_type(file_path: str) -> str:
    extension = Path(file_path).suffix.lower()
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension in VIDEO_EXTENSIONS:
        return "video"
    if extension in AUDIO_EXTENSIONS:
        return "audio"
    raise ValueError(f"Unsupported file type: {extension}")


def _thumbnail(rgb: np.ndarray, size: int = 96) -> str:
    small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode() if ok else ""


TRAIN_IMAGE_SIZE = 32  # CIFAKE images are 32x32; match that before upscaling (see training/train_image.py)


def preprocess_image(file_path: str):
    image = Image.open(file_path).convert("RGB")
    details = {"width": image.width, "height": image.height}
    # Centre-crop to a square and downscale to the training resolution so a sharp
    # high-resolution photo looks like the data the model learned from.
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    if side > TRAIN_IMAGE_SIZE:
        image = image.resize((TRAIN_IMAGE_SIZE, TRAIN_IMAGE_SIZE), Image.BICUBIC)
    return image_transform(image).unsqueeze(0), details


def convert_video_to_h264(file_path: str) -> str:
    handle = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    converted_path = handle.name
    handle.close()
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", file_path,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", converted_path]
    try:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except subprocess.CalledProcessError as error:
        Path(converted_path).unlink(missing_ok=True)
        raise ValueError("Could not convert the video file") from error
    return converted_path


def preprocess_video(file_path: str):
    """Face crops from evenly spaced frames -> (1, frames, 3, 224, 224).

    Uses exactly the same face detection/cropping as training/extract_faces.py.
    """
    crops = extract_face_crops(file_path, SEQUENCE_LENGTH, get_face_detector())

    if not crops:  # OpenCV could not decode it (e.g. HEVC/AV1): re-encode to H.264 and retry
        converted_path = convert_video_to_h264(file_path)
        try:
            crops = extract_face_crops(converted_path, SEQUENCE_LENGTH, get_face_detector())
        finally:
            Path(converted_path).unlink(missing_ok=True)

    if not crops:
        raise ValueError("No valid frames could be extracted from the video")

    details = {
        "frames_analyzed": len(crops),
        "faces": [_thumbnail(crop) for crop in crops[:: max(1, len(crops) // 8)][:8]],
    }
    while len(crops) < SEQUENCE_LENGTH:
        crops.append(crops[-1])

    frames = [image_transform(Image.fromarray(crop)) for crop in crops[:SEQUENCE_LENGTH]]
    return torch.stack(frames).unsqueeze(0), details


def preprocess_audio(file_path: str):
    audio, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    if len(audio) == 0:
        raise ValueError("Audio file is empty")

    details = {"duration_seconds": round(len(audio) / SAMPLE_RATE, 2), "analyzed_seconds": AUDIO_SECONDS}

    target = SAMPLE_RATE * AUDIO_SECONDS
    audio = audio[:target] if len(audio) >= target else np.pad(audio, (0, target - len(audio)))

    mel = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel - mel.mean()) / (mel.std() + 1e-8)
    return torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0), details


PREPROCESSORS = {"image": preprocess_image, "video": preprocess_video, "audio": preprocess_audio}


def preprocess_file(file_path: str) -> tuple[str, torch.Tensor, dict]:
    file_type = get_file_type(file_path)
    tensor, details = PREPROCESSORS[file_type](file_path)
    return file_type, tensor, details
