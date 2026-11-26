from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import librosa
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from face_utils import FaceDetector, extract_face_crops

_face_detector = None


def get_face_detector() -> FaceDetector:
    global _face_detector
    if _face_detector is None:
        _face_detector = FaceDetector()
    return _face_detector


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}

IMAGE_SIZE = 224
SEQUENCE_LENGTH = 16  # must match --eval-frames in training/train_video.py

SAMPLE_RATE = 16000
N_MELS = 128


image_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def get_file_type(file_path: str) -> str:
    extension = Path(file_path).suffix.lower()

    if extension in IMAGE_EXTENSIONS:
        return "image"

    if extension in VIDEO_EXTENSIONS:
        return "video"

    if extension in AUDIO_EXTENSIONS:
        return "audio"

    raise ValueError(
        f"Unsupported file type: {extension}"
    )


def preprocess_image(file_path: str) -> torch.Tensor:
    image = Image.open(file_path).convert("RGB")
    image_tensor = image_transform(image)

    return image_tensor.unsqueeze(0)


def convert_video_to_h264(file_path: str) -> str:
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    temporary_file = tempfile.NamedTemporaryFile(
        suffix=".mp4",
        delete=False,
    )

    converted_path = temporary_file.name
    temporary_file.close()

    command = [
        ffmpeg_path,
        "-y",
        "-i",
        file_path,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-an",
        converted_path,
    ]

    try:
        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

    except subprocess.CalledProcessError as error:
        Path(converted_path).unlink(
            missing_ok=True
        )

        raise ValueError(
            "Could not convert the video file"
        ) from error

    return converted_path


def preprocess_video(file_path: str) -> torch.Tensor:
    """Face crops from evenly spaced frames -> (1, frames, 3, 224, 224).

    Uses exactly the same face detection/cropping as training/extract_faces.py.
    """
    crops = extract_face_crops(file_path, SEQUENCE_LENGTH, get_face_detector())

    if not crops:
        # OpenCV could not decode it (e.g. HEVC/AV1): re-encode to H.264 and retry
        converted_path = convert_video_to_h264(file_path)
        try:
            crops = extract_face_crops(converted_path, SEQUENCE_LENGTH, get_face_detector())
        finally:
            Path(converted_path).unlink(missing_ok=True)

    if not crops:
        raise ValueError("No valid frames could be extracted from the video")

    while len(crops) < SEQUENCE_LENGTH:
        crops.append(crops[-1])

    frames = [image_transform(Image.fromarray(crop)) for crop in crops[:SEQUENCE_LENGTH]]
    return torch.stack(frames).unsqueeze(0)


def preprocess_audio(file_path: str) -> torch.Tensor:
    audio, _ = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True,
    )

    if len(audio) == 0:
        raise ValueError(
            "Audio file is empty"
        )

    mel_spectrogram = (
        librosa.feature.melspectrogram(
            y=audio,
            sr=SAMPLE_RATE,
            n_mels=N_MELS,
        )
    )

    mel_spectrogram = librosa.power_to_db(
        mel_spectrogram,
        ref=np.max,
    )

    mean = mel_spectrogram.mean()
    standard_deviation = (
        mel_spectrogram.std()
    )

    mel_spectrogram = (
        mel_spectrogram - mean
    ) / (standard_deviation + 1e-8)

    audio_tensor = torch.tensor(
        mel_spectrogram,
        dtype=torch.float32,
    )

    audio_tensor = (
        audio_tensor
        .unsqueeze(0)
        .unsqueeze(0)
    )

    return audio_tensor


def preprocess_file(
    file_path: str,
) -> tuple[str, torch.Tensor]:
    file_type = get_file_type(file_path)

    if file_type == "image":
        tensor = preprocess_image(
            file_path
        )

    elif file_type == "video":
        tensor = preprocess_video(
            file_path
        )

    else:
        tensor = preprocess_audio(
            file_path
        )

    return file_type, tensor