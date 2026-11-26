from functools import lru_cache
from pathlib import Path

import torch

from models.audio_cnn_lstm import AudioCNNLSTM
from models.image_cnn import ImageCNN
from models.video_model import VideoDeepfakeModel
from preprocess import preprocess_file

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS_FOLDER = Path(__file__).resolve().parent / "weights"

MODEL_CONFIG = {
    "image": (ImageCNN, "image_model.pth"),
    "video": (lambda: VideoDeepfakeModel(pretrained=False), "video_model.pth"),
    "audio": (AudioCNNLSTM, "audio_model.pth"),
}

CLASS_NAMES = {0: "fake", 1: "real"}


@lru_cache(maxsize=None)
def load_model(file_type: str):
    """Load a model once and keep it in memory. Returns None if not trained yet."""
    build, weights_name = MODEL_CONFIG[file_type]
    weights_path = WEIGHTS_FOLDER / weights_name

    if not weights_path.exists():
        return None

    model = build().to(DEVICE)
    checkpoint = torch.load(weights_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def run_prediction(model: torch.nn.Module, tensor: torch.Tensor) -> dict:
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor.to(DEVICE)), dim=1)[0]

    index = int(probabilities.argmax())
    return {
        "prediction": CLASS_NAMES[index],
        "confidence": round(probabilities[index].item(), 4),
        "fake_probability": round(probabilities[0].item(), 4),
        "real_probability": round(probabilities[1].item(), 4),
    }


def predict_file(file_path: str) -> dict:
    file_type, tensor = preprocess_file(file_path)
    model = load_model(file_type)

    if model is None:
        return {
            "file_type": file_type,
            "prediction": "unavailable",
            "message": f"{file_type.capitalize()} model is not trained yet",
        }

    return {"file_type": file_type, **run_prediction(model, tensor)}
