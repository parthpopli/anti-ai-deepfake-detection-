from functools import lru_cache
from pathlib import Path
import time

import torch

from models.audio_cnn_lstm import AudioCNNLSTM
from models.image_cnn import ImageCNN
from models.video_model import VideoDeepfakeModel
from preprocess import preprocess_file

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS_FOLDER = Path(__file__).resolve().parent / "weights"

MODEL_CONFIG = {
    "image": {"build": lambda: ImageCNN(pretrained=False), "weights": "image_model.pth",
              "name": "ResNet18 CNN"},
    "video": {"build": lambda: VideoDeepfakeModel(pretrained=False), "weights": "video_model.pth",
              "name": "EfficientNet-B0 + BiLSTM"},
    "audio": {"build": AudioCNNLSTM, "weights": "audio_model.pth",
              "name": "CNN + LSTM (Mel-spectrogram)"},
}

CLASS_NAMES = {0: "fake", 1: "real"}


@lru_cache(maxsize=None)
def _load(file_type: str):
    """Load a model + its checkpoint metadata once. Returns (None, {}) if not trained yet."""
    config = MODEL_CONFIG[file_type]
    weights_path = WEIGHTS_FOLDER / config["weights"]
    if not weights_path.exists():
        return None, {}

    checkpoint = torch.load(weights_path, map_location=DEVICE, weights_only=False)
    model = config["build"]().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, {k: v for k, v in checkpoint.items() if k != "model_state_dict"}


def model_info(file_type: str) -> dict:
    """Name, availability and the best held-out metrics stored in the checkpoint."""
    model, meta = _load(file_type)
    metrics = meta.get("test_metrics") or meta.get("val_metrics") or {}
    accuracy = metrics.get("accuracy", meta.get("validation_accuracy"))
    return {
        "name": MODEL_CONFIG[file_type]["name"],
        "available": model is not None,
        "accuracy": round(float(accuracy), 4) if accuracy is not None else None,
        "auc": round(float(metrics["auc"]), 4) if "auc" in metrics else None,
        "metric_split": "test" if meta.get("test_metrics") else "validation" if accuracy is not None else None,
    }


def predict_file(file_path: str) -> dict:
    start = time.perf_counter()
    file_type, tensor, details = preprocess_file(file_path)
    model, _ = _load(file_type)

    if model is None:
        return {"file_type": file_type, "prediction": "unavailable",
                "message": f"{file_type.capitalize()} model is not trained yet"}

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor.to(DEVICE)), dim=1)[0]

    index = int(probabilities.argmax())
    return {
        "file_type": file_type,
        "model": MODEL_CONFIG[file_type]["name"],
        "prediction": CLASS_NAMES[index],
        "confidence": round(probabilities[index].item(), 4),
        "fake_probability": round(probabilities[0].item(), 4),
        "real_probability": round(probabilities[1].item(), 4),
        "processing_ms": round((time.perf_counter() - start) * 1000),
        "details": details,
    }
