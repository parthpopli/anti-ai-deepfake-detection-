"""Quick sanity check: models build, forward passes have the right shape, predict works.

    cd backend && python smoke_test.py [optional/path/to/file]
"""

import sys

import torch

from models.audio_cnn_lstm import AudioCNNLSTM
from models.image_cnn import ImageCNN
from models.video_model import VideoDeepfakeModel
from predict import predict_file

with torch.no_grad():
    assert ImageCNN().eval()(torch.randn(1, 3, 224, 224)).shape == (1, 2)
    assert VideoDeepfakeModel(pretrained=False).eval()(torch.randn(1, 16, 3, 224, 224)).shape == (1, 2)
    assert AudioCNNLSTM().eval()(torch.randn(1, 1, 128, 126)).shape == (1, 2)
print("model shapes OK")

print(predict_file(sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"))
