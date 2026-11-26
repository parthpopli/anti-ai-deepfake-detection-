"""Video deepfake detector: EfficientNet-B0 per-frame features -> BiLSTM -> attention pooling.

Input : (batch, frames, 3, 224, 224) face crops, ImageNet-normalised.
Output: (batch, 2) logits, index 0 = fake, 1 = real (same convention as the other models).
"""

import torch
from torch import nn
from torchvision import models


class VideoDeepfakeModel(nn.Module):
    def __init__(
        self,
        hidden_size: int = 256,
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.4,
    ):
        super().__init__()

        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        self.cnn = nn.Sequential(backbone.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        feature_size = 1280

        self.lstm = nn.LSTM(
            input_size=feature_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(hidden_size * 2, 1)

        # Classifier sees temporal summary + mean frame feature (strong per-frame signal)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2 + feature_size, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        batch_size, frames, channels, height, width = video.shape

        features = self.cnn(video.reshape(batch_size * frames, channels, height, width))
        features = features.reshape(batch_size, frames, -1)

        sequence, _ = self.lstm(features)
        weights = torch.softmax(self.attention(sequence), dim=1)
        temporal = (sequence * weights).sum(dim=1)

        return self.classifier(torch.cat([temporal, features.mean(dim=1)], dim=1))
