import torch
from torch import nn
from torchvision import models


class ImageCNN(nn.Module):
    """ResNet18 with a Real/Fake head. Output: (batch, 2) logits, 0 = fake, 1 = real."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.cnn = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.cnn.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(self.cnn.fc.in_features, num_classes),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.cnn(image)
