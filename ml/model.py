"""ResNet-18 binary classification model definition for IDC detection."""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def get_model(pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """Build a ResNet-18 model with a custom binary classification head."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(p=dropout),
        nn.Linear(128, 1),
    )

    return model
