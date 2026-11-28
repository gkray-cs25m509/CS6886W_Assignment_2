"""
MobileNetV2 architecture for CIFAR-10.

Architecture follows the implementation used in the
CS6886W Assignment 2 training notebook.
"""

import torch.nn as nn
from torchvision import models


def build_mobilenetv2(
    num_classes=10,
    width_mult=1.0,
    dropout=0.2
):
    """
    Build MobileNetV2 adapted for CIFAR-10.

    Args:
        num_classes: Number of output classes.
        width_mult: MobileNetV2 width multiplier.
        dropout: Dropout probability in classifier.

    Returns:
        Configured MobileNetV2 model.
    """

    # Initialize without pretrained weights
    model = models.mobilenet_v2(
        weights=None,
        width_mult=width_mult
    )

    # CIFAR-10 images are 32x32.
    # Change initial convolution stride from 2 to 1.
    model.features[0][0].stride = (1, 1)

    # Replace classifier for CIFAR-10
    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    return model
