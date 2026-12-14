"""Models: an ImageNet-pretrained backbone plus a from-scratch CNN baseline.

Two very different models are trained on the same data so the notebook can
show what transfer learning actually buys on this problem:

``build_transfer_model``
    MobileNetV3-Small pretrained on ImageNet.  Stage A trains only the new
    3-way classifier head while the convolutional features stay frozen;
    stage B unfreezes the last few blocks and fine-tunes them at a low
    learning rate.
``SmallCNN``
    A compact convolutional network (~0.3 M parameters) trained from random
    initialisation.  It is the "no pretraining" reference point.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torchvision


# ---------------------------------------------------------------------------
# Transfer learning
# ---------------------------------------------------------------------------
def _replace_classifier(model: nn.Module, num_classes: int, dropout: float) -> int:
    """Swap the final classification layer of ``model`` for ``num_classes``.

    Supports the torchvision families used here (``classifier`` sequential for
    MobileNet/EfficientNet/VGG, ``fc`` for ResNet).  Returns the number of
    input features of the replaced layer.
    """
    if hasattr(model, "classifier"):
        head = model.classifier
        if isinstance(head, nn.Sequential):
            in_features = head[-1].in_features
            head[-1] = nn.Linear(in_features, num_classes)
            for module in head:
                if isinstance(module, nn.Dropout):
                    module.p = dropout
            return in_features
        if isinstance(head, nn.Linear):
            in_features = head.in_features
            model.classifier = nn.Linear(in_features, num_classes)
            return in_features
    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
        return in_features
    raise TypeError(f"Cannot find a classifier head in {type(model).__name__}")


def build_transfer_model(
    num_classes: int,
    backbone: str = "mobilenet_v3_small",
    pretrained: bool = True,
    dropout: float = 0.2,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Create the transfer-learning model.

    Parameters
    ----------
    num_classes:
        Number of target classes (3 here).
    backbone:
        Any torchvision model name, e.g. ``"mobilenet_v3_small"``,
        ``"resnet18"``, ``"efficientnet_b0"``.
    pretrained:
        Load ImageNet weights.  If the download fails (no internet) the model
        is created with random weights and a warning is printed.
    dropout:
        Dropout probability inside the classifier head.
    freeze_backbone:
        Freeze every convolutional parameter, leaving only the new head
        trainable (stage A of the recipe).

    Returns
    -------
    torch.nn.Module
    """
    try:
        model = torchvision.models.get_model(backbone, weights="DEFAULT" if pretrained else None)
    except Exception as error:  # pragma: no cover - depends on network access
        print(f"[models] could not load pretrained weights for {backbone}: {error}")
        print("[models] falling back to random initialisation")
        model = torchvision.models.get_model(backbone, weights=None)

    _replace_classifier(model, num_classes, dropout)
    if freeze_backbone:
        freeze_backbone_parameters(model)
    return model


def freeze_backbone_parameters(model: nn.Module) -> None:
    """Freeze everything except the classifier head."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in _head_parameters(model):
        parameter.requires_grad = True


def _head_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Return the parameters of the classification head."""
    head = model.classifier if hasattr(model, "classifier") else model.fc
    return list(head.parameters())


def unfreeze_last_blocks(model: nn.Module, blocks: int = 3) -> int:
    """Unfreeze the last ``blocks`` feature blocks (and the head).

    Fine-tuning only the deepest blocks keeps the low-level filters (edges,
    textures) intact while letting the high-level features adapt to waste
    photographed on water.  Returns the number of blocks actually unfrozen.
    """
    features = getattr(model, "features", None)
    if features is None or not isinstance(features, nn.Sequential):
        # Unknown architecture: fine-tune everything except the first layer.
        for parameter in model.parameters():
            parameter.requires_grad = True
        return 0

    children = list(features.children())
    count = min(blocks, len(children))
    for parameter in model.parameters():
        parameter.requires_grad = False
    for block in children[len(children) - count :]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for parameter in _head_parameters(model):
        parameter.requires_grad = True
    return count


def trainable_parameters(model: nn.Module) -> int:
    """Number of parameters that receive gradients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# From-scratch CNN baseline
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """A compact VGG-style CNN trained from scratch (~0.6 M parameters).

    A stride-2 stem halves the resolution immediately, then three
    double-convolution blocks (64 -> 128 -> 128 channels) with batch
    normalisation and 2x2 max pooling, global average pooling and a linear
    classifier.  It is cheap enough to train on a CPU and is still a genuine
    learned model, which is what makes it a useful "no pretraining" reference.
    """

    def __init__(self, num_classes: int = 3, width: int = 32, dropout: float = 0.3) -> None:
        super().__init__()

        def double_conv(channels_in: int, channels_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(channels_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels_out, channels_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(channels_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            double_conv(width, width * 2),
            double_conv(width * 2, width * 4),
            double_conv(width * 4, width * 4),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.classifier(self.features(images))


def describe_model(model: nn.Module) -> Tuple[int, int]:
    """Return ``(total parameters, trainable parameters)``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = trainable_parameters(model)
    return total, trainable
