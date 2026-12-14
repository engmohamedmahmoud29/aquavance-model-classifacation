"""Inference: one image in, class + per-class probabilities out.

This is the function the boat's control software will call once the camera
grabs a frame:

>>> from aquavance.inference import load_model, predict_image
>>> model, meta = load_model("artifacts/transfer_best.pt")        # doctest: +SKIP
>>> result = predict_image("frame.jpg", model, meta)              # doctest: +SKIP
>>> sorted(result["probabilities"])                                # doctest: +SKIP
['other', 'paper', 'plastic']
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torchvision import transforms

from .data import IMAGENET_MEAN, IMAGENET_STD
from .models import SmallCNN, build_transfer_model
from .utils import get_device


def build_eval_transform(
    image_size: int,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Deterministic preprocessing used at validation, test and inference time."""
    return transforms.Compose(
        [
            transforms.Resize(int(round(image_size * 1.14))),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def load_model(
    checkpoint_path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, Dict[str, object]]:
    """Rebuild a model from a checkpoint written by :func:`engine.fit`.

    Returns the model in evaluation mode plus the metadata bundle that was
    stored with it (architecture, image size, class names, normalisation).
    """
    device = device or get_device()
    payload = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    meta: Dict[str, object] = dict(payload["meta"])

    if meta.get("model_type") == "cnn":
        model = SmallCNN(
            num_classes=int(meta["num_classes"]),
            width=int(meta.get("width", 32)),
        )
    else:
        model = build_transfer_model(
            num_classes=int(meta["num_classes"]),
            backbone=str(meta.get("backbone", "mobilenet_v3_small")),
            pretrained=False,
            dropout=float(meta.get("dropout", 0.2)),
            freeze_backbone=False,
        )
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    meta["epoch"] = payload.get("epoch")
    return model, meta


@torch.no_grad()
def predict_pil_image(
    image: Image.Image,
    model: torch.nn.Module,
    meta: Dict[str, object],
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Classify an already-decoded PIL image.

    This is the entry point for anything that holds pixels rather than a file:
    the local dashboard's upload screen and its live-camera screen both crop or
    decode a frame in memory and call this function, so preprocessing stays
    defined in exactly one place.

    Parameters
    ----------
    image:
        Any PIL image; it is converted to RGB.
    model:
        A model returned by :func:`load_model`.
    meta:
        The metadata bundle returned by :func:`load_model`.

    Returns
    -------
    dict
        ``{"label", "label_index", "confidence", "probabilities"}`` where
        ``probabilities`` maps every class name to its probability.
    """
    device = device or next(model.parameters()).device
    class_names = list(meta["class_names"])  # type: ignore[arg-type]
    transform = build_eval_transform(
        int(meta["image_size"]),
        meta.get("mean", IMAGENET_MEAN),  # type: ignore[arg-type]
        meta.get("std", IMAGENET_STD),  # type: ignore[arg-type]
    )
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
    best = int(max(range(len(probabilities)), key=probabilities.__getitem__))
    return {
        "label": class_names[best],
        "label_index": best,
        "confidence": float(probabilities[best]),
        "probabilities": {name: float(p) for name, p in zip(class_names, probabilities)},
    }


@torch.no_grad()
def predict_image(
    image_path: str | Path,
    model: torch.nn.Module,
    meta: Dict[str, object],
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Classify one image file and return the label plus every probability.

    Parameters
    ----------
    image_path:
        Any image file readable by Pillow.
    model:
        A model returned by :func:`load_model`.
    meta:
        The metadata bundle returned by :func:`load_model`.

    Returns
    -------
    dict
        ``{"path", "label", "label_index", "confidence", "probabilities"}``
        where ``probabilities`` maps every class name to its probability.
    """
    with Image.open(image_path) as image:
        result = predict_pil_image(image, model, meta, device=device)
    result["path"] = str(image_path)
    return result


def predict_images(
    image_paths: Sequence[str | Path],
    model: torch.nn.Module,
    meta: Dict[str, object],
    device: Optional[torch.device] = None,
) -> List[Dict[str, object]]:
    """Classify several images, returning one result dict per image."""
    return [predict_image(path, model, meta, device=device) for path in image_paths]
