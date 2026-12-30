"""Model loading, prediction, and Grad-CAM heatmap inference."""

import time
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from app.core.config import DEVICE, IMAGE_SIZE, MODEL_PATH, PREDICTION_THRESHOLD
from app.gradcam import generate_gradcam
from ml.model import get_model

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])

_model: Optional[torch.nn.Module] = None


def load_model(force_reload: bool = False) -> torch.nn.Module:
    """Load the trained ResNet-18 checkpoint once and cache it in memory."""
    global _model
    if _model is not None and not force_reload:
        return _model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {MODEL_PATH}. "
            "Train a model with `python -m ml.train` or place best_model.pth in app/models/."
        )

    model = get_model(pretrained=False)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    _model = model
    return _model


def is_model_loaded() -> bool:
    """Return True if model weights exist on disk or are already loaded."""
    return _model is not None or MODEL_PATH.exists()


def classify_probability(prob: float, threshold: float = PREDICTION_THRESHOLD) -> tuple[str, float, str]:
    """Convert positive-class probability into (label, confidence, risk_level)."""
    if prob >= threshold:
        prediction = "Positive"
        confidence = prob
        risk_level = "High" if prob >= max(0.7, threshold) else "Moderate"
    else:
        prediction = "Negative"
        confidence = 1.0 - prob
        risk_level = "Low"
    return prediction, float(confidence), risk_level


def predict_with_heatmap(image: Image.Image, threshold: float = PREDICTION_THRESHOLD) -> dict:
    """Run single-pass inference + Grad-CAM heatmap generation on a PIL image."""
    start = time.perf_counter()

    model = load_model()
    rgb_image = image.convert("RGB")
    image_tensor = transform(rgb_image).unsqueeze(0).to(DEVICE)

    target_layer = model.layer4[-1]
    cam, prob = generate_gradcam(
        model,
        image_tensor,
        target_layer,
        output_size=(IMAGE_SIZE, IMAGE_SIZE),
        return_prob=True,
    )

    heatmap = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0.0, 1.0)), cv2.COLORMAP_JET)
    prediction, confidence, risk_level = classify_probability(prob, threshold=threshold)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return {
        "prediction": prediction,
        "probability": round(float(prob), 6),
        "confidence": round(confidence, 6),
        "threshold": threshold,
        "risk_level": risk_level,
        "inference_time_ms": round(elapsed_ms, 2),
        "model": "ResNet-18",
        "heatmap": heatmap,
    }


def predict_image(image: Image.Image, threshold: float = PREDICTION_THRESHOLD) -> tuple[str, float]:
    """Run classification without generating a Grad-CAM heatmap."""
    model = load_model()
    image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(image_tensor)
        prob = torch.sigmoid(output).item()

    prediction, _, _ = classify_probability(prob, threshold=threshold)
    return prediction, float(prob)
