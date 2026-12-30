"""Prediction API routes."""

import base64
import io

import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.config import MAX_UPLOAD_SIZE_BYTES
from app.inference import predict_with_heatmap

router = APIRouter(tags=["Inference"])


@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Classify an uploaded histopathology patch and return a Grad-CAM heatmap."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a PNG, JPG, or JPEG image.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(image_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum allowed size is {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB.",
        )

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image file. Please upload a valid image.",
        ) from exc

    try:
        result = predict_with_heatmap(image)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    ok, buffer = cv2.imencode(".png", result.pop("heatmap"))
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode heatmap image.")

    result["heatmap"] = base64.b64encode(buffer).decode("utf-8")
    return result
