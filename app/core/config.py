"""Central configuration for the IDC AI System backend and ML scripts."""

import os
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "app" / "models" / "best_model.pth"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", PROJECT_ROOT / "outputs"))
METRICS_DIR = OUTPUT_DIR / "metrics"
HEATMAPS_DIR = OUTPUT_DIR / "heatmaps"

IMAGE_SIZE = 224
PREDICTION_THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.5"))
MAX_UPLOAD_SIZE_BYTES = int(os.getenv("MAX_UPLOAD_SIZE_BYTES", str(10 * 1024 * 1024)))  # 10 MB

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_raw_origins = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS = [origin.strip() for origin in _raw_origins.split(",") if origin.strip()]
