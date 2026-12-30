"""FastAPI entrypoint for Sentinel Eye AI (IDC Histopathology Detection)."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import CORS_ORIGINS, DEVICE, MODEL_PATH, PREDICTION_THRESHOLD
from app.inference import is_model_loaded, load_model
from app.routes.predict import router as predict_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if MODEL_PATH.exists():
        load_model()
    yield


app = FastAPI(
    title="Sentinel Eye AI — IDC Detection API",
    description=(
        "FastAPI service for Invasive Ductal Carcinoma (IDC) histopathology patch "
        "classification using ResNet-18 with Grad-CAM explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

allow_all = CORS_ORIGINS == ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=not allow_all,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict_router)


@app.get("/", tags=["System"])
def root():
    return {
        "name": "Sentinel Eye AI — IDC Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["System"])
def health():
    return {
        "status": "ok" if is_model_loaded() else "degraded",
        "model_loaded": is_model_loaded(),
        "model_path": str(MODEL_PATH),
        "device": str(DEVICE),
        "threshold": PREDICTION_THRESHOLD,
    }
