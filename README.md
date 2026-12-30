# Sentinel Eye AI — IDC Histopathology Detection System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-4-06B6D4?logo=tailwindcss&logoColor=white)

A full-stack deep learning application for detecting **Invasive Ductal Carcinoma (IDC)** in breast histopathology image patches, complete with **Grad-CAM** explainability, a **FastAPI** inference backend, a **React + Tailwind** analysis dashboard, and a reproducible **PyTorch** training/evaluation pipeline.

> **Medical Disclaimer:** This project is strictly for educational and research purposes. It is **not** a certified medical device and must **not** be used for clinical diagnosis or patient care.

---

## Key Features

- **IDC Patch Classification:** Fine-tuned **ResNet-18** binary classifier with a custom head (`512 -> 128 -> ReLU -> Dropout -> 1`) trained using **Focal Loss** (`alpha=0.75`, `gamma=2.5`) to handle class imbalance.
- **Grad-CAM Explainability:** Single-pass inference generates class-activation heatmaps from `model.layer4[-1]` so users can inspect which tissue regions drove the prediction.
- **Patient-Level Data Splitting:** Splits patches by unique `patient_id` to prevent data leakage across train, validation, and test sets.
- **Whole-Slide Heatmap Utility:** CLI script to aggregate patch-level predictions by `(x, y)` coordinates into a smoothed patient probability overlay.
- **Interactive Dashboard:** Upload histopathology patches, toggle **Original / Heatmap / Overlay** views with adjustable opacity, inspect confidence/risk/latency metrics, export Grad-CAM PNGs, and review session scan history.
- **Validated FastAPI Service:** File type and size validation, health check endpoint, environment-configurable threshold/model path/CORS, and safe Grad-CAM hook cleanup.

---

## Architecture

```mermaid
flowchart LR
    U["User (Browser)"] --> FE["React + Vite Dashboard<br/>(frontend/)"]
    FE -->|"POST /predict (multipart image)"| API["FastAPI Server<br/>(main.py, app/routes/predict.py)"]
    API --> INF["Inference Service<br/>(app/inference.py)"]
    INF --> MOD["ResNet-18 Checkpoint<br/>(app/models/best_model.pth)"]
    INF --> CAM["Grad-CAM Generator<br/>(app/gradcam.py)"]
    CAM -->|"Base64 PNG + JSON metrics"| FE
```

---

## Repository Structure

```text
idc-ai-system/
├── app/
│   ├── core/
│   │   └── config.py           # Centralized paths, device, threshold, CORS & upload limits
│   ├── models/
│   │   └── best_model.pth      # Trained weights (gitignored — see setup below)
│   ├── routes/
│   │   └── predict.py          # POST /predict endpoint with input validation
│   ├── services/
│   │   └── heatmap.py          # CLI whole-slide probability heatmap generator
│   ├── gradcam.py              # Leak-free Grad-CAM implementation
│   └── inference.py            # Cached model loader & single-pass inference
├── ml/
│   ├── augment.py              # Train/val image transforms
│   ├── dataloader.py           # PyTorch DataLoader builders
│   ├── dataset.py              # CSV-backed IDC patch Dataset
│   ├── evaluate.py             # ROC-AUC, PR curve, confusion matrix & threshold sweep
│   ├── loss.py                 # Focal Loss implementation
│   ├── model.py                # ResNet-18 architecture factory
│   ├── split.py                # Patient-level train/val/test CSV splitter
│   └── train.py                # Training loop with early stopping
├── frontend/
│   ├── .env.example            # API base URL configuration template
│   ├── src/pages/Dashboard.jsx # Main Sentinel Eye AI dashboard
│   └── package.json
├── main.py                     # FastAPI application entrypoint
├── requirements.txt            # Python dependencies
└── .gitignore
```

---

## Quickstart

### Prerequisites

- Python **3.10+**
- Node.js **18+** and npm
- (Optional) CUDA-compatible GPU for faster training/inference

### 1. Backend Setup

```bash
git clone https://github.com/Alexrohith/breast-cancer-idc-gradcam.git
cd breast-cancer-idc-gradcam

# Create and activate virtual environment
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> **Model Weights:** Because `.pth` checkpoints are excluded from Git, either:
> - Place a trained `best_model.pth` file at `app/models/best_model.pth`, **or**
> - Train your own model using the ML pipeline section below.

Start the FastAPI server:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

### 2. Frontend Setup

```bash
cd frontend
npm install

# Optional: configure backend URL
cp .env.example .env

npm run dev
```

Open the local URL printed by Vite (typically `http://localhost:5173`).

---

## Configuration (Environment Variables)

### Backend

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `app/models/best_model.pth` | Path to trained PyTorch state dict |
| `PREDICTION_THRESHOLD` | `0.5` | Probability cutoff for `Positive` classification |
| `MAX_UPLOAD_SIZE_BYTES` | `10485760` (10 MB) | Max accepted image upload size |
| `CORS_ORIGINS` | `*` | Comma-separated list of allowed frontend origins |
| `OUTPUT_DIR` | `outputs` | Directory for evaluation reports and slide heatmaps |

### Frontend (`frontend/.env`)

| Variable | Default | Description |
|---|---|---|
| `VITE_API_URL` | `http://127.0.0.1:8000` | Base URL of the FastAPI server |

---

## API Reference

### `GET /health`

Returns service readiness, device, and active decision threshold.

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "app/models/best_model.pth",
  "device": "cpu",
  "threshold": 0.5
}
```

### `POST /predict`

Accepts `multipart/form-data` with an image field named `file` (`PNG`, `JPG`, `JPEG`).

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@sample_patch.png"
```

**Response (`200 OK`):**

```json
{
  "prediction": "Positive",
  "probability": 0.873241,
  "confidence": 0.873241,
  "threshold": 0.5,
  "risk_level": "High",
  "inference_time_ms": 142.5,
  "model": "ResNet-18",
  "heatmap": "<base64-encoded PNG>"
}
```

- `probability`: Raw sigmoid score for the IDC-positive class (`0.0`–`1.0`).
- `confidence`: Model confidence in the predicted class (`probability` for `Positive`, `1 - probability` for `Negative`).
- `risk_level`: `Low` (`< threshold`), `Moderate` (`threshold` to `< max(0.7, threshold)`), or `High` (`>= max(0.7, threshold)`).

---

## ML Pipeline

This project follows the folder structure of the public **Breast Histopathology Images (IDC)** dataset:

```text
ml/data/
└── <patient_id>/
    ├── 0/   # Non-IDC patch images
    └── 1/   # IDC-positive patch images
```

### 1. Create Patient-Level Splits

```bash
python -m ml.split --data-dir ml/data --output-dir ml/data/processed
```

### 2. Train the Model

```bash
python -m ml.train --epochs 5 --batch-size 16 --lr 1e-4
```

The best checkpoint by validation Focal Loss is saved to `app/models/best_model.pth` (override with `--save-path`).

### 3. Evaluate & Tune Threshold

```bash
python -m ml.evaluate
```

Saves `evaluation_report.json`, `roc_curve.png`, and `pr_curve.png` to `outputs/metrics/`.

### 4. Generate a Patient-Level Slide Heatmap

```bash
python -m app.services.heatmap ml/data/<patient_id>
```

Saves a side-by-side probability heatmap and overlay to `outputs/heatmaps/`.

---

## Evaluation Metrics

Run `python -m ml.evaluate` on your test split and fill in your measured results below:

| Split Threshold | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Default (`0.50`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Tuned (`best`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

---

## Roadmap

- [ ] Publish pretrained model weights via GitHub Releases / Hugging Face
- [ ] Add automated pytest suite for API and Grad-CAM regression checks
- [ ] Add Dockerfile & `docker-compose.yml` for one-command deployment
- [ ] Add Grad-CAM++ / multi-model comparison (EfficientNet, DenseNet)
- [ ] Persist scan history and downloadable PDF diagnostic summary reports

---

## License

MIT License (add a `LICENSE` file if you plan to distribute).
