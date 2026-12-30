"""Evaluation script with ROC-AUC, PR curve, confusion matrix, and threshold tuning."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from app.core.config import DEVICE, METRICS_DIR, MODEL_PATH
from ml.dataloader import DEFAULT_PROCESSED_DIR, get_dataloaders
from ml.model import get_model


def evaluate(
    data_dir: Path = DEFAULT_PROCESSED_DIR,
    model_path: Path = MODEL_PATH,
    metrics_dir: Path = METRICS_DIR,
    show: bool = False,
) -> dict:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"Evaluation started on device: {DEVICE}")
    _, _, test_loader = get_dataloaders(data_dir=data_dir)

    model = get_model(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            outputs = model(imgs)
            probs = torch.sigmoid(outputs).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    default_preds = (all_probs >= 0.5).astype(int)
    roc_auc = float(roc_auc_score(all_labels, all_probs))

    default_metrics = {
        "threshold": 0.5,
        "accuracy": float(accuracy_score(all_labels, default_preds)),
        "precision": float(precision_score(all_labels, default_preds, zero_division=0)),
        "recall": float(recall_score(all_labels, default_preds, zero_division=0)),
        "f1": float(f1_score(all_labels, default_preds, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(all_labels, default_preds).tolist(),
    }

    print("\nDefault Metrics (threshold = 0.50)")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"  {key.upper():>10}: {default_metrics[key]:.4f}")
    print("  Confusion Matrix:", default_metrics["confusion_matrix"])

    metrics_dir.mkdir(parents=True, exist_ok=True)

    # ROC curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(metrics_dir / "roc_curve.png", dpi=150)
    if show:
        plt.show()
    plt.close()

    # Precision-Recall curve
    precision_vals, recall_vals, _ = precision_recall_curve(all_labels, all_probs)
    plt.figure()
    plt.plot(recall_vals, precision_vals)
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(metrics_dir / "pr_curve.png", dpi=150)
    if show:
        plt.show()
    plt.close()

    # Threshold sweep
    print("\nThreshold Tuning:")
    best_f1 = -1.0
    best_threshold = 0.5
    for t in np.arange(0.3, 0.9, 0.05):
        preds = (all_probs >= t).astype(int)
        p = precision_score(all_labels, preds, zero_division=0)
        r = recall_score(all_labels, preds, zero_division=0)
        f1 = f1_score(all_labels, preds, zero_division=0)
        print(f"  t={t:.2f} | P={p:.3f} | R={r:.3f} | F1={f1:.3f}")
        if f1 > best_f1:
            best_f1 = float(f1)
            best_threshold = float(round(t, 2))

    final_preds = (all_probs >= best_threshold).astype(int)
    tuned_metrics = {
        "threshold": best_threshold,
        "accuracy": float(accuracy_score(all_labels, final_preds)),
        "precision": float(precision_score(all_labels, final_preds, zero_division=0)),
        "recall": float(recall_score(all_labels, final_preds, zero_division=0)),
        "f1": float(f1_score(all_labels, final_preds, zero_division=0)),
        "confusion_matrix": confusion_matrix(all_labels, final_preds).tolist(),
    }

    report = {"default": default_metrics, "tuned": tuned_metrics}
    report_path = metrics_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nBest Threshold: {best_threshold:.2f} (F1={tuned_metrics['f1']:.4f})")
    print(f"Saved report and plots to {metrics_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained IDC ResNet-18 model.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    evaluate(
        data_dir=args.data_dir,
        model_path=args.model_path,
        metrics_dir=args.metrics_dir,
        show=args.show,
    )


if __name__ == "__main__":
    main()
