"""Training script for the ResNet-18 IDC classifier using Focal Loss."""

import argparse
from pathlib import Path

import torch
import torch.optim as optim
from tqdm import tqdm

from app.core.config import DEVICE, MODEL_PATH
from ml.dataloader import DEFAULT_PROCESSED_DIR, get_dataloaders
from ml.loss import FocalLoss
from ml.model import get_model


def validate(model: torch.nn.Module, loader, criterion) -> float:
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)
            outputs = model(imgs)
            total_loss += criterion(outputs, labels).item()

    return total_loss / max(len(loader), 1)


def train(
    data_dir: Path = DEFAULT_PROCESSED_DIR,
    save_path: Path = MODEL_PATH,
    epochs: int = 5,
    lr: float = 1e-4,
    alpha: float = 0.75,
    gamma: float = 2.5,
    patience: int = 2,
    batch_size: int = 16,
    num_workers: int = 2,
) -> None:
    print(f"Training started on device: {DEVICE}")
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    model = get_model(pretrained=True).to(DEVICE)
    criterion = FocalLoss(alpha=alpha, gamma=gamma)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_loss = float("inf")
    patience_counter = 0
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        model.train()
        total_loss = 0.0

        progress = tqdm(train_loader, desc="Training", leave=False)
        for imgs, labels in progress:
            imgs = imgs.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = total_loss / max(len(train_loader), 1)
        val_loss = validate(model, val_loader, criterion)

        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to {save_path}")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    print("Training complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the IDC ResNet-18 classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--save-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--gamma", type=float, default=2.5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        save_path=args.save_path,
        epochs=args.epochs,
        lr=args.lr,
        alpha=args.alpha,
        gamma=args.gamma,
        patience=args.patience,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
