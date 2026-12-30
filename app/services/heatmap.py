"""Patient-level whole-slide probability heatmap generator."""

import argparse
import re
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms

from app.core.config import DEVICE, HEATMAPS_DIR, IMAGE_SIZE, MODEL_PATH
from ml.model import get_model


def extract_coords(filename: str) -> tuple[int, int]:
    """Extract patch (x, y) coordinates from filenames formatted like '*_x123_y456_*'."""
    match = re.search(r"x(\d+)_y(\d+)", filename)
    if not match:
        raise ValueError(f"Could not parse coordinates from filename: {filename}")
    return int(match.group(1)), int(match.group(2))


def load_model(model_path: Path = MODEL_PATH) -> torch.nn.Module:
    model = get_model(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


def generate_heatmap(patient_folder: Path, model_path: Path = MODEL_PATH) -> dict[tuple[int, int], float]:
    """Score all labeled patches for a single patient and map probabilities to (x, y)."""
    model = load_model(model_path)
    heatmap: dict[tuple[int, int], float] = {}

    for label in ("0", "1"):
        folder = patient_folder / label
        if not folder.exists():
            continue

        for img_path in folder.iterdir():
            if not img_path.is_file():
                continue
            try:
                x, y = extract_coords(img_path.name)
                img = Image.open(img_path).convert("RGB")
                tensor = transform(img).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    prob = torch.sigmoid(model(tensor)).item()
                heatmap[(x, y)] = prob
            except Exception as exc:
                print(f"Skipped {img_path.name}: {exc}")

    return heatmap


def build_grid(heatmap: dict[tuple[int, int], float]) -> np.ndarray:
    xs = [coord[0] for coord in heatmap]
    ys = [coord[1] for coord in heatmap]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    grid = np.zeros((max_y - min_y + 1, max_x - min_x + 1), dtype=np.float32)
    for (x, y), prob in heatmap.items():
        grid[y - min_y, x - min_x] = prob
    return grid


def visualize_overlay(
    heatmap: dict[tuple[int, int], float],
    patient_folder: Path,
    save_path: Path | None = None,
    show: bool = False,
) -> None:
    if not heatmap:
        print("Empty heatmap — no valid patches found.")
        return

    grid = build_grid(heatmap)
    grid = np.power(np.clip(grid, 0.0, 1.0), 0.3)
    grid = gaussian_filter(grid, sigma=5)

    heatmap_resized = cv2.resize(grid, (512, 512), interpolation=cv2.INTER_CUBIC)
    heatmap_resized = heatmap_resized / (float(heatmap_resized.max()) + 1e-8)
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)

    sample_img_path = None
    for label in ("0", "1"):
        folder = patient_folder / label
        if folder.exists():
            files = [p for p in folder.iterdir() if p.is_file()]
            if files:
                sample_img_path = files[0]
                break

    if sample_img_path is None:
        print("No sample image found.")
        return

    base_img = cv2.imread(str(sample_img_path))
    base_img = cv2.resize(base_img, (512, 512))
    overlay = cv2.addWeighted(base_img, 0.6, heatmap_color, 0.4, 0)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Patient Probability Heatmap")
    plt.imshow(cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Overlay")
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved slide heatmap to {save_path}")

    if show:
        plt.show()
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a slide-level probability heatmap.")
    parser.add_argument("patient_dir", type=Path, help="Path to patient directory containing 0/ and 1/ patch folders.")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, default=None, help="Output PNG path (defaults to outputs/heatmaps/).")
    parser.add_argument("--show", action="store_true", help="Display matplotlib window interactively.")
    args = parser.parse_args()

    heatmap = generate_heatmap(args.patient_dir, model_path=args.model_path)
    output_path = args.output or (HEATMAPS_DIR / f"{args.patient_dir.name}_heatmap.png")
    visualize_overlay(heatmap, args.patient_dir, save_path=output_path, show=args.show)


if __name__ == "__main__":
    main()
