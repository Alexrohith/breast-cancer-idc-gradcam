"""Patient-level train/val/test split generator for the IDC histopathology dataset."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def extract_data(dataset_path: Path) -> pd.DataFrame:
    """Scan `<dataset_path>/<patient_id>/<0|1>/*.png` into a DataFrame."""
    records = []

    for patient_dir in sorted(dataset_path.iterdir()):
        if not patient_dir.is_dir() or patient_dir.name == "processed":
            continue

        for label in ("0", "1"):
            label_dir = patient_dir / label
            if not label_dir.exists():
                continue

            for img_path in label_dir.iterdir():
                if not img_path.is_file():
                    continue
                records.append({
                    "patient_id": patient_dir.name,
                    "image_path": str(img_path.resolve()),
                    "label": int(label),
                })

    if not records:
        raise ValueError(f"No labeled patch images found under {dataset_path}")

    return pd.DataFrame(records)


def split_data(df: pd.DataFrame, random_state: int = 42):
    """Split by unique patient ID to prevent data leakage across splits."""
    patients = df["patient_id"].unique()
    train_p, temp_p = train_test_split(patients, test_size=0.3, random_state=random_state)
    val_p, test_p = train_test_split(temp_p, test_size=0.5, random_state=random_state)

    return (
        df[df["patient_id"].isin(train_p)],
        df[df["patient_id"].isin(val_p)],
        df[df["patient_id"].isin(test_p)],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create patient-level train/val/test CSV splits.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR / "processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = extract_data(args.data_dir)
    train_df, val_df, test_df = split_data(df, random_state=args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(args.output_dir / "train.csv", index=False)
    val_df.to_csv(args.output_dir / "val.csv", index=False)
    test_df.to_csv(args.output_dir / "test.csv", index=False)

    print(
        f"Data split complete -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)} "
        f"(saved to {args.output_dir})"
    )


if __name__ == "__main__":
    main()
