"""PyTorch DataLoader builders for train, validation, and test splits."""

from pathlib import Path

from torch.utils.data import DataLoader

from ml.augment import get_transforms
from ml.dataset import IDCDataset

DEFAULT_PROCESSED_DIR = Path(__file__).resolve().parent / "data" / "processed"


def get_dataloaders(
    data_dir: Path = DEFAULT_PROCESSED_DIR,
    batch_size: int = 16,
    eval_batch_size: int = 32,
    num_workers: int = 2,
):
    train_tf, val_tf = get_transforms()

    train_ds = IDCDataset(data_dir / "train.csv", transform=train_tf)
    val_ds = IDCDataset(data_dir / "val.csv", transform=val_tf)
    test_ds = IDCDataset(data_dir / "test.csv", transform=val_tf)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True),
        DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0),
    )
