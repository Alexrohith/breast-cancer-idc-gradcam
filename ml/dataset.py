import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class IDCDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = row["image_path"]

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"❌ Error loading: {img_path}")
            raise e

        label = row["label"]

        if self.transform:
            image = self.transform(image)

        return image, label