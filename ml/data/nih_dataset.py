from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class NIHChestXrayDataset(Dataset):
    """
    PyTorch dataset for NIH ChestX-ray14.

    Supports multi-label classification and official
    NIH training and testing partitions.
    """

    DISEASES = (
        "Atelectasis",
        "Cardiomegaly",
        "Effusion",
        "Infiltration",
        "Mass",
        "Nodule",
        "Pneumonia",
        "Pneumothorax",
        "Consolidation",
        "Edema",
        "Emphysema",
        "Fibrosis",
        "Pleural_Thickening",
        "Hernia",
    )

    def __init__(
        self,
        root_dir: str = "data/raw/nih_chestxray14",
        split: str = "train_val",
        transform: Optional[Callable] = None,
    ):
        self.root_dir = Path(root_dir)
        self.image_dir = self.root_dir / "images"
        self.transform = transform
        self.split = split

        self.metadata_path = (
            self.root_dir / "Data_Entry_2017_v2020.csv"
        )

        if split not in {"train_val", "test", "all"}:
            raise ValueError(
                "split must be train_val, test, or all"
            )

        if not self.image_dir.is_dir():
            raise FileNotFoundError(
                f"Image directory missing: {self.image_dir}"
            )

        if not self.metadata_path.is_file():
            raise FileNotFoundError(
                f"Metadata missing: {self.metadata_path}"
            )

        self.image_paths = self._index_images()
        self.data = self._load_metadata()

    def _index_images(self):

        image_paths = {}

        for path in self.image_dir.rglob("*.png"):

            if path.name in image_paths:
                raise ValueError(
                    f"Duplicate image filename: {path.name}"
                )

            image_paths[path.name] = path

        if not image_paths:
            raise ValueError("No PNG images found.")

        return image_paths

    def _load_metadata(self):

        df = pd.read_csv(self.metadata_path)

        required_columns = {
            "Image Index",
            "Finding Labels",
            "Patient ID",
        }

        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing metadata columns: {missing}"
            )

        df = df[
            df["Image Index"].isin(self.image_paths)
        ].copy()

        if df["Image Index"].duplicated().any():
            raise ValueError(
                "Duplicate image metadata detected."
            )

        if len(df) != len(self.image_paths):
            raise ValueError(
                "Some images have no matching metadata."
            )

        if df[list(required_columns)].isna().any().any():
            raise ValueError(
                "Missing required metadata values."
            )

        if self.split != "all":

            split_file = self.root_dir / (
                "train_val_list.txt"
                if self.split == "train_val"
                else "test_list.txt"
            )

            if not split_file.is_file():
                raise FileNotFoundError(
                    f"Split file missing: {split_file}"
                )

            filenames = {
                line.strip()
                for line in split_file.read_text(
                    encoding="utf-8-sig"
                ).splitlines()
                if line.strip()
            }

            df = df[
                df["Image Index"].isin(filenames)
            ].copy()

        if df.empty:
            raise ValueError(
                f"No images available for split: {self.split}"
            )

        return df.reset_index(drop=True)

    @classmethod
    def encode_labels(cls, findings: str):

        labels = {
            label.strip()
            for label in findings.split("|")
        }

        unknown = labels - set(cls.DISEASES) - {"No Finding"}

        if unknown:
            raise ValueError(
                f"Unknown disease labels: {unknown}"
            )

        if "No Finding" in labels and len(labels) > 1:
            raise ValueError(
                "Conflicting No Finding label."
            )

        return torch.tensor(
            [
                float(disease in labels)
                for disease in cls.DISEASES
            ],
            dtype=torch.float32,
        )

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        filename = row["Image Index"]
        image_path = self.image_paths[filename]

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        labels = self.encode_labels(
            row["Finding Labels"]
        )

        return {
            "image": image,
            "labels": labels,
            "patient_id": str(row["Patient ID"]),
            "filename": filename,
        }

    def get_patient_ids(self):

        return set(
            self.data["Patient ID"].astype(str)
        )

    def get_disease_distribution(self):

        return (
            self.data["Finding Labels"]
            .str.split("|", regex=False)
            .explode()
            .value_counts()
        )