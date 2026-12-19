"""
Clinical training data integration.

Connects the verified patient split manifest with
the existing clinical preprocessing and training
infrastructure.

Dataset:
    PhysioNet Challenge 2019 - Training Set A.

Training Set B is excluded from model development.

Patient-level partitions:
    Training
    Validation
    Calibration
"""

from __future__ import annotations

import hashlib
import json
import random
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split

from torch.utils.data import Subset

from ml.data.physionet_loader import (
    PhysioNetDataset,
)

from ml.data.clinical_splits import (
    DATA_ROOT,
    SUMMARY_PATH,
    load_splits,
    calculate_fingerprint,
)

from ml.training.train_icu import (
    ClinicalTrainingConfig,
    fit_clinical_pipeline,
    create_loaders,
    calculate_positive_weight,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

@dataclass
class ClinicalDataConfig:

    batch_size: int = 16

    seed: int = 42

    development_mode: bool = False

    development_train_patients: int = 256

    development_validation_patients: int = 64

    verify_file_hashes: bool = True

    max_positive_weight: float = 50.0

    def validate(self) -> None:

        if self.batch_size <= 0:

            raise ValueError(
                "Batch size must be positive."
            )

        if self.seed < 0:

            raise ValueError(
                "Random seed cannot be negative."
            )

        if self.development_train_patients < 2:

            raise ValueError(
                "Development training requires "
                "at least two patients."
            )

        if self.development_validation_patients < 2:

            raise ValueError(
                "Development validation requires "
                "at least two patients."
            )

        if (
            not np.isfinite(self.max_positive_weight)
            or self.max_positive_weight <= 0
        ):

            raise ValueError(
                "Invalid positive class weight limit."
            )


# ==========================================================
# REPRODUCIBILITY
# ==========================================================

def set_seed(seed: int = 42) -> None:

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ==========================================================
# CLINICAL DATA MANAGER
# ==========================================================

class ClinicalDataManager:

    def __init__(
        self,
        config: Optional[ClinicalDataConfig] = None,
    ):

        self.config = (
            config
            if config is not None
            else ClinicalDataConfig()
        )

        self.config.validate()

        set_seed(self.config.seed)

        self.dataset = None

        self.manifest = None

        self.summary = None

        self.patient_to_index = {}

        self.training = None

        self.validation = None

        self.calibration = None

        self.pipeline = None

        self.train_loader = None

        self.validation_loader = None

        self.positive_weight = None

        self.manifest_fingerprint = None

        self.training_config = None

        self._partitions_ready = False

    # ======================================================
    # LOAD SAVED PATIENT PARTITIONS
    # ======================================================

    def load_manifest(self) -> None:

        print(
            "\n========== LOADING PATIENT MANIFEST =========="
        )

        self.manifest = load_splits()

        with SUMMARY_PATH.open(
            "r",
            encoding="utf-8",
        ) as stream:

            self.summary = json.load(stream)

        self.manifest_fingerprint = (
            calculate_fingerprint(
                self.manifest
            )
        )

        if (
            self.manifest_fingerprint
            != self.summary["manifest_sha256"]
        ):

            raise RuntimeError(
                "Patient manifest fingerprint mismatch."
            )

        if len(self.manifest) != 20336:

            raise ValueError(
                "Unexpected patient count."
            )

        if not self.manifest[
            "source"
        ].eq("A").all():

            raise ValueError(
                "Only Set A is permitted."
            )

        if self.manifest[
            "patient_id"
        ].duplicated().any():

            raise ValueError(
                "Duplicate patient identifiers."
            )

        print("Manifest loaded successfully")

        print(
            "Total patient assignments:",
            len(self.manifest),
        )

        print(
            "Fingerprint:",
            self.manifest_fingerprint,
        )

    # ======================================================
    # ORIGINAL FILE VERIFICATION
    # ======================================================

    def verify_original_files(self) -> None:

        if self.manifest is None:

            raise RuntimeError(
                "Load the manifest first."
            )

        print(
            "\n========== ORIGINAL FILE VERIFICATION =========="
        )

        root = DATA_ROOT.resolve()

        total = len(self.manifest)

        for index, row in enumerate(
            self.manifest.itertuples(index=False),
            start=1,
        ):

            path = (
                root / row.filename
            ).resolve()

            if not path.is_relative_to(root):

                raise ValueError(
                    "Patient file outside Set A directory."
                )

            if not path.is_file():

                raise FileNotFoundError(
                    f"Missing patient file: {path.name}"
                )

            if path.stat().st_size == 0:

                raise ValueError(
                    f"Empty patient file: {path.name}"
                )

            if path.stem != str(row.patient_id):

                raise ValueError(
                    "Patient filename and identifier mismatch."
                )

            if self.config.verify_file_hashes:

                digest = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

                if digest != row.sha256:

                    raise RuntimeError(
                        f"Patient file changed: {path.name}"
                    )

            if index % 4000 == 0 or index == total:

                print(
                    f"Verified files: {index}/{total}"
                )

        print("Original file verification passed")

    # ======================================================
    # DATASET INITIALIZATION
    # ======================================================

    def initialize_dataset(self) -> None:

        if self.manifest is None:

            raise RuntimeError(
                "Load the manifest first."
            )

        print(
            "\n========== DATASET INITIALIZATION =========="
        )

        self.dataset = PhysioNetDataset(
            root_dir="data/raw/physionet2019",
            source="A",
            max_patients=None,
        )

        if len(self.dataset) != len(self.manifest):

            raise ValueError(
                "Dataset and manifest sizes do not match."
            )

        print("Dataset patients:", len(self.dataset))

        print(
            "Raw clinical features:",
            len(
                self.dataset.get_feature_names()
            ),
        )

    # ======================================================
    # PATIENT IDENTIFIER MATCHING
    # ======================================================

    @staticmethod
    def normalize_patient_id(patient_id) -> str:
        """
        Normalize Set A patient identifiers.

        Supported formats:
            p000001
            p000001.psv
            A_p000001
            A_p000001.psv

        Set B and malformed identifiers are rejected.
        """

        import re

        if patient_id is None:
            raise ValueError(
                "Patient identifier cannot be empty."
            )

        value = str(patient_id).strip()

        if not value:
            raise ValueError(
                "Patient identifier cannot be empty."
            )

        match = re.fullmatch(
            r"(?:A_)?(p[0-9]{6})(?:\.psv)?",
            value,
        )

        if match is None:
            raise ValueError(
                "Invalid or unsupported Set A "
                f"patient identifier: {value}"
            )

        return match.group(1)

    def build_patient_index(self) -> None:

        if self.dataset is None:

            raise RuntimeError(
                "Initialize the dataset first."
            )

        print(
            "\n========== PATIENT IDENTIFIER MATCHING =========="
        )

        manifest_ids = set(
            self.manifest["patient_id"].astype(str)
        )

        mapping = {}

        for index in range(len(self.dataset)):

            record = self.dataset[index]

            patient_id = self.normalize_patient_id(
                record["patient_id"]
            )

            if record["source"] != "A":

                raise ValueError(
                    "Unexpected patient source."
                )

            if patient_id not in manifest_ids:

                raise ValueError(
                    "Dataset patient identifier does not "
                    f"match the manifest: {patient_id}"
                )

            if patient_id in mapping:

                raise ValueError(
                    "Duplicate dataset patient identifier."
                )

            mapping[patient_id] = index

            if (
                (index + 1) % 4000 == 0
                or index + 1 == len(self.dataset)
            ):

                print(
                    f"Matched patients: "
                    f"{index + 1}/{len(self.dataset)}"
                )

        if set(mapping) != manifest_ids:

            raise ValueError(
                "Patient identifier coverage mismatch."
            )

        self.patient_to_index = mapping

        print("Patient identifier matching passed")

    # ======================================================
    # DEVELOPMENT SUBSET
    # ======================================================

    def select_development_subset(
        self,
        frame: pd.DataFrame,
        size: int,
    ) -> pd.DataFrame:

        if size >= len(frame):

            return frame.copy()

        selected, _ = train_test_split(
            frame,
            train_size=size,
            random_state=self.config.seed,
            stratify=frame["positive_patient"],
            shuffle=True,
        )

        if selected[
            "positive_patient"
        ].nunique() != 2:

            raise ValueError(
                "Development subset requires both classes."
            )

        return selected.sort_values(
            "patient_id"
        ).reset_index(drop=True)

    # ======================================================
    # CREATE PYTORCH SUBSETS
    # ======================================================

    def create_partitions(self) -> None:

        if not self.patient_to_index:

            raise RuntimeError(
                "Build the patient index first."
            )

        print(
            "\n========== CREATING PATIENT PARTITIONS =========="
        )

        train_frame = self.manifest.loc[
            self.manifest["split"] == "train"
        ].copy()

        validation_frame = self.manifest.loc[
            self.manifest["split"] == "validation"
        ].copy()

        calibration_frame = self.manifest.loc[
            self.manifest["split"] == "calibration"
        ].copy()

        if self.config.development_mode:

            train_frame = (
                self.select_development_subset(
                    train_frame,
                    self.config.development_train_patients,
                )
            )

            validation_frame = (
                self.select_development_subset(
                    validation_frame,
                    self.config.development_validation_patients,
                )
            )

        train_indices = [
            self.patient_to_index[patient_id]
            for patient_id in train_frame["patient_id"]
        ]

        validation_indices = [
            self.patient_to_index[patient_id]
            for patient_id in validation_frame["patient_id"]
        ]

        calibration_indices = [
            self.patient_to_index[patient_id]
            for patient_id in calibration_frame["patient_id"]
        ]

        if set(train_indices) & set(validation_indices):

            raise RuntimeError(
                "Training-validation leakage detected."
            )

        if set(train_indices) & set(calibration_indices):

            raise RuntimeError(
                "Training-calibration leakage detected."
            )

        if set(validation_indices) & set(calibration_indices):

            raise RuntimeError(
                "Validation-calibration leakage detected."
            )

        self.training = Subset(
            self.dataset,
            train_indices,
        )

        self.validation = Subset(
            self.dataset,
            validation_indices,
        )

        self.calibration = Subset(
            self.dataset,
            calibration_indices,
        )

        self._partitions_ready = True

        print(
            "Development mode:",
            self.config.development_mode,
        )

        print("Training patients:", len(self.training))

        print("Validation patients:", len(self.validation))

        print(
            "Reserved calibration patients:",
            len(self.calibration),
        )

        print("Patient isolation passed")

    # ======================================================
    # TRAINING CONFIGURATION
    # ======================================================

    def create_training_config(self):

        self.training_config = ClinicalTrainingConfig(
            batch_size=self.config.batch_size,
            epochs=1,
            max_patients=(
                len(self.training) + len(self.validation)
                if self.config.development_mode
                else None
            ),
        )

        return self.training_config

    # ======================================================
    # TRAINING-ONLY PREPROCESSING
    # ======================================================

    def fit_preprocessing(self) -> None:

        if not self._partitions_ready:

            raise RuntimeError(
                "Prepare patient partitions first."
            )

        print(
            "\n========== TRAINING-ONLY PREPROCESSING =========="
        )

        training_config = (
            self.create_training_config()
        )

        self.pipeline = fit_clinical_pipeline(
            self.dataset,
            self.training,
            training_config,
        )

        dimension = (
            self.pipeline.get_clinical_dimension()
        )

        if dimension != 116:

            raise ValueError(
                f"Expected 116 features, "
                f"received {dimension}."
            )

        print(
            "Preprocessing fitted on patients:",
            len(self.training),
        )

        print(
            "Final feature dimension:",
            dimension,
        )

        print("Training-only preprocessing completed")

    # ======================================================
    # TRAINING CLASS WEIGHT
    # ======================================================

    def calculate_class_weight(self) -> torch.Tensor:

        if not self._partitions_ready:

            raise RuntimeError(
                "Prepare patient partitions first."
            )

        print(
            "\n========== TRAINING CLASS WEIGHT =========="
        )

        self.positive_weight = (
            calculate_positive_weight(
                self.training,
                max_weight=self.config.max_positive_weight,
            )
        )

        if not torch.isfinite(
            self.positive_weight
        ).all():

            raise ValueError(
                "Invalid positive weight."
            )

        if self.positive_weight.numel() != 1:

            raise ValueError(
                "Expected a single positive weight."
            )

        if self.positive_weight.item() <= 0:

            raise ValueError(
                "Positive weight must be greater than zero."
            )

        if not self.config.development_mode:

            expected = min(
                self.summary["partitions"]["train"][
                    "raw_positive_weight"
                ],
                self.config.max_positive_weight,
            )

            if not np.isclose(
                self.positive_weight.item(),
                expected,
                rtol=1e-5,
                atol=1e-5,
            ):

                raise RuntimeError(
                    "Training weight differs from "
                    "verified manifest."
                )

        print(
            "Applied positive weight:",
            self.positive_weight.item(),
        )

        return self.positive_weight

    # ======================================================
    # DATALOADER CREATION
    # ======================================================

    def create_dataloaders(self) -> None:

        if self.pipeline is None:

            raise RuntimeError(
                "Fit preprocessing first."
            )

        if self.training_config is None:

            raise RuntimeError(
                "Training configuration missing."
            )

        print(
            "\n========== DATALOADER CREATION =========="
        )

        (
            self.train_loader,
            self.validation_loader,
        ) = create_loaders(
            self.training,
            self.validation,
            self.pipeline,
            self.training_config,
        )

        if len(self.train_loader) == 0:

            raise RuntimeError(
                "Empty training loader."
            )

        if len(self.validation_loader) == 0:

            raise RuntimeError(
                "Empty validation loader."
            )

        print(
            "Training batches:",
            len(self.train_loader),
        )

        print(
            "Validation batches:",
            len(self.validation_loader),
        )

        print(
            "Batch size:",
            self.config.batch_size,
        )

    # ======================================================
    # COMPLETE PREPARATION
    # ======================================================

    def prepare(self):

        if self._partitions_ready:

            raise RuntimeError(
                "This data manager has already been prepared. "
                "Create a new manager for another run."
            )

        start = time.time()

        self.load_manifest()

        self.verify_original_files()

        self.initialize_dataset()

        self.build_patient_index()

        self.create_partitions()

        self.fit_preprocessing()

        self.calculate_class_weight()

        self.create_dataloaders()

        print(
            "\n========== DATA PREPARATION COMPLETE =========="
        )

        print(
            "Execution time:",
            round(time.time() - start, 2),
            "seconds",
        )

        return self

    # ======================================================
    # STATUS REPORT
    # ======================================================

    def get_status(self) -> dict:

        return {
            "development_mode": (
                self.config.development_mode
            ),

            "dataset_loaded": (
                self.dataset is not None
            ),

            "manifest_loaded": (
                self.manifest is not None
            ),

            "manifest_fingerprint": (
                self.manifest_fingerprint
            ),

            "training_patients": (
                len(self.training)
                if self.training is not None
                else 0
            ),

            "validation_patients": (
                len(self.validation)
                if self.validation is not None
                else 0
            ),

            "calibration_patients": (
                len(self.calibration)
                if self.calibration is not None
                else 0
            ),

            "input_dimension": (
                self.pipeline.get_clinical_dimension()
                if self.pipeline is not None
                else None
            ),

            "positive_weight": (
                float(self.positive_weight.item())
                if self.positive_weight is not None
                else None
            ),

            "training_batches": (
                len(self.train_loader)
                if self.train_loader is not None
                else 0
            ),

            "validation_batches": (
                len(self.validation_loader)
                if self.validation_loader is not None
                else 0
            ),

            "batch_size": self.config.batch_size,

            "seed": self.config.seed,

            "test_source": "training_setB",
        }