"""
Unified preprocessing pipeline for multimodal AI.

Supports:
    - ICU clinical preprocessing
    - Chest X-ray preprocessing
    - Variable-length sequence padding
    - Clinical batch preparation
    - Image batch preparation
    - Inference input preparation
    - Pipeline serialization
    - Independent modality processing

Clinical records and images are processed independently.
Patient linkage must be verified before multimodal fusion.
"""

import json

from pathlib import Path
from typing import Iterable, Sequence, Union

import numpy as np
import torch

from PIL import Image

from torch.nn.utils.rnn import pad_sequence

from ml.preprocessing.preprocessing_pipeline import (
    ClinicalPreprocessingPipeline,
    build_clinical_pipeline,
)

from ml.preprocessing.image_preprocessing import (
    get_train_transforms,
    get_validation_transforms,
    get_test_transforms,
    get_inference_transforms,
)


class UnifiedPreprocessingPipeline:
    """
    Unified interface for clinical and image preprocessing.

    Clinical output:
        (batch_size, sequence_length, clinical_dimension)

    Image output:
        (batch_size, 3, image_size, image_size)
    """

    VERSION = "1.0"

    def __init__(
        self,
        feature_names: Sequence[str],
        image_size: int = 224,
        rolling_window: int = 6,
        forward_fill_limit: int = 6,
        include_mask: bool = True,
        use_feature_engineering: bool = True,
    ):

        if (
            not isinstance(image_size, int)
            or image_size <= 0
        ):
            raise ValueError(
                "Image size must be a positive integer."
            )

        self.feature_names = list(feature_names)

        self.image_size = image_size

        self.clinical_pipeline = build_clinical_pipeline(
            feature_names=self.feature_names,
            rolling_window=rolling_window,
            forward_fill_limit=forward_fill_limit,
            include_mask=include_mask,
            use_feature_engineering=use_feature_engineering,
        )

        self.image_transforms = {
            "train": get_train_transforms(
                image_size=image_size
            ),

            "validation": get_validation_transforms(
                image_size=image_size
            ),

            "test": get_test_transforms(
                image_size=image_size
            ),

            "inference": get_inference_transforms(
                image_size=image_size
            ),
        }

    @property
    def is_fitted(self):
        """
        Return clinical preprocessing fitting status.
        """

        return self.clinical_pipeline.is_fitted

    def fit(
        self,
        training_patients: Iterable[dict],
    ):
        """
        Fit clinical preprocessing statistics using
        training patients only.
        """

        self.clinical_pipeline.fit(
            training_patients
        )

        return self

    def get_clinical_dimension(self) -> int:
        """
        Return final clinical input dimension.
        """

        return (
            self.clinical_pipeline.get_output_dimension()
        )

    def get_clinical_feature_names(self):
        """
        Return ordered clinical input feature names.
        """

        return (
            self.clinical_pipeline.get_output_feature_names()
        )

    def get_image_shape(self):
        """
        Return image tensor dimensions.
        """

        return (
            3,
            self.image_size,
            self.image_size,
        )

    def get_image_transform(
        self,
        mode: str = "inference",
    ):
        """
        Retrieve the appropriate image transformation.
        """

        if mode not in self.image_transforms:

            raise ValueError(
                "Image mode must be train, validation, "
                "test, or inference."
            )

        return self.image_transforms[mode]

    def preprocess_clinical(
        self,
        patient: dict,
    ) -> dict:
        """
        Process a single clinical patient record.
        """

        processed = (
            self.clinical_pipeline.transform_patient(
                patient
            )
        )

        return processed

    def preprocess_image(
        self,
        image: Union[str, Path, Image.Image],
        mode: str = "inference",
    ) -> torch.Tensor:
        """
        Process an image from a file path or PIL object.
        """

        transform = self.get_image_transform(
            mode
        )

        if isinstance(image, (str, Path)):

            tensor = transform.preprocess_image(
                image
            )

        elif isinstance(image, Image.Image):

            tensor = transform(image)

        else:

            raise TypeError(
                "Expected an image path or PIL image."
            )

        if tuple(tensor.shape) != self.get_image_shape():

            raise RuntimeError(
                "Unexpected image dimensions."
            )

        if not torch.isfinite(tensor).all().item():

            raise RuntimeError(
                "Image tensor contains invalid values."
            )

        return tensor

    def prepare_clinical_inference(
        self,
        features: np.ndarray,
    ) -> dict:
        """
        Prepare one patient's clinical sequence
        for LSTM inference.
        """

        tensor = self.clinical_pipeline.prepare_inference(
            features
        )

        sequence_length = tensor.shape[1]

        lengths = torch.tensor(
            [sequence_length],
            dtype=torch.long,
        )

        valid_mask = torch.ones(
            (1, sequence_length),
            dtype=torch.bool,
        )

        return {
            "features": tensor,
            "lengths": lengths,
            "valid_mask": valid_mask,
        }

    def prepare_image_inference(
        self,
        image: Union[str, Path, Image.Image],
    ) -> torch.Tensor:
        """
        Prepare one image for CNN inference.
        """

        tensor = self.preprocess_image(
            image,
            mode="inference",
        )

        return tensor.unsqueeze(0)

    def prepare_image_batch(
        self,
        images: Sequence,
        mode: str = "inference",
    ) -> torch.Tensor:
        """
        Process multiple images and create a batch.
        """

        if len(images) == 0:

            raise ValueError(
                "Image batch cannot be empty."
            )

        tensors = [
            self.preprocess_image(
                image,
                mode=mode,
            )
            for image in images
        ]

        batch = torch.stack(
            tensors,
            dim=0,
        )

        if not torch.isfinite(batch).all().item():

            raise RuntimeError(
                "Image batch contains invalid values."
            )

        return batch

    @staticmethod
    def collate_clinical_batch(
        patients: Sequence[dict],
    ) -> dict:
        """
        Pad already-preprocessed clinical sequences.

        Padding conventions:
            Feature padding: 0.0
            Label padding: -1
            Valid mask: True for observed sequence positions

        Padded targets must be excluded from loss
        and evaluation calculations.
        """

        if len(patients) == 0:

            raise ValueError(
                "Clinical batch cannot be empty."
            )

        features = []

        labels = []

        lengths = []

        patient_ids = []

        sources = []

        label_presence = [
            "labels" in patient
            for patient in patients
        ]

        if any(label_presence) and not all(label_presence):

            raise ValueError(
                "Cannot mix labelled and unlabelled "
                "patients in the same batch."
            )

        has_labels = all(label_presence)

        expected_dimension = None

        for patient in patients:

            required_fields = {
                "patient_id",
                "features",
                "sequence_length",
            }

            missing = required_fields - set(
                patient.keys()
            )

            if missing:

                raise ValueError(
                    f"Missing clinical fields: {missing}"
                )

            tensor = torch.as_tensor(
                patient["features"],
                dtype=torch.float32,
            )

            if tensor.ndim != 2:

                raise ValueError(
                    "Patient features must be two-dimensional."
                )

            if tensor.shape[0] == 0:

                raise ValueError(
                    "Empty patient sequence detected."
                )

            if not torch.isfinite(tensor).all().item():

                raise ValueError(
                    "Non-finite clinical features detected."
                )

            if expected_dimension is None:

                expected_dimension = tensor.shape[1]

            if tensor.shape[1] != expected_dimension:

                raise ValueError(
                    "Inconsistent clinical feature dimensions."
                )

            sequence_length = int(
                patient["sequence_length"]
            )

            if sequence_length != tensor.shape[0]:

                raise ValueError(
                    "Patient sequence length mismatch."
                )

            features.append(tensor)

            lengths.append(sequence_length)

            patient_ids.append(
                patient["patient_id"]
            )

            sources.append(
                patient.get("source", "unknown")
            )

            if has_labels:

                target = torch.as_tensor(
                    patient["labels"],
                    dtype=torch.float32,
                )

                if target.ndim != 1:

                    raise ValueError(
                        "Targets must be one-dimensional."
                    )

                if len(target) != sequence_length:

                    raise ValueError(
                        "Target sequence length mismatch."
                    )

                if not (
                    (target == 0) | (target == 1)
                ).all().item():

                    raise ValueError(
                        "Invalid sepsis labels detected."
                    )

                labels.append(target)

        padded_features = pad_sequence(
            features,
            batch_first=True,
            padding_value=0.0,
        )

        lengths_tensor = torch.tensor(
            lengths,
            dtype=torch.long,
        )

        maximum_length = padded_features.shape[1]

        valid_mask = (
            torch.arange(maximum_length).unsqueeze(0)
            < lengths_tensor.unsqueeze(1)
        )

        result = {
            "features": padded_features,

            "lengths": lengths_tensor,

            "valid_mask": valid_mask,

            "patient_ids": patient_ids,

            "sources": sources,
        }

        if has_labels:

            padded_labels = pad_sequence(
                labels,
                batch_first=True,
                padding_value=-1.0,
            )

            result["labels"] = padded_labels

        return result

    def prepare_clinical_batch(
        self,
        patients: Sequence[dict],
    ) -> dict:
        """
        Process and dynamically pad raw clinical records.
        """

        if len(patients) == 0:

            raise ValueError(
                "Clinical batch cannot be empty."
            )

        processed_patients = [
            self.preprocess_clinical(patient)
            for patient in patients
        ]

        batch = self.collate_clinical_batch(
            processed_patients
        )

        if batch["features"].shape[-1] != (
            self.get_clinical_dimension()
        ):

            raise RuntimeError(
                "Unexpected clinical batch dimension."
            )

        return batch

    @staticmethod
    def extract_valid_predictions(
        logits: torch.Tensor,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
    ):
        """
        Remove padded positions before calculating
        training losses or evaluation metrics.
        """

        if logits.ndim == 3 and logits.shape[-1] == 1:

            logits = logits.squeeze(-1)

        if logits.ndim != 2:

            raise ValueError(
                "Expected hourly prediction logits."
            )

        if logits.shape != labels.shape:

            raise ValueError(
                "Prediction and target shapes differ."
            )

        if labels.shape != valid_mask.shape:

            raise ValueError(
                "Target and validity mask shapes differ."
            )

        if valid_mask.dtype != torch.bool:

            raise TypeError(
                "Validity mask must be boolean."
            )

        if not (
            logits.device
            == labels.device
            == valid_mask.device
        ):

            raise ValueError(
                "All tensors must use the same device."
            )

        if not valid_mask.any().item():

            raise ValueError(
                "No valid observation positions."
            )

        valid_logits = logits[valid_mask]

        valid_labels = labels[valid_mask]

        if not torch.isfinite(
            valid_logits
        ).all().item():

            raise ValueError(
                "Invalid prediction values."
            )

        if not (
            (valid_labels == 0)
            | (valid_labels == 1)
        ).all().item():

            raise ValueError(
                "Invalid target labels."
            )

        return valid_logits, valid_labels

    def get_pipeline_summary(self) -> dict:
        """
        Return unified preprocessing information.
        """

        return {
            "version": self.VERSION,

            "clinical_pipeline": (
                self.clinical_pipeline.get_pipeline_summary()
            ),

            "image_size": self.image_size,

            "image_channels": 3,

            "image_shape": self.get_image_shape(),

            "clinical_dimension": (
                self.get_clinical_dimension()
            ),

            "supported_modes": [
                "clinical",
                "imaging",
            ],

            "is_fitted": self.is_fitted,
        }

    def save(
        self,
        directory: Union[str, Path],
    ):
        """
        Save unified preprocessing configuration
        and fitted clinical statistics.
        """

        if not self.is_fitted:

            raise RuntimeError(
                "Cannot save an unfitted clinical pipeline."
            )

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        configuration = {
            "version": self.VERSION,
            "image_size": self.image_size,
        }

        config_path = (
            directory
            / "unified_pipeline_config.json"
        )

        self.clinical_pipeline.save(
            directory / "clinical"
        )

        with config_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                configuration,
                file,
                indent=4,
            )

    @classmethod
    def load(
        cls,
        directory: Union[str, Path],
    ):
        """
        Restore the complete preprocessing pipeline.
        """

        directory = Path(directory)

        config_path = (
            directory
            / "unified_pipeline_config.json"
        )

        if not config_path.is_file():

            raise FileNotFoundError(
                f"Missing pipeline configuration: "
                f"{config_path}"
            )

        with config_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            configuration = json.load(file)

        if configuration["version"] != cls.VERSION:

            raise ValueError(
                "Unsupported unified pipeline version."
            )

        clinical = ClinicalPreprocessingPipeline.load(
            directory / "clinical"
        )

        instance = cls(
            feature_names=clinical.feature_names,

            image_size=configuration["image_size"],

            rolling_window=clinical.rolling_window,

            forward_fill_limit=(
                clinical.forward_fill_limit
            ),

            include_mask=clinical.include_mask,

            use_feature_engineering=(
                clinical.use_feature_engineering
            ),
        )

        instance.clinical_pipeline = clinical

        return instance


def build_unified_pipeline(
    feature_names: Sequence[str],
    image_size: int = 224,
    rolling_window: int = 6,
    forward_fill_limit: int = 6,
    include_mask: bool = True,
    use_feature_engineering: bool = True,
) -> UnifiedPreprocessingPipeline:
    """
    Factory function for unified preprocessing.
    """

    return UnifiedPreprocessingPipeline(
        feature_names=feature_names,
        image_size=image_size,
        rolling_window=rolling_window,
        forward_fill_limit=forward_fill_limit,
        include_mask=include_mask,
        use_feature_engineering=use_feature_engineering,
    )