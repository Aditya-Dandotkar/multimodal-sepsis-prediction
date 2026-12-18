"""
Feature-level fusion for multimodal sepsis prediction.

Supports:
    - Image and clinical feature concatenation
    - Independent modality normalization
    - Trainable feature projection
    - Configurable embedding dimensions
    - Patient and encounter identifier checks
    - Temporal alignment checks
    - Model configuration restoration

Actual multimodal evaluation requires verified,
patient-linked clinical and imaging observations.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

import torch

from torch import nn


@dataclass(frozen=True)
class LinkageRecord:
    """
    Metadata for one linked multimodal observation.

    Timestamps must use the same timezone convention.

    This record must be constructed from an authorized,
    verified patient-linkage pipeline.
    """

    clinical_patient_id: str

    image_patient_id: str

    clinical_encounter_id: str

    image_encounter_id: str

    image_available_time: datetime

    clinical_cutoff_time: datetime

    prediction_time: datetime

    clinical_source: str

    image_source: str

    linkage_namespace: str


class FeatureFusion(nn.Module):
    """
    Feature-level fusion of imaging and ICU embeddings.

    Default image input:
        (batch_size, 256)

    Default clinical input:
        (batch_size, 256)

    Concatenated representation:
        (batch_size, 512)

    Final fused representation:
        (batch_size, 128)
    """

    def __init__(
        self,
        image_dim: int = 256,
        clinical_dim: int = 256,
        hidden_dim: int = 256,
        fusion_dim: int = 128,
        dropout: float = 0.3,
    ):

        super().__init__()

        dimensions = {
            "image_dim": image_dim,
            "clinical_dim": clinical_dim,
            "hidden_dim": hidden_dim,
            "fusion_dim": fusion_dim,
        }

        for name, value in dimensions.items():

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 2
            ):

                raise ValueError(
                    f"{name} must be an integer "
                    "of at least 2."
                )

        if not 0.0 <= dropout < 1.0:

            raise ValueError(
                "Dropout must be between 0 and 1."
            )

        self.image_dim = image_dim

        self.clinical_dim = clinical_dim

        self.hidden_dim = hidden_dim

        self.fusion_dim = fusion_dim

        self.dropout_rate = dropout

        self.combined_dim = (
            self.image_dim
            + self.clinical_dim
        )

        # Normalize each modality independently.
        self.image_normalization = nn.LayerNorm(
            self.image_dim
        )

        self.clinical_normalization = nn.LayerNorm(
            self.clinical_dim
        )

        # Learn interactions between image and
        # clinical embedding representations.
        self.fusion_network = nn.Sequential(

            nn.Linear(
                self.combined_dim,
                self.hidden_dim,
            ),

            nn.LayerNorm(
                self.hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(
                p=self.dropout_rate
            ),

            nn.Linear(
                self.hidden_dim,
                self.fusion_dim,
            ),

            nn.LayerNorm(
                self.fusion_dim
            ),

            nn.GELU(),

            nn.Dropout(
                p=self.dropout_rate
            ),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """
        Initialize trainable fusion parameters.
        """

        for module in self.modules():

            if isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:

                    nn.init.zeros_(
                        module.bias
                    )

            elif isinstance(module, nn.LayerNorm):

                nn.init.ones_(
                    module.weight
                )

                nn.init.zeros_(
                    module.bias
                )

    @staticmethod
    def validate_linkage(
        records: Sequence[LinkageRecord],
        batch_size: int,
    ):
        """
        Validate supplied patient-linkage metadata.

        These checks verify consistency of supplied
        metadata. They cannot establish its authenticity
        independently of the upstream dataset loader.
        """

        if records is None:

            raise ValueError(
                "Verified patient linkage is required."
            )

        if len(records) != batch_size:

            raise ValueError(
                "Linkage record count must match "
                "the embedding batch size."
            )

        for index, record in enumerate(records):

            if not isinstance(
                record,
                LinkageRecord,
            ):

                raise TypeError(
                    f"Invalid linkage record at index {index}."
                )

            identifiers = (
                record.clinical_patient_id,
                record.image_patient_id,
                record.clinical_encounter_id,
                record.image_encounter_id,
                record.clinical_source,
                record.image_source,
                record.linkage_namespace,
            )

            if any(
                not isinstance(value, str)
                or not value.strip()
                for value in identifiers
            ):

                raise ValueError(
                    f"Missing linkage information "
                    f"at index {index}."
                )

            if (
                record.clinical_patient_id
                != record.image_patient_id
            ):

                raise ValueError(
                    f"Patient mismatch at index {index}."
                )

            if (
                record.clinical_encounter_id
                != record.image_encounter_id
            ):

                raise ValueError(
                    f"Encounter mismatch at index {index}."
                )

            timestamps = (
                record.image_available_time,
                record.clinical_cutoff_time,
                record.prediction_time,
            )

            if not all(
                isinstance(value, datetime)
                for value in timestamps
            ):

                raise TypeError(
                    f"Invalid timestamps at index {index}."
                )

            timezone_flags = {
                value.utcoffset() is not None
                for value in timestamps
            }

            if len(timezone_flags) != 1:

                raise ValueError(
                    f"Inconsistent timestamp conventions "
                    f"at index {index}."
                )

            if (
                record.image_available_time
                > record.prediction_time
            ):

                raise ValueError(
                    f"Future image information "
                    f"detected at index {index}."
                )

            if (
                record.clinical_cutoff_time
                > record.prediction_time
            ):

                raise ValueError(
                    f"Future clinical information "
                    f"detected at index {index}."
                )

            clinical_source = (
                record.clinical_source
                .lower()
                .replace("-", "")
                .replace("_", "")
                .replace(" ", "")
            )

            image_source = (
                record.image_source
                .lower()
                .replace("-", "")
                .replace("_", "")
                .replace(" ", "")
            )

            if (
                "physionet2019" in clinical_source
                and "nih" in image_source
            ):

                raise ValueError(
                    "PhysioNet 2019 ICU records and "
                    "NIH chest X-rays do not provide "
                    "verified patient linkage."
                )

    def validate_features(
        self,
        image_features: torch.Tensor,
        clinical_features: torch.Tensor,
    ):
        """
        Validate embedding tensors.
        """

        if not isinstance(
            image_features,
            torch.Tensor,
        ):

            raise TypeError(
                "Image features must be a PyTorch tensor."
            )

        if not isinstance(
            clinical_features,
            torch.Tensor,
        ):

            raise TypeError(
                "Clinical features must be a PyTorch tensor."
            )

        if image_features.ndim != 2:

            raise ValueError(
                "Image features must have shape "
                "(batch_size, image_dim)."
            )

        if clinical_features.ndim != 2:

            raise ValueError(
                "Clinical features must have shape "
                "(batch_size, clinical_dim)."
            )

        if image_features.shape[0] == 0:

            raise ValueError(
                "Image batch cannot be empty."
            )

        if clinical_features.shape[0] == 0:

            raise ValueError(
                "Clinical batch cannot be empty."
            )

        if (
            image_features.shape[0]
            != clinical_features.shape[0]
        ):

            raise ValueError(
                "Image and clinical batch sizes differ."
            )

        if image_features.shape[1] != self.image_dim:

            raise ValueError(
                f"Expected {self.image_dim} image features, "
                f"received {image_features.shape[1]}."
            )

        if (
            clinical_features.shape[1]
            != self.clinical_dim
        ):

            raise ValueError(
                f"Expected {self.clinical_dim} clinical "
                f"features, received "
                f"{clinical_features.shape[1]}."
            )

        if (
            image_features.device
            != clinical_features.device
        ):

            raise ValueError(
                "Both modalities must use the same device."
            )

        if (
            image_features.dtype
            != clinical_features.dtype
        ):

            raise TypeError(
                "Both modalities must use the same dtype."
            )

        if not image_features.is_floating_point():

            raise TypeError(
                "Image embeddings must be floating point."
            )

        if not clinical_features.is_floating_point():

            raise TypeError(
                "Clinical embeddings must be floating point."
            )

        # Meta tensors contain shape information only.
        # Numerical validation applies to real tensors.
        if not image_features.is_meta:

            if not torch.isfinite(
                image_features
            ).all().item():

                raise ValueError(
                    "Invalid image feature values."
                )

            if not torch.isfinite(
                clinical_features
            ).all().item():

                raise ValueError(
                    "Invalid clinical feature values."
                )

    def _concatenate_features(
        self,
        image_features: torch.Tensor,
        clinical_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Normalize and concatenate validated features.

        Output:
            (batch_size, combined_dim)
        """

        normalized_image = (
            self.image_normalization(
                image_features
            )
        )

        normalized_clinical = (
            self.clinical_normalization(
                clinical_features
            )
        )

        combined = torch.cat(
            [
                normalized_image,
                normalized_clinical,
            ],
            dim=1,
        )

        if combined.shape[1] != self.combined_dim:

            raise RuntimeError(
                "Unexpected concatenated feature dimension."
            )

        return combined

    def forward(
        self,
        image_features: torch.Tensor,
        clinical_features: torch.Tensor,
        linkage: Sequence[LinkageRecord],
    ) -> torch.Tensor:
        """
        Fuse verified patient-linked embeddings.

        Inputs:
            Image features: (B, image_dim)
            Clinical features: (B, clinical_dim)
            Linkage: one verified record per patient

        Output:
            (B, fusion_dim)
        """

        self.validate_features(
            image_features,
            clinical_features,
        )

        self.validate_linkage(
            linkage,
            image_features.shape[0],
        )

        combined = self._concatenate_features(
            image_features,
            clinical_features,
        )

        fused = self.fusion_network(
            combined
        )

        if fused.shape[1] != self.fusion_dim:

            raise RuntimeError(
                "Unexpected fusion output dimension."
            )

        if not fused.is_meta:

            if not torch.isfinite(
                fused
            ).all().item():

                raise RuntimeError(
                    "Invalid fused embeddings generated."
                )

        return fused

    def inspect_architecture(
        self,
        batch_size: int = 1,
    ) -> dict:
        """
        Verify architecture using metadata-only tensors.

        No patient measurements, artificial patient
        records or prediction scores are generated.
        """

        from copy import deepcopy

        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):

            raise ValueError(
                "Batch size must be a positive integer."
            )

        metadata_model = deepcopy(
            self
        ).to("meta")

        metadata_model.eval()

        image_metadata = torch.empty(
            batch_size,
            self.image_dim,
            device="meta",
        )

        clinical_metadata = torch.empty(
            batch_size,
            self.clinical_dim,
            device="meta",
        )

        metadata_model.validate_features(
            image_metadata,
            clinical_metadata,
        )

        combined = (
            metadata_model._concatenate_features(
                image_metadata,
                clinical_metadata,
            )
        )

        output = metadata_model.fusion_network(
            combined
        )

        return {
            "image_shape": tuple(
                image_metadata.shape
            ),

            "clinical_shape": tuple(
                clinical_metadata.shape
            ),

            "combined_shape": tuple(
                combined.shape
            ),

            "fusion_shape": tuple(
                output.shape
            ),

            "metadata_only": True,
        }

    def get_output_dimension(self) -> int:
        """
        Return the final fused feature dimension.
        """

        return self.fusion_dim

    def get_combined_dimension(self) -> int:
        """
        Return feature concatenation dimension.
        """

        return self.combined_dim

    def get_trainable_parameters(self):
        """
        Return trainable fusion parameters.
        """

        return [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad
        ]

    def get_model_config(self) -> dict:
        """
        Return architecture configuration.
        """

        return {
            "image_dim": self.image_dim,

            "clinical_dim": self.clinical_dim,

            "hidden_dim": self.hidden_dim,

            "fusion_dim": self.fusion_dim,

            "dropout": self.dropout_rate,
        }

    def parameter_summary(self) -> dict:
        """
        Return parameter and dimension information.
        """

        total = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        return {
            "total_parameters": total,

            "trainable_parameters": trainable,

            "frozen_parameters": total - trainable,

            "image_dimension": self.image_dim,

            "clinical_dimension": self.clinical_dim,

            "combined_dimension": self.combined_dim,

            "hidden_dimension": self.hidden_dim,

            "fusion_dimension": self.fusion_dim,

            "fusion_method": "concatenation",
        }


def build_feature_fusion(
    image_dim: int = 256,
    clinical_dim: int = 256,
    hidden_dim: int = 256,
    fusion_dim: int = 128,
    dropout: float = 0.3,
) -> FeatureFusion:
    """
    Factory function for feature-level fusion.
    """

    return FeatureFusion(
        image_dim=image_dim,

        clinical_dim=clinical_dim,

        hidden_dim=hidden_dim,

        fusion_dim=fusion_dim,

        dropout=dropout,
    )