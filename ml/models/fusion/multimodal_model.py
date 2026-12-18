"""
Complete multimodal neural network for sepsis prediction.

Architecture:
    DenseNet121 Image Encoder
    + Unidirectional LSTM Clinical Encoder
    + Feature-Level Fusion
    + Binary Classification Head

Actual multimodal training and evaluation require
verified patient-linked clinical and imaging data.
"""

from copy import deepcopy
from pathlib import Path
from typing import Sequence, Union

import torch

from torch import nn

from ml.models.imaging.image_encoder import (
    build_image_encoder,
)

from ml.models.icu.icu_encoder import (
    build_icu_encoder,
)

from ml.models.fusion.feature_fusion import (
    LinkageRecord,
    build_feature_fusion,
)


class MultimodalSepsisModel(nn.Module):
    """
    Multimodal sepsis prediction architecture.

    Image input:
        (batch_size, 3, 224, 224)

    Clinical input:
        (batch_size, sequence_length, clinical_input_dim)

    Sequence lengths:
        (batch_size,)

    Output:
        (batch_size,)
    """

    def __init__(
        self,
        clinical_input_dim: int = 116,
        clinical_hidden_dim: int = 128,
        clinical_layers: int = 2,
        image_embedding_dim: int = 256,
        clinical_embedding_dim: int = 256,
        fusion_hidden_dim: int = 256,
        fusion_dim: int = 128,
        classifier_dim: int = 64,
        dropout: float = 0.3,
        pretrained_image: bool = True,
        freeze_image_backbone: bool = True,
        freeze_clinical_backbone: bool = False,
        linked_data_enabled: bool = False,
    ):

        super().__init__()

        dimensions = {
            "clinical_input_dim": clinical_input_dim,
            "clinical_hidden_dim": clinical_hidden_dim,
            "clinical_layers": clinical_layers,
            "image_embedding_dim": image_embedding_dim,
            "clinical_embedding_dim": clinical_embedding_dim,
            "fusion_hidden_dim": fusion_hidden_dim,
            "fusion_dim": fusion_dim,
            "classifier_dim": classifier_dim,
        }

        for name, value in dimensions.items():

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):

                raise ValueError(
                    f"{name} must be a positive integer."
                )

        if not 0.0 <= dropout < 1.0:

            raise ValueError(
                "Dropout must be between 0 and 1."
            )

        if not isinstance(linked_data_enabled, bool):

            raise TypeError(
                "linked_data_enabled must be boolean."
            )

        self.clinical_input_dim = clinical_input_dim

        self.clinical_hidden_dim = clinical_hidden_dim

        self.clinical_layers = clinical_layers

        self.image_embedding_dim = image_embedding_dim

        self.clinical_embedding_dim = clinical_embedding_dim

        self.fusion_hidden_dim = fusion_hidden_dim

        self.fusion_dim = fusion_dim

        self.classifier_dim = classifier_dim

        self.dropout_rate = dropout

        self.pretrained_image = pretrained_image

        self.linked_data_enabled = linked_data_enabled

        # Image feature extraction network.
        self.image_encoder = build_image_encoder(
            embedding_dim=image_embedding_dim,

            hidden_dim=512,

            dropout=dropout,

            pretrained=pretrained_image,

            freeze_backbone=freeze_image_backbone,
        )

        # Clinical temporal feature extraction network.
        self.clinical_encoder = build_icu_encoder(
            input_dim=clinical_input_dim,

            hidden_dim=clinical_hidden_dim,

            num_layers=clinical_layers,

            embedding_dim=clinical_embedding_dim,

            dropout=dropout,

            freeze_backbone=freeze_clinical_backbone,
        )

        # Feature-level fusion network.
        self.fusion = build_feature_fusion(
            image_dim=image_embedding_dim,

            clinical_dim=clinical_embedding_dim,

            hidden_dim=fusion_hidden_dim,

            fusion_dim=fusion_dim,

            dropout=dropout,
        )

        # Final binary classification network.
        self.classifier = nn.Sequential(

            nn.Linear(
                fusion_dim,
                classifier_dim,
            ),

            nn.LayerNorm(
                classifier_dim
            ),

            nn.GELU(),

            nn.Dropout(
                p=dropout
            ),

            nn.Linear(
                classifier_dim,
                1,
            ),
        )

        self._initialize_classifier()

    def _initialize_classifier(self):
        """
        Initialize the final classification head.
        """

        for module in self.classifier.modules():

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

    def _require_linked_data(self):
        """
        Prevent accidental fusion of unrelated datasets.
        """

        if not self.linked_data_enabled:

            raise RuntimeError(
                "Multimodal processing is disabled. "
                "Verified patient-linked clinical and "
                "imaging observations are required."
            )

    def encode_image(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Independently extract image embeddings.

        Output:
            (batch_size, image_embedding_dim)
        """

        embeddings = self.image_encoder(
            images
        )

        if embeddings.ndim != 2:

            raise RuntimeError(
                "Invalid image embedding dimensions."
            )

        if embeddings.shape[1] != (
            self.image_embedding_dim
        ):

            raise RuntimeError(
                "Unexpected image embedding size."
            )

        return embeddings

    def encode_clinical(
        self,
        clinical_features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Independently extract clinical embeddings.

        Output:
            (batch_size, clinical_embedding_dim)
        """

        embeddings = self.clinical_encoder(
            clinical_features,
            lengths,
        )

        if embeddings.ndim != 2:

            raise RuntimeError(
                "Invalid clinical embedding dimensions."
            )

        if embeddings.shape[1] != (
            self.clinical_embedding_dim
        ):

            raise RuntimeError(
                "Unexpected clinical embedding size."
            )

        return embeddings

    def validate_multimodal_input(
        self,
        images: torch.Tensor,
        clinical_features: torch.Tensor,
        lengths: torch.Tensor,
        linkage: Sequence[LinkageRecord],
    ):
        """
        Validate multimodal tensor structure and
        supplied patient linkage information.
        """

        self._require_linked_data()

        if not isinstance(images, torch.Tensor):

            raise TypeError(
                "Images must be a PyTorch tensor."
            )

        if not isinstance(
            clinical_features,
            torch.Tensor,
        ):

            raise TypeError(
                "Clinical features must be a tensor."
            )

        if not isinstance(lengths, torch.Tensor):

            raise TypeError(
                "Sequence lengths must be a tensor."
            )

        if images.ndim != 4:

            raise ValueError(
                "Expected image shape "
                "(batch, channels, height, width)."
            )

        if images.shape[1] != 3:

            raise ValueError(
                "Expected three image channels."
            )

        if clinical_features.ndim != 3:

            raise ValueError(
                "Expected clinical shape "
                "(batch, sequence, features)."
            )

        if clinical_features.shape[2] != (
            self.clinical_input_dim
        ):

            raise ValueError(
                "Clinical feature dimension mismatch."
            )

        if lengths.ndim != 1:

            raise ValueError(
                "Sequence lengths must be one-dimensional."
            )

        batch_size = images.shape[0]

        if batch_size == 0:

            raise ValueError(
                "Multimodal batch cannot be empty."
            )

        if (
            batch_size != clinical_features.shape[0]
            or batch_size != lengths.shape[0]
        ):

            raise ValueError(
                "Multimodal batch sizes differ."
            )

        if images.device != clinical_features.device:

            raise ValueError(
                "Both modalities must use the same device."
            )

        if images.dtype != clinical_features.dtype:

            raise TypeError(
                "Both modalities must use the same dtype."
            )

        self.fusion.validate_linkage(
            linkage,
            batch_size,
        )

    def extract_fused_features(
        self,
        images: torch.Tensor,
        clinical_features: torch.Tensor,
        lengths: torch.Tensor,
        linkage: Sequence[LinkageRecord],
    ) -> torch.Tensor:
        """
        Generate the fused multimodal representation.

        This requires verified patient-linked observations.

        Output:
            (batch_size, fusion_dim)
        """

        self.validate_multimodal_input(
            images,
            clinical_features,
            lengths,
            linkage,
        )

        image_embeddings = self.encode_image(
            images
        )

        clinical_embeddings = self.encode_clinical(
            clinical_features,
            lengths,
        )

        fused_features = self.fusion(
            image_features=image_embeddings,

            clinical_features=clinical_embeddings,

            linkage=linkage,
        )

        if fused_features.shape[1] != self.fusion_dim:

            raise RuntimeError(
                "Unexpected fused feature dimension."
            )

        return fused_features

    def forward(
        self,
        images: torch.Tensor,
        clinical_features: torch.Tensor,
        lengths: torch.Tensor,
        linkage: Sequence[LinkageRecord],
    ) -> torch.Tensor:
        """
        Generate raw multimodal classification logits.

        For training, use BCEWithLogitsLoss.

        Output:
            (batch_size,)
        """

        fused_features = self.extract_fused_features(
            images,
            clinical_features,
            lengths,
            linkage,
        )

        logits = self.classifier(
            fused_features
        ).squeeze(-1)

        if not torch.isfinite(logits).all().item():

            raise RuntimeError(
                "Invalid multimodal logits generated."
            )

        return logits

    @torch.inference_mode()
    def predict_proba(
        self,
        images: torch.Tensor,
        clinical_features: torch.Tensor,
        lengths: torch.Tensor,
        linkage: Sequence[LinkageRecord],
    ) -> torch.Tensor:
        """
        Convert multimodal logits into sigmoid scores.

        Scores require trained weights, independent
        evaluation and calibration before interpretation
        as clinical risk probabilities.
        """

        previous_mode = self.training

        self.eval()

        try:

            logits = self.forward(
                images,
                clinical_features,
                lengths,
                linkage,
            )

            probabilities = torch.sigmoid(
                logits
            )

            return probabilities

        finally:

            self.train(previous_mode)

    def freeze_image_backbone(self):
        """
        Freeze DenseNet121 feature extraction layers.
        """

        self.image_encoder.freeze_backbone()

    def unfreeze_image_backbone(self):
        """
        Enable full imaging backbone fine-tuning.
        """

        self.image_encoder.unfreeze_backbone()

    def unfreeze_last_image_block(self):
        """
        Fine-tune the last DenseNet121 block.
        """

        self.image_encoder.unfreeze_last_block()

    def freeze_clinical_backbone(self):
        """
        Freeze the LSTM feature extraction layers.
        """

        self.clinical_encoder.freeze_backbone()

    def unfreeze_clinical_backbone(self):
        """
        Enable clinical backbone training.
        """

        self.clinical_encoder.unfreeze_backbone()

    def get_gradcam_target_layer(self):
        """
        Return the imaging Grad-CAM target layer.
        """

        return (
            self.image_encoder.get_gradcam_target_layer()
        )

    def get_trainable_parameters(self):
        """
        Return parameters available for optimization.
        """

        return [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad
        ]

    def load_image_encoder_weights(
        self,
        checkpoint_path: Union[str, Path],
        allow_development: bool = False,
    ):
        """
        Load image encoder weights from a trusted
        File 05 imaging classifier checkpoint.

        The 14-class imaging head is excluded.
        """

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():

            raise FileNotFoundError(
                f"Imaging checkpoint missing: "
                f"{checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint.get("architecture") != (
            "DenseNet121ImageEncoder"
        ):

            raise ValueError(
                "Unsupported imaging checkpoint."
            )

        if (
            checkpoint.get("development_run", False)
            and not allow_development
        ):

            raise ValueError(
                "Development checkpoint rejected."
            )

        state_dict = checkpoint["model_state_dict"]

        encoder_weights = {
            name.removeprefix("encoder."): value
            for name, value in state_dict.items()
            if name.startswith("encoder.")
        }

        if not encoder_weights:

            raise ValueError(
                "Image encoder weights missing."
            )

        self.image_encoder.load_state_dict(
            encoder_weights,
            strict=True,
        )

        return {
            "epoch": checkpoint.get("epoch"),

            "architecture": checkpoint.get(
                "architecture"
            ),

            "loaded_tensors": len(encoder_weights),
        }

    def load_clinical_encoder_weights(
        self,
        checkpoint_path: Union[str, Path],
        allow_development: bool = False,
    ):
        """
        Load clinical encoder weights from a trusted
        File 13 clinical classifier checkpoint.

        The hourly classification head is excluded.
        """

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():

            raise FileNotFoundError(
                f"Clinical checkpoint missing: "
                f"{checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint.get("architecture") != (
            "ClinicalSepsisModel"
        ):

            raise ValueError(
                "Unsupported clinical checkpoint."
            )

        if (
            checkpoint.get("development_run", False)
            and not allow_development
        ):

            raise ValueError(
                "Development checkpoint rejected."
            )

        if checkpoint.get("input_dim") != (
            self.clinical_input_dim
        ):

            raise ValueError(
                "Clinical checkpoint input dimension mismatch."
            )

        state_dict = checkpoint["model_state_dict"]

        encoder_weights = {
            name.removeprefix("encoder."): value
            for name, value in state_dict.items()
            if name.startswith("encoder.")
        }

        if not encoder_weights:

            raise ValueError(
                "Clinical encoder weights missing."
            )

        self.clinical_encoder.load_state_dict(
            encoder_weights,
            strict=True,
        )

        return {
            "epoch": checkpoint.get("epoch"),

            "architecture": checkpoint.get(
                "architecture"
            ),

            "loaded_tensors": len(encoder_weights),
        }

    def inspect_architecture(
        self,
        batch_size: int = 1,
    ) -> dict:
        """
        Verify model interfaces using metadata-only tensors.

        No patient observations or prediction values
        are generated during this structural inspection.
        """

        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):

            raise ValueError(
                "Batch size must be a positive integer."
            )

        if (
            self.image_encoder.get_output_dimension()
            != self.fusion.image_dim
        ):

            raise RuntimeError(
                "Image encoder and fusion incompatibility."
            )

        if (
            self.clinical_encoder.get_output_dimension()
            != self.fusion.clinical_dim
        ):

            raise RuntimeError(
                "Clinical encoder and fusion incompatibility."
            )

        fusion_report = self.fusion.inspect_architecture(
            batch_size=batch_size
        )

        classifier = deepcopy(
            self.classifier
        ).to("meta")

        classifier.eval()

        metadata_input = torch.empty(
            batch_size,
            self.fusion_dim,
            device="meta",
        )

        metadata_output = classifier(
            metadata_input
        ).squeeze(-1)

        return {
            "image_embedding": (
                batch_size,
                self.image_embedding_dim,
            ),

            "clinical_embedding": (
                batch_size,
                self.clinical_embedding_dim,
            ),

            "concatenated_shape": (
                fusion_report["combined_shape"]
            ),

            "fusion_shape": (
                fusion_report["fusion_shape"]
            ),

            "classifier_output": tuple(
                metadata_output.shape
            ),

            "metadata_only": True,

            "linked_data_enabled": (
                self.linked_data_enabled
            ),
        }

    def get_model_config(self) -> dict:
        """
        Return model configuration for checkpoint restoration.

        Pretrained downloads and linked-data execution are
        disabled when reconstructing the model.
        """

        return {
            "clinical_input_dim": self.clinical_input_dim,

            "clinical_hidden_dim": self.clinical_hidden_dim,

            "clinical_layers": self.clinical_layers,

            "image_embedding_dim": self.image_embedding_dim,

            "clinical_embedding_dim": (
                self.clinical_embedding_dim
            ),

            "fusion_hidden_dim": self.fusion_hidden_dim,

            "fusion_dim": self.fusion_dim,

            "classifier_dim": self.classifier_dim,

            "dropout": self.dropout_rate,

            "pretrained_image": False,

            "freeze_image_backbone": (
                self.image_encoder.backbone_frozen
            ),

            "freeze_clinical_backbone": (
                self.clinical_encoder.backbone_frozen
            ),

            "linked_data_enabled": False,
        }

    def parameter_summary(self) -> dict:
        """
        Return parameter counts for the complete model.
        """

        def count_parameters(module):

            return sum(
                parameter.numel()
                for parameter in module.parameters()
            )

        total = count_parameters(self)

        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        return {
            "image_encoder_parameters": (
                count_parameters(self.image_encoder)
            ),

            "clinical_encoder_parameters": (
                count_parameters(self.clinical_encoder)
            ),

            "fusion_parameters": (
                count_parameters(self.fusion)
            ),

            "classifier_parameters": (
                count_parameters(self.classifier)
            ),

            "total_parameters": total,

            "trainable_parameters": trainable,

            "frozen_parameters": total - trainable,

            "image_embedding_dimension": (
                self.image_embedding_dim
            ),

            "clinical_embedding_dimension": (
                self.clinical_embedding_dim
            ),

            "fusion_dimension": self.fusion_dim,

            "output_dimension": 1,

            "linked_data_enabled": (
                self.linked_data_enabled
            ),
        }


def build_multimodal_model(
    clinical_input_dim: int = 116,
    clinical_hidden_dim: int = 128,
    clinical_layers: int = 2,
    image_embedding_dim: int = 256,
    clinical_embedding_dim: int = 256,
    fusion_hidden_dim: int = 256,
    fusion_dim: int = 128,
    classifier_dim: int = 64,
    dropout: float = 0.3,
    pretrained_image: bool = True,
    freeze_image_backbone: bool = True,
    freeze_clinical_backbone: bool = False,
    linked_data_enabled: bool = False,
) -> MultimodalSepsisModel:
    """
    Factory function for the multimodal architecture.
    """

    return MultimodalSepsisModel(
        clinical_input_dim=clinical_input_dim,

        clinical_hidden_dim=clinical_hidden_dim,

        clinical_layers=clinical_layers,

        image_embedding_dim=image_embedding_dim,

        clinical_embedding_dim=clinical_embedding_dim,

        fusion_hidden_dim=fusion_hidden_dim,

        fusion_dim=fusion_dim,

        classifier_dim=classifier_dim,

        dropout=dropout,

        pretrained_image=pretrained_image,

        freeze_image_backbone=freeze_image_backbone,

        freeze_clinical_backbone=(
            freeze_clinical_backbone
        ),

        linked_data_enabled=linked_data_enabled,
    )