"""
Image feature encoder for multimodal deep learning.

Uses the DenseNet121 backbone implemented in cnn_model.py
to generate compact image embeddings for feature-level fusion.

Supports:
    - Pretrained feature extraction
    - Existing CNN backbone reuse
    - Configurable embedding dimensions
    - Projection layers
    - Layer normalization
    - Backbone freezing
    - Fine-tuning
    - Grad-CAM integration
"""

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from ml.models.imaging.cnn_model import (
    ChestXrayCNN,
    build_cnn_model,
)


class ImageEncoder(nn.Module):
    """
    DenseNet121-based image feature encoder.

    Input:
        (batch_size, 3, 224, 224)

    Output:
        (batch_size, embedding_dim)
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.3,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        cnn_model: Optional[ChestXrayCNN] = None,
    ):
        super().__init__()

        if (
            not isinstance(embedding_dim, int)
            or embedding_dim < 2
        ):
            raise ValueError(
                "embedding_dim must be an integer of at least 2."
            )

        if (
            not isinstance(hidden_dim, int)
            or hidden_dim < 2
        ):
            raise ValueError(
                "hidden_dim must be an integer of at least 2."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "Dropout must be between 0 and 1."
            )

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout

        # Reuse an existing CNN or create a new backbone.
        if cnn_model is None:

            cnn_model = build_cnn_model(
                num_classes=14,
                pretrained=pretrained,
                freeze_backbone=freeze_backbone,
            )

        if not isinstance(cnn_model, ChestXrayCNN):
            raise TypeError(
                "cnn_model must be a ChestXrayCNN instance."
            )

        # Only retain feature extraction layers.
        # The disease classification head is excluded.
        self.features = cnn_model.features

        self.global_pool = cnn_model.global_pool

        self.feature_dim = cnn_model.feature_dim

        self.backbone_frozen = False
        self._last_block_only = False

        # Project 1024 CNN features into a compact embedding.
        self.projection = nn.Sequential(
            nn.Linear(
                self.feature_dim,
                self.hidden_dim,
            ),

            nn.LayerNorm(self.hidden_dim),

            nn.GELU(),

            nn.Dropout(p=dropout),

            nn.Linear(
                self.hidden_dim,
                self.embedding_dim,
            ),

            nn.LayerNorm(self.embedding_dim),
        )

        self._initialize_projection()

        if freeze_backbone:
            self.freeze_backbone()
        else:
            self.unfreeze_backbone()

    def _initialize_projection(self):
        """
        Initialize projection layer parameters.
        """

        for module in self.projection.modules():

            if isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:

                    nn.init.zeros_(
                        module.bias
                    )

            elif isinstance(module, nn.LayerNorm):

                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def freeze_backbone(self):
        """
        Freeze all convolutional feature extraction layers.
        """

        for parameter in self.features.parameters():
            parameter.requires_grad = False

        self.backbone_frozen = True
        self._last_block_only = False

        self.features.eval()

    def unfreeze_backbone(self):
        """
        Enable training across the entire backbone.
        """

        for parameter in self.features.parameters():
            parameter.requires_grad = True

        self.backbone_frozen = False
        self._last_block_only = False

        self.features.train(self.training)

    def unfreeze_last_block(self):
        """
        Enable fine-tuning of the final DenseNet block.
        """

        self.freeze_backbone()

        for parameter in (
            self.features.denseblock4.parameters()
        ):
            parameter.requires_grad = True

        for parameter in self.features.norm5.parameters():
            parameter.requires_grad = True

        self.backbone_frozen = False
        self._last_block_only = True

        self.features.denseblock4.train(self.training)
        self.features.norm5.train(self.training)

    def train(self, mode: bool = True):
        """
        Maintain frozen batch normalization statistics.
        """

        super().train(mode)

        if self.backbone_frozen:

            self.features.eval()

        elif self._last_block_only:

            self.features.eval()

            self.features.denseblock4.train(mode)

            self.features.norm5.train(mode)

        return self

    def extract_feature_maps(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract spatial feature maps from DenseNet121.

        Expected shape:
            (batch_size, 1024, 7, 7)
        """

        ChestXrayCNN.validate_input(images)

        feature_maps = self.features(images)

        feature_maps = F.relu(
            feature_maps,
            inplace=False,
        )

        return feature_maps

    def extract_backbone_features(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract the original 1024-dimensional
        DenseNet121 feature vectors.
        """

        feature_maps = self.extract_feature_maps(
            images
        )

        pooled = self.global_pool(
            feature_maps
        )

        features = torch.flatten(
            pooled,
            start_dim=1,
        )

        return features

    def project_features(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Project extracted CNN features into
        lower-dimensional image embeddings.
        """

        if not isinstance(features, torch.Tensor):
            raise TypeError(
                "Features must be a PyTorch tensor."
            )

        if features.ndim != 2:
            raise ValueError(
                "Expected a 2D feature tensor."
            )

        if features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} features, "
                f"received {features.shape[1]}."
            )

        if not features.is_floating_point():
            raise TypeError(
                "Features must be floating-point values."
            )

        if not torch.isfinite(features).all().item():
            raise ValueError(
                "Features contain NaN or infinite values."
            )

        embeddings = self.projection(features)

        return embeddings

    def forward(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate image embeddings.

        Returns:
            Tensor of shape
            (batch_size, embedding_dim)
        """

        features = self.extract_backbone_features(
            images
        )

        embeddings = self.project_features(
            features
        )

        if not torch.isfinite(embeddings).all().item():
            raise RuntimeError(
                "Generated embeddings contain invalid values."
            )

        return embeddings

    @torch.inference_mode()
    def encode(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate deterministic embeddings for inference.
        """

        previous_mode = self.training

        self.eval()

        try:

            embeddings = self.forward(images)

            return embeddings

        finally:

            self.train(previous_mode)

    def get_output_dimension(self) -> int:
        """
        Return the image embedding dimension.
        """

        return self.embedding_dim

    def get_gradcam_target_layer(self):
        """
        Return the final normalization layer
        for Grad-CAM integration.
        """

        return self.features.norm5

    def get_trainable_parameters(self):
        """
        Return parameters available for optimization.
        """

        return [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad
        ]

    def parameter_summary(self) -> dict:
        """
        Return encoder parameter information.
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
            "backbone_features": self.feature_dim,
            "hidden_dimension": self.hidden_dim,
            "embedding_dimension": self.embedding_dim,
        }


def build_image_encoder(
    embedding_dim: int = 256,
    hidden_dim: int = 512,
    dropout: float = 0.3,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    cnn_model: Optional[ChestXrayCNN] = None,
) -> ImageEncoder:
    """
    Factory function for creating the image encoder.

    Passing an existing CNN shares its backbone layers.
    """

    return ImageEncoder(
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        cnn_model=cnn_model,
    )