"""
DenseNet121-based chest X-ray classification model.

Supports:
    - Transfer learning
    - Multi-label classification
    - Feature extraction
    - Configurable backbone freezing
    - Grad-CAM integration
    - Future multimodal fusion
"""

import torch
from torch import nn
from torch.nn import functional as F

from torchvision.models import (
    DenseNet121_Weights,
    densenet121,
)


class ChestXrayCNN(nn.Module):
    """
    DenseNet121 model for chest X-ray analysis.
    """

    def __init__(
        self,
        num_classes: int = 14,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()

        if not isinstance(num_classes, int) or num_classes <= 0:
            raise ValueError(
                "num_classes must be a positive integer."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "Dropout must be between 0 and 1."
            )

        self.num_classes = num_classes
        self.pretrained = pretrained
        self.dropout_rate = dropout

        # Load DenseNet121
        weights = (
            DenseNet121_Weights.DEFAULT
            if pretrained
            else None
        )

        backbone = densenet121(weights=weights)

        # Extract convolutional layers
        self.features = backbone.features

        # DenseNet121 provides 1024 features
        self.feature_dim = backbone.classifier.in_features

        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Multi-label classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(
                self.feature_dim,
                self.num_classes,
            ),
        )

        self._initialize_classifier()

        self.backbone_frozen = False
        self._last_block_only = False

        if freeze_backbone:
            self.freeze_backbone()

    def _initialize_classifier(self):
        """
        Initialize the newly created classification layer.
        """

        for module in self.classifier.modules():

            if isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(module.weight)

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def freeze_backbone(self):
        """
        Freeze all DenseNet121 backbone parameters.

        Only the classifier remains trainable.
        """

        for parameter in self.features.parameters():
            parameter.requires_grad = False

        self.backbone_frozen = True
        self._last_block_only = False

        self.features.eval()

    def unfreeze_backbone(self):
        """
        Enable training for all backbone layers.
        """

        for parameter in self.features.parameters():
            parameter.requires_grad = True

        self.backbone_frozen = False
        self._last_block_only = False

        self.features.train(self.training)

    def unfreeze_last_block(self):
        """
        Fine-tune only the final dense block
        and its normalization layer.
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
        Preserve frozen batch normalization statistics.
        """

        super().train(mode)

        if self.backbone_frozen:
            self.features.eval()

        elif self._last_block_only:
            self.features.eval()

            self.features.denseblock4.train(mode)
            self.features.norm5.train(mode)

        return self

    @staticmethod
    def validate_input(x: torch.Tensor):
        """
        Validate the input image batch.
        """

        if not isinstance(x, torch.Tensor):
            raise TypeError(
                "Input must be a PyTorch tensor."
            )

        if x.ndim != 4:
            raise ValueError(
                "Expected input shape: "
                "(batch_size, channels, height, width)."
            )

        if x.shape[0] == 0:
            raise ValueError(
                "Input batch cannot be empty."
            )

        if x.shape[1] != 3:
            raise ValueError(
                "Expected three input channels."
            )

        if min(x.shape[2:]) < 32:
            raise ValueError(
                "Image dimensions must be at least 32x32."
            )

        if not x.is_floating_point():
            raise TypeError(
                "Input tensor must contain floating-point values."
            )

        if not torch.isfinite(x).all().item():
            raise ValueError(
                "Input contains NaN or infinite values."
            )

    def extract_feature_maps(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract spatial convolutional feature maps.

        Expected output for 224x224 images:
            (batch_size, 1024, 7, 7)
        """

        self.validate_input(x)

        feature_maps = self.features(x)

        feature_maps = F.relu(
            feature_maps,
            inplace=False,
        )

        return feature_maps

    def extract_features(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract image feature vectors.

        Returns:
            Tensor of shape (batch_size, 1024).

        These features can be passed to the
        multimodal fusion model.
        """

        feature_maps = self.extract_feature_maps(x)

        pooled_features = self.global_pool(
            feature_maps
        )

        features = torch.flatten(
            pooled_features,
            start_dim=1,
        )

        return features

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate raw classification logits.

        Use BCEWithLogitsLoss during training.
        """

        features = self.extract_features(x)

        logits = self.classifier(features)

        return logits

    @torch.inference_mode()
    def predict_proba(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate independent probabilities
        for all radiographic findings.
        """

        previous_mode = self.training

        self.eval()

        try:
            logits = self.forward(x)

            probabilities = torch.sigmoid(logits)

            return probabilities

        finally:
            self.train(previous_mode)

    def get_gradcam_target_layer(self):
        """
        Return the final normalization layer
        for Grad-CAM integration.

        Gradient tracking must be enabled when
        generating Grad-CAM explanations.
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
        Return total, trainable and frozen
        parameter counts.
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
            "feature_dimension": self.feature_dim,
            "output_classes": self.num_classes,
        }


def build_cnn_model(
    num_classes: int = 14,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout: float = 0.3,
) -> ChestXrayCNN:
    """
    Factory function for creating the CNN model.
    """

    return ChestXrayCNN(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout=dropout,
    )