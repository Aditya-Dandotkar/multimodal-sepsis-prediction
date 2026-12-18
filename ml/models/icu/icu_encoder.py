"""
ICU feature encoder for multimodal sepsis prediction.

Supports:
    - Unidirectional LSTM feature extraction
    - Variable-length clinical sequences
    - Hourly clinical embeddings
    - Latest-hour clinical embeddings
    - Configurable projection dimensions
    - Backbone freezing and fine-tuning
    - Existing ClinicalLSTM weight reuse
    - Future multimodal feature fusion
"""

from copy import deepcopy
from typing import Optional

import torch

from torch import nn

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)

from ml.models.icu.lstm_model import (
    ClinicalLSTM,
    build_lstm_model,
)


class ICUEncoder(nn.Module):
    """
    Extract clinical embeddings from ICU time-series data.

    Default input:
        (batch_size, sequence_length, 116)

    Hourly embeddings:
        (batch_size, sequence_length, 256)

    Latest embeddings:
        (batch_size, 256)
    """

    def __init__(
        self,
        input_dim: int = 116,
        hidden_dim: int = 128,
        num_layers: int = 2,
        embedding_dim: int = 256,
        dropout: float = 0.3,
        freeze_backbone: bool = False,
        lstm_model: Optional[ClinicalLSTM] = None,
    ):

        super().__init__()

        dimensions = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "embedding_dim": embedding_dim,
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

        if embedding_dim < 2:

            raise ValueError(
                "Embedding dimension must be at least 2."
            )

        if not 0.0 <= dropout < 1.0:

            raise ValueError(
                "Dropout must be between 0 and 1."
            )

        if lstm_model is None:

            lstm_model = build_lstm_model(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
            )

        if not isinstance(
            lstm_model,
            ClinicalLSTM,
        ):

            raise TypeError(
                "lstm_model must be a ClinicalLSTM instance."
            )

        if lstm_model.input_dim != input_dim:

            raise ValueError(
                "Input dimension does not match "
                "the supplied LSTM model."
            )

        if lstm_model.hidden_dim != hidden_dim:

            raise ValueError(
                "Hidden dimension does not match "
                "the supplied LSTM model."
            )

        if lstm_model.num_layers != num_layers:

            raise ValueError(
                "LSTM layer count does not match."
            )

        if lstm_model.lstm.bidirectional:

            raise ValueError(
                "Bidirectional LSTM is not supported."
            )

        self.input_dim = input_dim

        self.hidden_dim = hidden_dim

        self.num_layers = num_layers

        self.embedding_dim = embedding_dim

        self.dropout_rate = dropout

        self.backbone_frozen = False

        # Copy feature extraction parameters.
        # This avoids changing the original LSTM model
        # when freezing or fine-tuning this encoder.
        self.lstm = deepcopy(
            lstm_model.lstm
        )

        self.normalization = deepcopy(
            lstm_model.normalization
        )

        # Keep recurrent dropout configuration
        # consistent when restoring checkpoints.
        self.lstm.dropout = (
            dropout if num_layers > 1 else 0.0
        )

        # Trainable projection from clinical hidden
        # features to multimodal embeddings.
        self.projection = nn.Sequential(

            nn.Linear(
                self.hidden_dim,
                self.embedding_dim,
            ),

            nn.LayerNorm(
                self.embedding_dim
            ),

            nn.GELU(),

            nn.Dropout(
                p=self.dropout_rate
            ),

            nn.Linear(
                self.embedding_dim,
                self.embedding_dim,
            ),

            nn.LayerNorm(
                self.embedding_dim
            ),
        )

        self._initialize_projection()

        if freeze_backbone:

            self.freeze_backbone()

        else:

            self.unfreeze_backbone()

    def _initialize_projection(self):
        """
        Initialize newly created projection layers.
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

                nn.init.ones_(
                    module.weight
                )

                nn.init.zeros_(
                    module.bias
                )

    def freeze_backbone(self):
        """
        Freeze recurrent and normalization parameters.

        Projection parameters remain trainable.
        """

        for parameter in self.lstm.parameters():

            parameter.requires_grad = False

        for parameter in self.normalization.parameters():

            parameter.requires_grad = False

        self.backbone_frozen = True

        self.lstm.eval()

        self.normalization.eval()

    def unfreeze_backbone(self):
        """
        Enable training of the complete clinical encoder.
        """

        for parameter in self.lstm.parameters():

            parameter.requires_grad = True

        for parameter in self.normalization.parameters():

            parameter.requires_grad = True

        self.backbone_frozen = False

        self.lstm.train(self.training)

        self.normalization.train(self.training)

    def train(self, mode: bool = True):
        """
        Preserve evaluation mode for frozen layers.
        """

        super().train(mode)

        if self.backbone_frozen:

            self.lstm.eval()

            self.normalization.eval()

        return self

    def validate_input(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ):
        """
        Validate clinical feature dimensions
        and sequence lengths.
        """

        if not isinstance(features, torch.Tensor):

            raise TypeError(
                "Features must be a PyTorch tensor."
            )

        if not isinstance(lengths, torch.Tensor):

            raise TypeError(
                "Lengths must be a PyTorch tensor."
            )

        if features.ndim != 3:

            raise ValueError(
                "Expected input shape "
                "(batch, sequence, features)."
            )

        batch_size, sequence_length, feature_dim = (
            features.shape
        )

        if batch_size == 0 or sequence_length == 0:

            raise ValueError(
                "Clinical input cannot be empty."
            )

        if feature_dim != self.input_dim:

            raise ValueError(
                f"Expected {self.input_dim} features, "
                f"received {feature_dim}."
            )

        if not features.is_floating_point():

            raise TypeError(
                "Features must contain floating-point values."
            )

        if not torch.isfinite(features).all().item():

            raise ValueError(
                "Clinical features contain invalid values."
            )

        if lengths.ndim != 1:

            raise ValueError(
                "Lengths must be one-dimensional."
            )

        if lengths.dtype not in (
            torch.int32,
            torch.int64,
        ):

            raise TypeError(
                "Sequence lengths must be integers."
            )

        if len(lengths) != batch_size:

            raise ValueError(
                "Sequence lengths do not match batch size."
            )

        if (lengths <= 0).any().item():

            raise ValueError(
                "Sequence lengths must be positive."
            )

        if (lengths > sequence_length).any().item():

            raise ValueError(
                "Sequence length exceeds input width."
            )

    def extract_backbone_features(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract the original hourly LSTM hidden states.

        Output:
            (batch_size, sequence_length, hidden_dim)
        """

        self.validate_input(
            features,
            lengths,
        )

        total_length = features.shape[1]

        packed = pack_padded_sequence(
            features,

            lengths.detach().to(
                device="cpu",
                dtype=torch.long,
            ),

            batch_first=True,

            enforce_sorted=False,
        )

        packed_output, _ = self.lstm(
            packed
        )

        hidden_states, _ = pad_packed_sequence(
            packed_output,

            batch_first=True,

            total_length=total_length,
        )

        hidden_states = self.normalization(
            hidden_states
        )

        valid_mask = ClinicalLSTM.create_valid_mask(
            lengths=lengths,

            max_length=total_length,

            device=features.device,
        )

        hidden_states = hidden_states.masked_fill(
            ~valid_mask.unsqueeze(-1),
            0.0,
        )

        return hidden_states

    def project_features(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """
        Project 128-dimensional hidden states
        into clinical embeddings.
        """

        if not isinstance(
            hidden_states,
            torch.Tensor,
        ):

            raise TypeError(
                "Hidden states must be a PyTorch tensor."
            )

        if hidden_states.ndim not in (2, 3):

            raise ValueError(
                "Expected two- or three-dimensional "
                "hidden states."
            )

        if hidden_states.shape[-1] != self.hidden_dim:

            raise ValueError(
                f"Expected hidden dimension "
                f"{self.hidden_dim}, received "
                f"{hidden_states.shape[-1]}."
            )

        if not hidden_states.is_floating_point():

            raise TypeError(
                "Hidden states must be floating point."
            )

        if not torch.isfinite(hidden_states).all().item():

            raise ValueError(
                "Hidden states contain invalid values."
            )

        embeddings = self.projection(
            hidden_states
        )

        if not torch.isfinite(embeddings).all().item():

            raise RuntimeError(
                "Invalid clinical embeddings generated."
            )

        return embeddings

    def encode_sequence(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate clinical embeddings for every valid hour.

        Output:
            (batch_size, sequence_length, embedding_dim)
        """

        hidden_states = (
            self.extract_backbone_features(
                features,
                lengths,
            )
        )

        embeddings = self.project_features(
            hidden_states
        )

        valid_mask = ClinicalLSTM.create_valid_mask(
            lengths=lengths,

            max_length=features.shape[1],

            device=features.device,
        )

        embeddings = embeddings.masked_fill(
            ~valid_mask.unsqueeze(-1),
            0.0,
        )

        return embeddings

    def forward(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate the latest valid clinical embedding
        for every patient.

        Output:
            (batch_size, embedding_dim)
        """

        hidden_states = (
            self.extract_backbone_features(
                features,
                lengths,
            )
        )

        batch_indices = torch.arange(
            features.shape[0],
            device=features.device,
        )

        last_indices = (
            lengths.to(
                device=features.device,
                dtype=torch.long,
            )
            - 1
        )

        final_hidden_states = hidden_states[
            batch_indices,
            last_indices,
        ]

        embeddings = self.project_features(
            final_hidden_states
        )

        return embeddings

    @torch.inference_mode()
    def encode(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate deterministic latest-hour
        clinical embeddings for inference.
        """

        previous_mode = self.training

        self.eval()

        try:

            embeddings = self.forward(
                features,
                lengths,
            )

            return embeddings

        finally:

            self.train(previous_mode)

    @torch.inference_mode()
    def encode_all_hours(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate deterministic hourly embeddings.
        """

        previous_mode = self.training

        self.eval()

        try:

            embeddings = self.encode_sequence(
                features,
                lengths,
            )

            return embeddings

        finally:

            self.train(previous_mode)

    def get_output_dimension(self) -> int:
        """
        Return the clinical embedding dimension.
        """

        return self.embedding_dim

    def get_trainable_parameters(self):
        """
        Return parameters available for optimization.
        """

        return [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad
        ]

    def get_model_config(self) -> dict:
        """
        Return encoder configuration for restoration.
        """

        return {
            "input_dim": self.input_dim,

            "hidden_dim": self.hidden_dim,

            "num_layers": self.num_layers,

            "embedding_dim": self.embedding_dim,

            "dropout": self.dropout_rate,

            "freeze_backbone": self.backbone_frozen,
        }

    def parameter_summary(self) -> dict:
        """
        Return model parameter information.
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

            "input_dimension": self.input_dim,

            "hidden_dimension": self.hidden_dim,

            "embedding_dimension": self.embedding_dim,

            "lstm_layers": self.num_layers,

            "backbone_frozen": self.backbone_frozen,
        }


def build_icu_encoder(
    input_dim: int = 116,
    hidden_dim: int = 128,
    num_layers: int = 2,
    embedding_dim: int = 256,
    dropout: float = 0.3,
    freeze_backbone: bool = False,
    lstm_model: Optional[ClinicalLSTM] = None,
) -> ICUEncoder:
    """
    Factory function for creating an ICU encoder.
    """

    return ICUEncoder(
        input_dim=input_dim,

        hidden_dim=hidden_dim,

        num_layers=num_layers,

        embedding_dim=embedding_dim,

        dropout=dropout,

        freeze_backbone=freeze_backbone,

        lstm_model=lstm_model,
    )