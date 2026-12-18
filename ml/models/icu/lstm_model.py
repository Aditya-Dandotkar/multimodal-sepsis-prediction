"""
Unidirectional LSTM for early sepsis prediction.

Supports:
    - Variable-length ICU sequences
    - Packed sequence processing
    - Hourly prediction logits
    - Padding exclusion
    - Clinical feature extraction
    - Single-patient inference
    - Batch inference
    - Future multimodal fusion
"""

import torch

from torch import nn

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)


class ClinicalLSTM(nn.Module):
    """
    Clinical LSTM for hourly sepsis prediction.

    Input:
        (batch_size, sequence_length, input_dim)

    Output:
        (batch_size, sequence_length)

    Default input dimension:
        116 clinical features and availability indicators.
    """

    def __init__(
        self,
        input_dim: int = 116,
        hidden_dim: int = 128,
        num_layers: int = 2,
        classifier_dim: int = 64,
        dropout: float = 0.3,
    ):

        super().__init__()

        dimensions = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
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

        self.input_dim = input_dim

        self.hidden_dim = hidden_dim

        self.num_layers = num_layers

        self.classifier_dim = classifier_dim

        self.dropout_rate = dropout

        self.lstm = nn.LSTM(
            input_size=self.input_dim,

            hidden_size=self.hidden_dim,

            num_layers=self.num_layers,

            batch_first=True,

            dropout=(
                dropout
                if self.num_layers > 1
                else 0.0
            ),

            bidirectional=False,
        )

        self.normalization = nn.LayerNorm(
            self.hidden_dim
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                self.hidden_dim,
                self.classifier_dim,
            ),

            nn.GELU(),

            nn.Dropout(
                p=self.dropout_rate
            ),

            nn.Linear(
                self.classifier_dim,
                1,
            ),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """
        Initialize LSTM and classifier parameters.
        """

        for name, parameter in (
            self.lstm.named_parameters()
        ):

            if "weight_ih" in name:

                for block in parameter.chunk(
                    4,
                    dim=0,
                ):

                    nn.init.xavier_uniform_(
                        block
                    )

            elif "weight_hh" in name:

                for block in parameter.chunk(
                    4,
                    dim=0,
                ):

                    nn.init.orthogonal_(
                        block
                    )

            elif "bias" in name:

                nn.init.zeros_(
                    parameter
                )

                # Initialize the forget gate bias
                # once per LSTM layer.
                if "bias_ih" in name:

                    with torch.no_grad():

                        parameter[
                            self.hidden_dim:
                            2 * self.hidden_dim
                        ].fill_(1.0)

        for module in self.classifier.modules():

            if isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:

                    nn.init.zeros_(
                        module.bias
                    )

        nn.init.ones_(
            self.normalization.weight
        )

        nn.init.zeros_(
            self.normalization.bias
        )

    def validate_input(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ):
        """
        Validate clinical features and sequence lengths.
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
                "Expected features with shape "
                "(batch, sequence, features)."
            )

        batch_size, sequence_length, feature_dim = (
            features.shape
        )

        if batch_size == 0:

            raise ValueError(
                "Batch cannot be empty."
            )

        if sequence_length == 0:

            raise ValueError(
                "Sequence cannot be empty."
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
                "Features contain NaN or infinite values."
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
                "Sequence length count does not "
                "match batch size."
            )

        if (lengths <= 0).any().item():

            raise ValueError(
                "Sequence lengths must be positive."
            )

        if (lengths > sequence_length).any().item():

            raise ValueError(
                "Sequence length exceeds padded "
                "input dimensions."
            )

    @staticmethod
    def create_valid_mask(
        lengths: torch.Tensor,
        max_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Generate a boolean mask for valid time steps.
        """

        positions = torch.arange(
            max_length,
            device=device,
        ).unsqueeze(0)

        valid_mask = (
            positions
            < lengths.to(device).unsqueeze(1)
        )

        return valid_mask

    def extract_sequence_features(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract hidden representations for every hour.

        Output:
            (batch_size, sequence_length, hidden_dim)
        """

        self.validate_input(
            features,
            lengths,
        )

        total_length = features.shape[1]

        packed_input = pack_padded_sequence(
            features,

            lengths.detach().to(
                device="cpu",
                dtype=torch.long,
            ),

            batch_first=True,

            enforce_sorted=False,
        )

        packed_output, _ = self.lstm(
            packed_input
        )

        sequence_features, _ = pad_packed_sequence(
            packed_output,

            batch_first=True,

            total_length=total_length,
        )

        sequence_features = self.normalization(
            sequence_features
        )

        valid_mask = self.create_valid_mask(
            lengths=lengths,

            max_length=total_length,

            device=features.device,
        )

        sequence_features = (
            sequence_features.masked_fill(
                ~valid_mask.unsqueeze(-1),
                0.0,
            )
        )

        return sequence_features

    def extract_features(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract the last valid hidden representation
        from each patient sequence.

        Output:
            (batch_size, hidden_dim)

        Intended for prediction at the end of
        the supplied observation window.
        """

        sequence_features = (
            self.extract_sequence_features(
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

        final_features = sequence_features[
            batch_indices,
            last_indices,
        ]

        return final_features

    def forward(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate hourly sepsis prediction logits.

        Output:
            (batch_size, sequence_length)

        Padded logits must be excluded from
        loss and metric calculations.
        """

        sequence_features = (
            self.extract_sequence_features(
                features,
                lengths,
            )
        )

        logits = self.classifier(
            sequence_features
        ).squeeze(-1)

        valid_mask = self.create_valid_mask(
            lengths=lengths,

            max_length=features.shape[1],

            device=features.device,
        )

        logits = logits.masked_fill(
            ~valid_mask,
            0.0,
        )

        return logits

    def forward_last(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate a logit for the latest
        available hour of each patient.

        Output:
            (batch_size,)
        """

        final_features = self.extract_features(
            features,
            lengths,
        )

        logits = self.classifier(
            final_features
        ).squeeze(-1)

        return logits

    @torch.inference_mode()
    def predict_proba(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate hourly sigmoid outputs.

        Padded positions are returned as zero
        and must be interpreted using the valid mask.
        """

        previous_mode = self.training

        self.eval()

        try:

            logits = self.forward(
                features,
                lengths,
            )

            probabilities = torch.sigmoid(
                logits
            )

            valid_mask = self.create_valid_mask(
                lengths=lengths,

                max_length=features.shape[1],

                device=features.device,
            )

            probabilities = probabilities.masked_fill(
                ~valid_mask,
                0.0,
            )

            return probabilities

        finally:

            self.train(previous_mode)

    @torch.inference_mode()
    def predict_latest_proba(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate sigmoid outputs for the most
        recent valid hour of each patient.
        """

        previous_mode = self.training

        self.eval()

        try:

            logits = self.forward_last(
                features,
                lengths,
            )

            return torch.sigmoid(logits)

        finally:

            self.train(previous_mode)

    def get_feature_dimension(self) -> int:
        """
        Return LSTM hidden feature dimension.
        """

        return self.hidden_dim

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
        Return configuration for checkpoint restoration.
        """

        return {
            "input_dim": self.input_dim,

            "hidden_dim": self.hidden_dim,

            "num_layers": self.num_layers,

            "classifier_dim": self.classifier_dim,

            "dropout": self.dropout_rate,
        }

    def parameter_summary(self) -> dict:
        """
        Return model architecture information.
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

            "lstm_layers": self.num_layers,

            "classifier_dimension": self.classifier_dim,

            "bidirectional": False,

            "output_dimension": 1,
        }


def build_lstm_model(
    input_dim: int = 116,
    hidden_dim: int = 128,
    num_layers: int = 2,
    classifier_dim: int = 64,
    dropout: float = 0.3,
) -> ClinicalLSTM:
    """
    Factory function for the clinical LSTM.
    """

    return ClinicalLSTM(
        input_dim=input_dim,

        hidden_dim=hidden_dim,

        num_layers=num_layers,

        classifier_dim=classifier_dim,

        dropout=dropout,
    )