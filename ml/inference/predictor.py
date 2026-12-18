"""
Unified inference interface for the sepsis prediction project.

Supports:
    - Clinical LSTM inference
    - Hourly clinical predictions
    - Chest X-ray multilabel inference
    - Optional clinical probability calibration
    - Checkpoint restoration
    - Development and research execution modes

Multimodal inference remains disabled until verified
patient-linked data and an evaluated fusion model exist.

This module is intended for research use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from PIL import Image

from ml.data.nih_dataset import NIHChestXrayDataset

from ml.preprocessing.pipeline import (
    UnifiedPreprocessingPipeline,
)

from ml.preprocessing.image_preprocessing import (
    ImagePreprocessor,
)

from ml.training.train_icu import (
    load_clinical_model,
)

from ml.training.train_imaging import (
    ImagingClassifier,
    ImagingTrainingConfig,
)

from ml.evaluation.calibration import (
    ProbabilityCalibrator,
)


class SepsisPredictor:
    """
    Research inference interface for clinical and imaging models.

    Clinical inputs must contain chronological raw ICU observations
    in the same feature order used during training.

    Image outputs represent NIH radiographic finding scores.
    """

    def __init__(
        self,
        clinical_model: Optional[nn.Module] = None,
        clinical_pipeline=None,
        imaging_model: Optional[nn.Module] = None,
        image_preprocessor=None,
        calibrator=None,
        device: Optional[str] = None,
        development_mode: bool = True,
    ):

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError(
                "CUDA requested but unavailable."
            )

        if not isinstance(development_mode, bool):
            raise TypeError(
                "development_mode must be a boolean."
            )

        self.development_mode = development_mode

        self.clinical_model = None
        self.clinical_pipeline = None

        self.imaging_model = None
        self.image_preprocessor = None

        self.calibrator = None

        self.class_names = list(
            NIHChestXrayDataset.DISEASES
        )

        self.clinical_checkpoint = None
        self.imaging_checkpoint = None

        if clinical_model is not None:

            if clinical_pipeline is None:
                raise ValueError(
                    "Clinical preprocessing pipeline is required."
                )

            self.set_clinical_model(
                clinical_model,
                clinical_pipeline,
            )

        elif clinical_pipeline is not None:

            raise ValueError(
                "Clinical model is required with its pipeline."
            )

        if imaging_model is not None:

            self.set_imaging_model(
                imaging_model,
                image_preprocessor,
            )

        elif image_preprocessor is not None:

            raise ValueError(
                "Imaging model is required with its preprocessor."
            )

        if calibrator is not None:
            self.set_calibrator(calibrator)

    def set_clinical_model(
        self,
        model: nn.Module,
        pipeline,
    ) -> None:

        if not isinstance(model, nn.Module):
            raise TypeError(
                "Clinical model must be a PyTorch module."
            )

        if pipeline is None:
            raise ValueError(
                "Clinical pipeline cannot be empty."
            )

        if not hasattr(
            pipeline,
            "prepare_clinical_inference",
        ):
            raise TypeError(
                "Invalid clinical preprocessing pipeline."
            )

        if not hasattr(
            pipeline,
            "get_clinical_dimension",
        ):
            raise TypeError(
                "Pipeline must expose its clinical dimension."
            )

        dimension = pipeline.get_clinical_dimension()

        if dimension <= 0:
            raise ValueError(
                "Invalid clinical feature dimension."
            )

        self.clinical_model = model.to(self.device)

        self.clinical_model.eval()

        self.clinical_pipeline = pipeline

        # A previous calibrator may belong to another model.
        self.calibrator = None

        self.clinical_checkpoint = None

    def set_imaging_model(
        self,
        model: nn.Module,
        preprocessor=None,
    ) -> None:

        if not isinstance(model, nn.Module):
            raise TypeError(
                "Imaging model must be a PyTorch module."
            )

        if preprocessor is None:

            preprocessor = ImagePreprocessor(
                image_size=224,
                augment=False,
            )

        if not callable(preprocessor):
            raise TypeError(
                "Image preprocessor must be callable."
            )

        self.imaging_model = model.to(self.device)

        self.imaging_model.eval()

        self.image_preprocessor = preprocessor

        self.imaging_checkpoint = None

    def set_calibrator(
        self,
        calibrator,
    ) -> None:

        if self.clinical_model is None:
            raise RuntimeError(
                "Load a clinical model before calibration."
            )

        if not hasattr(
            calibrator,
            "transform_tensor",
        ):
            raise TypeError(
                "Invalid probability calibrator."
            )

        self.calibrator = calibrator

    def remove_calibrator(self) -> None:

        self.calibrator = None

    def load_clinical_checkpoint(
        self,
        checkpoint_path: str | Path,
        preprocessing_directory: str | Path,
        calibration_path: Optional[str | Path] = None,
    ) -> None:

        checkpoint_path = Path(checkpoint_path)

        preprocessing_directory = Path(
            preprocessing_directory
        )

        if not checkpoint_path.is_file():

            raise FileNotFoundError(
                f"Clinical checkpoint missing: "
                f"{checkpoint_path}"
            )

        if not preprocessing_directory.is_dir():

            raise FileNotFoundError(
                f"Preprocessing directory missing: "
                f"{preprocessing_directory}"
            )

        model, config, checkpoint = load_clinical_model(
            checkpoint_path,
            device=self.device,
        )

        if not self.development_mode:

            if checkpoint.get("development_run") is not False:

                raise RuntimeError(
                    "A confirmed non-development clinical "
                    "checkpoint is required for research mode."
                )

        pipeline = UnifiedPreprocessingPipeline.load(
            preprocessing_directory
        )

        calibrator = None

        if calibration_path is not None:

            calibration_path = Path(calibration_path)

            if not calibration_path.is_file():

                raise FileNotFoundError(
                    f"Calibration file missing: "
                    f"{calibration_path}"
                )

            calibrator = ProbabilityCalibrator.load(
                calibration_path
            )

        self.set_clinical_model(
            model,
            pipeline,
        )

        if calibrator is not None:
            self.set_calibrator(calibrator)

        self.clinical_checkpoint = checkpoint_path.name

    def load_imaging_checkpoint(
        self,
        checkpoint_path: str | Path,
    ) -> None:

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():

            raise FileNotFoundError(
                f"Imaging checkpoint missing: "
                f"{checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        required_keys = {
            "model_state_dict",
            "config",
            "class_names",
        }

        if not isinstance(checkpoint, dict):

            raise ValueError(
                "Invalid imaging checkpoint format."
            )

        missing = required_keys.difference(checkpoint)

        if missing:

            raise ValueError(
                f"Missing checkpoint keys: {sorted(missing)}"
            )

        if list(checkpoint["class_names"]) != self.class_names:

            raise ValueError(
                "Imaging class order does not match "
                "the NIH dataset."
            )

        if not self.development_mode:

            if checkpoint.get("development_run") is not False:

                raise RuntimeError(
                    "Research mode requires an imaging "
                    "checkpoint explicitly marked "
                    "development_run=False."
                )

        config = ImagingTrainingConfig(
            **checkpoint["config"]
        )

        # All trained parameters are restored below.
        config.pretrained = False

        model = ImagingClassifier(config)

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        preprocessor = ImagePreprocessor(
            image_size=config.image_size,
            augment=False,
        )

        self.set_imaging_model(
            model,
            preprocessor,
        )

        self.imaging_checkpoint = checkpoint_path.name

    def get_status(self) -> dict:

        return {
            "device": str(self.device),
            "execution_mode": (
                "development"
                if self.development_mode
                else "research"
            ),
            "clinical_model_loaded": (
                self.clinical_model is not None
            ),
            "clinical_pipeline_loaded": (
                self.clinical_pipeline is not None
            ),
            "imaging_model_loaded": (
                self.imaging_model is not None
            ),
            "calibrator_loaded": (
                self.calibrator is not None
            ),
            "clinical_checkpoint": (
                self.clinical_checkpoint
            ),
            "imaging_checkpoint": (
                self.imaging_checkpoint
            ),
            "imaging_classes": len(self.class_names),
            "multimodal_enabled": False,
            "clinical_validation_complete": False,
        }

    @staticmethod
    def _validate_clinical_input(
        features,
    ) -> np.ndarray:

        if isinstance(features, torch.Tensor):

            features = (
                features.detach()
                .cpu()
                .numpy()
            )

        if not isinstance(
            features,
            (np.ndarray, list, tuple),
        ):

            raise TypeError(
                "Clinical input must be an array, "
                "list or tensor."
            )

        try:

            features = np.asarray(
                features,
                dtype=np.float32,
            )

        except (ValueError, TypeError) as error:

            raise ValueError(
                "Clinical input must contain numerical values."
            ) from error

        if features.ndim != 2:

            raise ValueError(
                "Clinical input must have shape "
                "[hours, raw_features]."
            )

        if features.shape[0] == 0:

            raise ValueError(
                "Clinical sequence cannot be empty."
            )

        if features.shape[1] != 40:

            raise ValueError(
                f"Expected 40 raw clinical features, "
                f"received {features.shape[1]}."
            )

        if np.isinf(features).any():

            raise ValueError(
                "Clinical input contains infinite values."
            )

        if np.isnan(features).all():

            raise ValueError(
                "All clinical observations are missing."
            )

        return features.copy()

    @staticmethod
    def _validate_probabilities(
        probabilities: torch.Tensor,
    ) -> None:

        if not torch.isfinite(probabilities).all():

            raise ValueError(
                "Model returned invalid probabilities."
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):

            raise ValueError(
                "Probabilities must be between zero and one."
            )

    def _check_clinical_ready(self) -> None:

        if self.clinical_model is None:

            raise RuntimeError(
                "Clinical model has not been loaded."
            )

        if self.clinical_pipeline is None:

            raise RuntimeError(
                "Clinical pipeline has not been loaded."
            )

        if (
            not self.development_mode
            and self.clinical_checkpoint is None
        ):

            raise RuntimeError(
                "Research mode requires a loaded "
                "clinical checkpoint."
            )

    def _check_imaging_ready(self) -> None:

        if self.imaging_model is None:

            raise RuntimeError(
                "Imaging model has not been loaded."
            )

        if self.image_preprocessor is None:

            raise RuntimeError(
                "Image preprocessor has not been loaded."
            )

        if (
            not self.development_mode
            and self.imaging_checkpoint is None
        ):

            raise RuntimeError(
                "Research mode requires a loaded "
                "imaging checkpoint."
            )

    @torch.inference_mode()
    def predict_clinical(
        self,
        features,
        include_hourly: bool = True,
    ) -> dict:

        self._check_clinical_ready()

        raw_features = self._validate_clinical_input(
            features
        )

        prepared = (
            self.clinical_pipeline
            .prepare_clinical_inference(
                raw_features
            )
        )

        inputs = prepared["features"].to(
            self.device,
            dtype=torch.float32,
        )

        lengths = prepared["lengths"].to(
            device="cpu",
            dtype=torch.long,
        )

        if inputs.ndim != 3:

            raise ValueError(
                "Invalid preprocessed clinical tensor."
            )

        if inputs.shape[0] != 1:

            raise ValueError(
                "Expected exactly one clinical patient."
            )

        expected_dimension = (
            self.clinical_pipeline
            .get_clinical_dimension()
        )

        if inputs.shape[-1] != expected_dimension:

            raise ValueError(
                "Unexpected clinical input dimension."
            )

        if not torch.isfinite(inputs).all():

            raise ValueError(
                "Preprocessing returned invalid values."
            )

        if lengths.numel() != 1:

            raise ValueError(
                "Expected exactly one sequence length."
            )

        valid_length = int(lengths.item())

        if valid_length != raw_features.shape[0]:

            raise ValueError(
                "Preprocessing changed the sequence length."
            )

        self.clinical_model.eval()

        logits = self.clinical_model(
            inputs,
            lengths,
        )

        if logits.shape != inputs.shape[:2]:

            raise ValueError(
                "Unexpected clinical model output shape."
            )

        logits = logits[0, :valid_length]

        if not torch.isfinite(logits).all():

            raise ValueError(
                "Clinical model returned invalid logits."
            )

        raw_probabilities = torch.sigmoid(logits)

        self._validate_probabilities(
            raw_probabilities
        )

        if self.calibrator is not None:

            probabilities = (
                self.calibrator.transform_tensor(
                    logits
                )
            )

            if probabilities.shape != logits.shape:

                raise ValueError(
                    "Unexpected calibration output shape."
                )

            calibration_applied = True

        else:

            probabilities = raw_probabilities

            calibration_applied = False

        self._validate_probabilities(
            probabilities
        )

        result = {
            "modality": "clinical",
            "model": "LSTM",
            "target": "PhysioNet2019_SepsisLabel",
            "execution_mode": (
                "development"
                if self.development_mode
                else "research"
            ),
            "observation_hours": valid_length,
            "raw_feature_dimension": int(
                raw_features.shape[1]
            ),
            "processed_feature_dimension": int(
                inputs.shape[-1]
            ),
            "missing_percentage": round(
                float(
                    np.isnan(raw_features).mean() * 100
                ),
                4,
            ),
            "latest_logit": float(
                logits[-1].item()
            ),
            "latest_uncalibrated_probability": float(
                raw_probabilities[-1].item()
            ),
            "latest_probability": float(
                probabilities[-1].item()
            ),
            "calibration_applied": (
                calibration_applied
            ),
            "clinically_validated": False,
        }

        if include_hourly:

            result["hourly_probabilities"] = (
                probabilities.detach()
                .cpu()
                .tolist()
            )

            result["hourly_uncalibrated_probabilities"] = (
                raw_probabilities.detach()
                .cpu()
                .tolist()
            )

        return result

    @torch.inference_mode()
    def predict_image(
        self,
        image,
        top_k: int = 5,
    ) -> dict:

        self._check_imaging_ready()

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= len(self.class_names)
        ):

            raise ValueError(
                f"top_k must be between 1 and "
                f"{len(self.class_names)}."
            )

        if isinstance(image, (str, Path)):

            image_path = Path(image)

            if not image_path.is_file():

                raise FileNotFoundError(
                    f"Image does not exist: {image_path}"
                )

            with Image.open(image_path) as img:

                image = img.convert("RGB")

        elif isinstance(image, Image.Image):

            image = image.convert("RGB")

        else:

            raise TypeError(
                "Image must be a PIL image or file path."
            )

        tensor = self.image_preprocessor(image)

        if not isinstance(tensor, torch.Tensor):

            raise TypeError(
                "Image preprocessing must return a tensor."
            )

        if tensor.ndim != 3 or tensor.shape[0] != 3:

            raise ValueError(
                "Expected image shape [3, height, width]."
            )

        if not torch.isfinite(tensor).all():

            raise ValueError(
                "Image preprocessing returned invalid values."
            )

        inputs = tensor.unsqueeze(0).to(
            self.device,
            dtype=torch.float32,
        )

        self.imaging_model.eval()

        logits = self.imaging_model(inputs)

        expected_shape = (
            1,
            len(self.class_names),
        )

        if tuple(logits.shape) != expected_shape:

            raise ValueError(
                f"Expected imaging output {expected_shape}, "
                f"received {tuple(logits.shape)}."
            )

        if not torch.isfinite(logits).all():

            raise ValueError(
                "Imaging model returned invalid logits."
            )

        probabilities = torch.sigmoid(
            logits[0]
        )

        self._validate_probabilities(
            probabilities
        )

        scores = probabilities.cpu().tolist()

        findings = {
            name: float(score)
            for name, score in zip(
                self.class_names,
                scores,
            )
        }

        ranked_findings = sorted(
            findings.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        top_findings = [
            {
                "finding": name,
                "score": float(score),
            }
            for name, score in ranked_findings[:top_k]
        ]

        return {
            "modality": "imaging",
            "model": "DenseNet121",
            "target": "NIH_ChestXray14_findings",
            "execution_mode": (
                "development"
                if self.development_mode
                else "research"
            ),
            "number_of_classes": len(
                self.class_names
            ),
            "finding_scores": findings,
            "top_findings": top_findings,
            "calibration_applied": False,
            "sepsis_prediction_available": False,
            "clinically_validated": False,
        }

    def predict_multimodal(
        self,
        clinical_features,
        image,
        linkage=None,
    ) -> dict:

        raise RuntimeError(
            "Multimodal inference is disabled. "
            "Verified patient-linked imaging and ICU "
            "records, a trained multimodal checkpoint "
            "and independent evaluation are required."
        )

    def predict(
        self,
        mode: str,
        clinical_features=None,
        image=None,
        **kwargs,
    ) -> dict:

        if not isinstance(mode, str):

            raise TypeError(
                "Prediction mode must be a string."
            )

        mode = mode.strip().lower()

        if mode == "clinical":

            if clinical_features is None:

                raise ValueError(
                    "Clinical features are required."
                )

            if image is not None:

                raise ValueError(
                    "Clinical mode accepts clinical data only."
                )

            return self.predict_clinical(
                clinical_features,
                **kwargs,
            )

        if mode == "imaging":

            if image is None:

                raise ValueError(
                    "An image is required."
                )

            if clinical_features is not None:

                raise ValueError(
                    "Imaging mode accepts an image only."
                )

            return self.predict_image(
                image,
                **kwargs,
            )

        if mode == "multimodal":

            return self.predict_multimodal(
                clinical_features,
                image,
                **kwargs,
            )

        raise ValueError(
            "Supported modes are clinical, imaging "
            "and multimodal."
        )