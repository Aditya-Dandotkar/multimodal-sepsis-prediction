"""
Automated model regression tests.

Project:
Multimodal Sepsis Prediction Using Deep Learning
and Agentic AI.

Uses authentic PhysioNet 2019 and NIH ChestX-ray14
records for numerical model testing.

These tests verify software functionality.
They do not establish clinical performance.
"""

from __future__ import annotations

import gc
import json
import tempfile
import unittest

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ml.data.nih_dataset import (
    NIHChestXrayDataset,
)

from ml.preprocessing.image_preprocessing import (
    ImagePreprocessor,
)

from ml.models.imaging.cnn_model import (
    build_cnn_model,
)

from ml.models.imaging.image_encoder import (
    build_image_encoder,
)

from ml.models.icu.lstm_model import (
    build_lstm_model,
)

from ml.models.icu.icu_encoder import (
    build_icu_encoder,
)

from ml.training.train_icu import (
    ClinicalTrainingConfig,
    ClinicalSepsisModel,
    create_patient_splits,
    fit_clinical_pipeline,
)

from ml.training.train_imaging import (
    ImagingTrainingConfig,
    ImagingClassifier,
)

from ml.inference.predictor import (
    SepsisPredictor,
)


torch.manual_seed(42)
np.random.seed(42)


class TestImageModels(unittest.TestCase):
    """Tests for CNN and image feature extraction."""

    @classmethod
    def setUpClass(cls):

        print("\n========== IMAGE MODEL SETUP ==========")

        cls.device = torch.device("cpu")

        cls.dataset = NIHChestXrayDataset(
            root_dir="data/raw/nih_chestxray14",
            split="train_val",
            transform=None,
        )

        if len(cls.dataset) < 2:

            raise RuntimeError(
                "At least two real NIH images are required."
            )

        cls.preprocessor = ImagePreprocessor(
            image_size=224,
            augment=False,
        )

        cls.samples = [
            cls.dataset[0],
            cls.dataset[1],
        ]

        cls.images = torch.stack(
            [
                cls.preprocessor(sample["image"])
                for sample in cls.samples
            ]
        )

        cls.labels = torch.stack(
            [
                sample["labels"]
                for sample in cls.samples
            ]
        ).float()

        cls.cnn = build_cnn_model(
            num_classes=14,
            pretrained=True,
            freeze_backbone=True,
        ).to(cls.device)

        cls.cnn.eval()

        cls.encoder = build_image_encoder(
            embedding_dim=256,
            hidden_dim=512,
            pretrained=True,
            freeze_backbone=True,
            cnn_model=cls.cnn,
        ).to(cls.device)

        cls.encoder.eval()

        print("Available images:", len(cls.dataset))
        print("Image shape:", cls.images.shape)
        print("Label shape:", cls.labels.shape)

    def test_01_image_input_shape(self):

        self.assertEqual(
            tuple(self.images.shape),
            (2, 3, 224, 224),
        )

        self.assertEqual(
            tuple(self.labels.shape),
            (2, 14),
        )

        self.assertTrue(
            torch.isfinite(self.images).all().item()
        )

    def test_02_cnn_forward(self):

        self.cnn.eval()

        with torch.inference_mode():

            logits = self.cnn(self.images)

        self.assertEqual(
            tuple(logits.shape),
            (2, 14),
        )

        self.assertTrue(
            torch.isfinite(logits).all().item()
        )

    def test_03_cnn_probability_range(self):

        self.cnn.eval()

        with torch.inference_mode():

            probabilities = self.cnn.predict_proba(
                self.images
            )

        self.assertEqual(
            tuple(probabilities.shape),
            (2, 14),
        )

        self.assertTrue(
            (probabilities >= 0).all().item()
        )

        self.assertTrue(
            (probabilities <= 1).all().item()
        )

    def test_04_cnn_feature_extraction(self):

        self.cnn.eval()

        with torch.inference_mode():

            features = self.cnn.extract_features(
                self.images
            )

        self.assertEqual(
            tuple(features.shape),
            (2, 1024),
        )

        self.assertTrue(
            torch.isfinite(features).all().item()
        )

    def test_05_image_encoder_output(self):

        self.encoder.eval()

        with torch.inference_mode():

            embeddings = self.encoder(
                self.images
            )

        self.assertEqual(
            tuple(embeddings.shape),
            (2, 256),
        )

        self.assertTrue(
            torch.isfinite(embeddings).all().item()
        )

    def test_06_single_image_encoding(self):

        self.encoder.eval()

        with torch.inference_mode():

            embedding = self.encoder(
                self.images[:1]
            )

        self.assertEqual(
            tuple(embedding.shape),
            (1, 256),
        )

    def test_07_image_deterministic_inference(self):

        self.encoder.eval()

        with torch.inference_mode():

            first = self.encoder(self.images)

            second = self.encoder(self.images)

        torch.testing.assert_close(
            first,
            second,
            atol=1e-6,
            rtol=1e-5,
        )

    def test_08_frozen_backbone(self):

        frozen = sum(
            parameter.numel()
            for parameter in self.encoder.parameters()
            if not parameter.requires_grad
        )

        trainable = sum(
            parameter.numel()
            for parameter in self.encoder.parameters()
            if parameter.requires_grad
        )

        self.assertGreater(frozen, 0)

        self.assertGreater(trainable, 0)

        self.assertEqual(
            frozen,
            6953856,
        )

    def test_09_cnn_gradient_propagation(self):

        self.cnn.eval()

        self.cnn.zero_grad(set_to_none=True)

        logits = self.cnn(self.images)

        criterion = nn.BCEWithLogitsLoss()

        loss = criterion(
            logits,
            self.labels,
        )

        self.assertTrue(
            torch.isfinite(loss).item()
        )

        loss.backward()

        gradients = [
            parameter.grad
            for parameter in self.cnn.parameters()
            if (
                parameter.requires_grad
                and parameter.grad is not None
            )
        ]

        self.assertGreater(len(gradients), 0)

        self.assertTrue(
            all(
                torch.isfinite(gradient).all().item()
                for gradient in gradients
            )
        )

        self.assertTrue(
            any(
                gradient.abs().sum().item() > 0
                for gradient in gradients
            )
        )

        for parameter in self.cnn.parameters():

            if not parameter.requires_grad:

                self.assertIsNone(parameter.grad)

        self.cnn.zero_grad(set_to_none=True)

    def test_10_image_checkpoint_restoration(self):

        self.encoder.eval()

        with torch.inference_mode():

            original = self.encoder(
                self.images[:1]
            )

        with tempfile.TemporaryDirectory() as directory:

            checkpoint = (
                Path(directory) / "encoder.pt"
            )

            torch.save(
                self.encoder.state_dict(),
                checkpoint,
            )

            restored = build_image_encoder(
                embedding_dim=256,
                hidden_dim=512,
                pretrained=False,
                freeze_backbone=True,
            )

            state = torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True,
            )

            restored.load_state_dict(
                state,
                strict=True,
            )

            restored.eval()

            with torch.inference_mode():

                output = restored(
                    self.images[:1]
                )

            torch.testing.assert_close(
                original,
                output,
                atol=1e-6,
                rtol=1e-5,
            )

    @classmethod
    def tearDownClass(cls):

        del cls.cnn
        del cls.encoder
        del cls.images
        del cls.labels
        del cls.dataset
        del cls.samples

        gc.collect()


class TestClinicalModels(unittest.TestCase):
    """Tests for LSTM and clinical feature extraction."""

    @classmethod
    def setUpClass(cls):

        print("\n========== CLINICAL MODEL SETUP ==========")

        cls.device = torch.device("cpu")

        cls.config = ClinicalTrainingConfig(
            max_patients=150,
            batch_size=8,
            epochs=1,
        )

        (
            cls.dataset,
            cls.training,
            cls.validation,
        ) = create_patient_splits(
            cls.config
        )

        cls.pipeline = fit_clinical_pipeline(
            cls.dataset,
            cls.training,
            cls.config,
        )

        cls.input_dim = (
            cls.pipeline.get_clinical_dimension()
        )

        cls.records = [
            cls.validation[index]
            for index in range(8)
        ]

        cls.batch = (
            cls.pipeline.prepare_clinical_batch(
                cls.records
            )
        )

        cls.features = cls.batch["features"]
        cls.lengths = cls.batch["lengths"]
        cls.mask = cls.batch["valid_mask"]
        cls.labels = cls.batch["labels"]

        cls.lstm = build_lstm_model(
            input_dim=cls.input_dim,
            hidden_dim=128,
            num_layers=2,
            classifier_dim=64,
            dropout=0.3,
        ).to(cls.device)

        cls.lstm.eval()

        cls.encoder = build_icu_encoder(
            input_dim=cls.input_dim,
            hidden_dim=128,
            num_layers=2,
            embedding_dim=256,
            dropout=0.3,
            freeze_backbone=False,
            lstm_model=cls.lstm,
        ).to(cls.device)

        cls.encoder.eval()

        cls.clinical_model = ClinicalSepsisModel(
            input_dim=cls.input_dim,
            config=cls.config,
        ).to(cls.device)

        cls.clinical_model.eval()

        print("Input dimension:", cls.input_dim)
        print("Clinical batch:", cls.features.shape)
        print("Valid hours:", int(cls.mask.sum()))

    def test_01_patient_isolation(self):

        training_ids = {
            record["patient_id"]
            for record in self.training
        }

        validation_ids = {
            record["patient_id"]
            for record in self.validation
        }

        self.assertEqual(
            len(training_ids & validation_ids),
            0,
        )

    def test_02_clinical_input_dimension(self):

        self.assertEqual(
            self.input_dim,
            116,
        )

        self.assertEqual(
            self.features.shape[-1],
            116,
        )

        self.assertTrue(
            torch.isfinite(self.features).all().item()
        )

    def test_03_lstm_forward(self):

        self.lstm.eval()

        with torch.inference_mode():

            logits = self.lstm(
                self.features,
                self.lengths,
            )

        self.assertEqual(
            tuple(logits.shape),
            tuple(self.features.shape[:2]),
        )

        self.assertTrue(
            torch.isfinite(logits).all().item()
        )

    def test_04_clinical_probability_range(self):

        self.clinical_model.eval()

        with torch.inference_mode():

            probabilities = (
                self.clinical_model.predict_proba(
                    self.features,
                    self.lengths,
                )
            )

        self.assertEqual(
            tuple(probabilities.shape),
            tuple(self.mask.shape),
        )

        self.assertTrue(
            (probabilities[self.mask] >= 0).all().item()
        )

        self.assertTrue(
            (probabilities[self.mask] <= 1).all().item()
        )

    def test_05_latest_hour_prediction(self):

        self.clinical_model.eval()

        with torch.inference_mode():

            hourly = (
                self.clinical_model.predict_proba(
                    self.features,
                    self.lengths,
                )
            )

            latest = (
                self.clinical_model.predict_latest_proba(
                    self.features,
                    self.lengths,
                )
            )

        indices = torch.arange(
            self.features.shape[0]
        )

        expected = hourly[
            indices,
            self.lengths - 1,
        ]

        torch.testing.assert_close(
            latest,
            expected,
            atol=1e-6,
            rtol=1e-5,
        )

    def test_06_icu_encoder_sequence(self):

        self.encoder.eval()

        with torch.inference_mode():

            embeddings = self.encoder.encode_sequence(
                self.features,
                self.lengths,
            )

        expected_shape = (
            self.features.shape[0],
            self.features.shape[1],
            256,
        )

        self.assertEqual(
            tuple(embeddings.shape),
            expected_shape,
        )

        self.assertTrue(
            torch.isfinite(embeddings).all().item()
        )

    def test_07_icu_encoder_final_embedding(self):

        self.encoder.eval()

        with torch.inference_mode():

            embeddings = self.encoder(
                self.features,
                self.lengths,
            )

        self.assertEqual(
            tuple(embeddings.shape),
            (8, 256),
        )

    def test_08_padding_exclusion(self):

        self.encoder.eval()

        with torch.inference_mode():

            embeddings = self.encoder.encode_sequence(
                self.features,
                self.lengths,
            )

        padded = embeddings[~self.mask]

        self.assertGreater(
            padded.numel(),
            0,
        )

        self.assertTrue(
            torch.allclose(
                padded,
                torch.zeros_like(padded),
                atol=1e-6,
            )
        )

    def test_09_temporal_leakage(self):

        self.clinical_model.eval()

        sequence_length = int(
            self.lengths[0].item()
        )

        prefix_length = max(
            1,
            sequence_length // 2,
        )

        sequence = self.features[
            :1,
            :sequence_length,
        ]

        prefix = sequence[
            :,
            :prefix_length,
        ]

        with torch.inference_mode():

            complete_output = self.clinical_model(
                sequence,
                torch.tensor(
                    [sequence_length],
                    dtype=torch.long,
                ),
            )

            prefix_output = self.clinical_model(
                prefix,
                torch.tensor(
                    [prefix_length],
                    dtype=torch.long,
                ),
            )

        torch.testing.assert_close(
            complete_output[:, :prefix_length],
            prefix_output,
            atol=1e-5,
            rtol=1e-5,
        )

    def test_10_padding_independence(self):

        self.clinical_model.eval()

        with torch.inference_mode():

            batch_logits = self.clinical_model(
                self.features,
                self.lengths,
            )

            for index in range(
                self.features.shape[0]
            ):

                length = int(
                    self.lengths[index].item()
                )

                individual = self.features[
                    index:index + 1,
                    :length,
                ]

                individual_logits = (
                    self.clinical_model(
                        individual,
                        torch.tensor(
                            [length],
                            dtype=torch.long,
                        ),
                    )
                )

                torch.testing.assert_close(
                    batch_logits[index, :length],
                    individual_logits[0],
                    atol=1e-5,
                    rtol=1e-5,
                )

    def test_11_clinical_determinism(self):

        self.clinical_model.eval()

        with torch.inference_mode():

            first = self.clinical_model(
                self.features,
                self.lengths,
            )

            second = self.clinical_model(
                self.features,
                self.lengths,
            )

        torch.testing.assert_close(
            first,
            second,
            atol=1e-6,
            rtol=1e-5,
        )

    def test_12_clinical_gradient_propagation(self):

        self.clinical_model.eval()

        self.clinical_model.zero_grad(
            set_to_none=True
        )

        logits = self.clinical_model(
            self.features,
            self.lengths,
        )

        valid_logits = logits[self.mask]

        valid_labels = self.labels[
            self.mask
        ].float()

        criterion = nn.BCEWithLogitsLoss()

        loss = criterion(
            valid_logits,
            valid_labels,
        )

        self.assertTrue(
            torch.isfinite(loss).item()
        )

        loss.backward()

        gradients = [
            parameter.grad
            for parameter in (
                self.clinical_model.parameters()
            )
            if (
                parameter.requires_grad
                and parameter.grad is not None
            )
        ]

        self.assertGreater(
            len(gradients),
            0,
        )

        self.assertTrue(
            all(
                torch.isfinite(gradient).all().item()
                for gradient in gradients
            )
        )

        self.assertTrue(
            any(
                gradient.abs().sum().item() > 0
                for gradient in gradients
            )
        )

        self.clinical_model.zero_grad(
            set_to_none=True
        )

    def test_13_clinical_checkpoint_restoration(self):

        self.clinical_model.eval()

        with torch.inference_mode():

            original = self.clinical_model(
                self.features,
                self.lengths,
            )

        with tempfile.TemporaryDirectory() as directory:

            checkpoint = (
                Path(directory) / "clinical_model.pt"
            )

            torch.save(
                self.clinical_model.state_dict(),
                checkpoint,
            )

            restored = ClinicalSepsisModel(
                input_dim=self.input_dim,
                config=self.config,
            )

            state = torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True,
            )

            restored.load_state_dict(
                state,
                strict=True,
            )

            restored.eval()

            with torch.inference_mode():

                output = restored(
                    self.features,
                    self.lengths,
                )

            torch.testing.assert_close(
                original,
                output,
                atol=1e-6,
                rtol=1e-5,
            )

    def test_14_invalid_feature_dimension(self):

        invalid_features = self.features[:, :, :-1]

        with self.assertRaises(
            (ValueError, RuntimeError)
        ):

            self.lstm(
                invalid_features,
                self.lengths,
            )

    def test_15_invalid_sequence_length(self):

        invalid_lengths = self.lengths.clone()

        invalid_lengths[0] = 0

        with self.assertRaises(
            (ValueError, RuntimeError)
        ):

            self.lstm(
                self.features,
                invalid_lengths,
            )

    @classmethod
    def tearDownClass(cls):

        del cls.lstm
        del cls.encoder
        del cls.clinical_model
        del cls.dataset
        del cls.training
        del cls.validation
        del cls.pipeline
        del cls.records
        del cls.batch

        gc.collect()


class TestInferenceIntegration(unittest.TestCase):
    """Integration tests for the inference interface."""

    @classmethod
    def setUpClass(cls):

        print("\n========== INFERENCE SETUP ==========")

        cls.config = ClinicalTrainingConfig(
            max_patients=150,
            batch_size=8,
            epochs=1,
        )

        (
            cls.dataset,
            cls.training,
            cls.validation,
        ) = create_patient_splits(
            cls.config
        )

        cls.pipeline = fit_clinical_pipeline(
            cls.dataset,
            cls.training,
            cls.config,
        )

        cls.clinical_model = ClinicalSepsisModel(
            input_dim=cls.pipeline.get_clinical_dimension(),
            config=cls.config,
        )

        cls.image_config = ImagingTrainingConfig(
            pretrained=True,
            freeze_backbone=True,
            batch_size=4,
        )

        cls.imaging_model = ImagingClassifier(
            cls.image_config
        )

        cls.image_dataset = NIHChestXrayDataset(
            root_dir="data/raw/nih_chestxray14",
            split="train_val",
            transform=None,
        )

        cls.patient = cls.validation[0]

        cls.image = cls.image_dataset[0]["image"]

        cls.predictor = SepsisPredictor(
            clinical_model=cls.clinical_model,
            clinical_pipeline=cls.pipeline,
            imaging_model=cls.imaging_model,
            image_preprocessor=ImagePreprocessor(
                image_size=224,
                augment=False,
            ),
            device="cpu",
            development_mode=True,
        )

    def test_01_predictor_status(self):

        status = self.predictor.get_status()

        self.assertTrue(
            status["clinical_model_loaded"]
        )

        self.assertTrue(
            status["imaging_model_loaded"]
        )

        self.assertFalse(
            status["multimodal_enabled"]
        )

        self.assertEqual(
            status["execution_mode"],
            "development",
        )

    def test_02_clinical_inference(self):

        response = self.predictor.predict_clinical(
            self.patient["features"]
        )

        self.assertEqual(
            response["modality"],
            "clinical",
        )

        self.assertEqual(
            response["observation_hours"],
            len(self.patient["features"]),
        )

        self.assertGreaterEqual(
            response["latest_probability"],
            0,
        )

        self.assertLessEqual(
            response["latest_probability"],
            1,
        )

        self.assertFalse(
            response["clinically_validated"]
        )

    def test_03_image_inference(self):

        response = self.predictor.predict_image(
            self.image
        )

        self.assertEqual(
            response["number_of_classes"],
            14,
        )

        self.assertEqual(
            len(response["finding_scores"]),
            14,
        )

        self.assertFalse(
            response["sepsis_prediction_available"]
        )

    def test_04_clinical_json_serialization(self):

        response = self.predictor.predict_clinical(
            self.patient["features"]
        )

        encoded = json.dumps(
            response,
            allow_nan=False,
        )

        restored = json.loads(encoded)

        self.assertEqual(
            response,
            restored,
        )

    def test_05_image_json_serialization(self):

        response = self.predictor.predict_image(
            self.image
        )

        encoded = json.dumps(
            response,
            allow_nan=False,
        )

        restored = json.loads(encoded)

        self.assertEqual(
            response,
            restored,
        )

    def test_06_multimodal_protection(self):

        with self.assertRaises(RuntimeError):

            self.predictor.predict_multimodal(
                self.patient["features"],
                self.image,
            )

    def test_07_multimodal_routing_protection(self):

        with self.assertRaises(RuntimeError):

            self.predictor.predict(
                mode="multimodal",
                clinical_features=self.patient["features"],
                image=self.image,
            )

    def test_08_invalid_prediction_mode(self):

        with self.assertRaises(ValueError):

            self.predictor.predict(
                mode="invalid"
            )

    def test_09_missing_clinical_model(self):

        predictor = SepsisPredictor(
            device="cpu"
        )

        with self.assertRaises(RuntimeError):

            predictor.predict_clinical(
                self.patient["features"]
            )

    def test_10_missing_imaging_model(self):

        predictor = SepsisPredictor(
            device="cpu"
        )

        with self.assertRaises(RuntimeError):

            predictor.predict_image(
                self.image
            )

    def test_11_invalid_clinical_input(self):

        invalid = self.patient[
            "features"
        ][:, :-1]

        with self.assertRaises(ValueError):

            self.predictor.predict_clinical(
                invalid
            )

    def test_12_invalid_image_ranking(self):

        with self.assertRaises(ValueError):

            self.predictor.predict_image(
                self.image,
                top_k=15,
            )

    def test_13_research_mode_protection(self):

        predictor = SepsisPredictor(
            clinical_model=self.clinical_model,
            clinical_pipeline=self.pipeline,
            imaging_model=self.imaging_model,
            device="cpu",
            development_mode=False,
        )

        with self.assertRaises(RuntimeError):

            predictor.predict_clinical(
                self.patient["features"]
            )

        with self.assertRaises(RuntimeError):

            predictor.predict_image(
                self.image
            )

    def test_14_missing_checkpoint(self):

        with tempfile.TemporaryDirectory() as directory:

            missing = (
                Path(directory) / "missing.pt"
            )

            with self.assertRaises(FileNotFoundError):

                self.predictor.load_imaging_checkpoint(
                    missing
                )

            with self.assertRaises(FileNotFoundError):

                self.predictor.load_clinical_checkpoint(
                    missing,
                    directory,
                )

    @classmethod
    def tearDownClass(cls):

        del cls.predictor
        del cls.clinical_model
        del cls.imaging_model
        del cls.pipeline
        del cls.dataset
        del cls.image_dataset
        del cls.training
        del cls.validation
        del cls.patient
        del cls.image

        gc.collect()


if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )