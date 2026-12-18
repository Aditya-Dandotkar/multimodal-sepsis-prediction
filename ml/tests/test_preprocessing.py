"""
Automated preprocessing regression tests.

Project:
Multimodal Sepsis Prediction Using Deep Learning
and Agentic AI.

Tests use authentic PhysioNet 2019 and
NIH ChestX-ray14 records.

No synthetic patient datasets are generated.
"""

from __future__ import annotations

import copy
import gc
import tempfile
import unittest

from pathlib import Path

import numpy as np
import torch

from PIL import Image

from ml.data.physionet_loader import (
    PhysioNetDataset,
)

from ml.data.nih_dataset import (
    NIHChestXrayDataset,
)

from ml.preprocessing.image_preprocessing import (
    ImagePreprocessor,
)

from ml.preprocessing.pipeline import (
    UnifiedPreprocessingPipeline,
    build_unified_pipeline,
)

from ml.training.train_icu import (
    ClinicalTrainingConfig,
    create_patient_splits,
    fit_clinical_pipeline,
)


class TestPhysioNetDataset(unittest.TestCase):
    """Verify authentic clinical dataset loading."""

    @classmethod
    def setUpClass(cls):

        print("\n========== PHYSIONET DATASET SETUP ==========")

        cls.dataset = PhysioNetDataset(
            root_dir="data/raw/physionet2019",
            source="A",
            max_patients=150,
        )

        if len(cls.dataset) < 150:

            raise RuntimeError(
                "At least 150 real PhysioNet patients "
                "are required."
            )

        cls.records = [
            cls.dataset[index]
            for index in range(30)
        ]

        cls.feature_names = list(
            cls.dataset.get_feature_names()
        )

        print("Available patients:", len(cls.dataset))
        print("Raw features:", len(cls.feature_names))

    def test_01_dataset_availability(self):

        self.assertGreaterEqual(
            len(self.dataset),
            150,
        )

    def test_02_feature_count(self):

        self.assertEqual(
            len(self.feature_names),
            40,
        )

    def test_03_unique_feature_names(self):

        self.assertEqual(
            len(set(self.feature_names)),
            40,
        )

    def test_04_required_clinical_features(self):

        required = {
            "HR",
            "O2Sat",
            "Temp",
            "SBP",
            "MAP",
            "DBP",
            "Resp",
            "EtCO2",
            "Age",
            "Gender",
            "ICULOS",
        }

        self.assertTrue(
            required.issubset(
                set(self.feature_names)
            )
        )

    def test_05_sepsis_label_exclusion(self):

        self.assertNotIn(
            "SepsisLabel",
            self.feature_names,
        )

    def test_06_record_structure(self):

        required = {
            "patient_id",
            "source",
            "features",
            "labels",
        }

        for record in self.records:

            self.assertTrue(
                required.issubset(record.keys())
            )

    def test_07_clinical_feature_shape(self):

        for record in self.records:

            features = np.asarray(
                record["features"]
            )

            self.assertEqual(
                features.ndim,
                2,
            )

            self.assertEqual(
                features.shape[1],
                40,
            )

            self.assertGreater(
                features.shape[0],
                0,
            )

    def test_08_binary_target_validation(self):

        for record in self.records:

            labels = np.asarray(
                record["labels"]
            ).reshape(-1)

            self.assertTrue(
                np.isin(
                    labels,
                    [0, 1],
                ).all()
            )

    def test_09_target_sequence_alignment(self):

        for record in self.records:

            features = np.asarray(
                record["features"]
            )

            labels = np.asarray(
                record["labels"]
            ).reshape(-1)

            self.assertEqual(
                len(features),
                len(labels),
            )

    def test_10_missing_value_preservation(self):

        missing = sum(
            int(
                np.isnan(
                    record["features"]
                ).sum()
            )
            for record in self.records
        )

        self.assertGreater(
            missing,
            0,
        )

    def test_11_no_infinite_values(self):

        for record in self.records:

            self.assertFalse(
                np.isinf(
                    record["features"]
                ).any()
            )

    def test_12_unique_patient_identifiers(self):

        identifiers = [
            record["patient_id"]
            for record in self.records
        ]

        self.assertEqual(
            len(identifiers),
            len(set(identifiers)),
        )

    def test_13_dataset_source(self):

        for record in self.records:

            self.assertEqual(
                record["source"],
                "A",
            )

    @classmethod
    def tearDownClass(cls):

        del cls.dataset
        del cls.records

        gc.collect()


class TestClinicalPreprocessing(unittest.TestCase):
    """Clinical preprocessing and feature engineering."""

    @classmethod
    def setUpClass(cls):

        print("\n========== CLINICAL PREPROCESSING SETUP ==========")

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

        cls.feature_names = list(
            cls.pipeline.get_clinical_feature_names()
        )

        cls.raw_feature_names = list(
            cls.dataset.get_feature_names()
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

        cls.patient = cls.records[0]

        cls.raw = cls.patient[
            "features"
        ].copy()

        print("Training patients:", len(cls.training))
        print("Validation patients:", len(cls.validation))
        print("Raw dimension:", len(cls.raw_feature_names))
        print("Final dimension:", len(cls.feature_names))

    def test_01_patient_isolation(self):

        training_ids = {
            item["patient_id"]
            for item in self.training
        }

        validation_ids = {
            item["patient_id"]
            for item in self.validation
        }

        self.assertEqual(
            len(training_ids & validation_ids),
            0,
        )

    def test_02_clinical_dimension(self):

        self.assertEqual(
            self.pipeline.get_clinical_dimension(),
            116,
        )

    def test_03_feature_names(self):

        self.assertEqual(
            len(self.feature_names),
            116,
        )

        self.assertEqual(
            len(set(self.feature_names)),
            116,
        )

    def test_04_raw_feature_preservation(self):

        for name in self.raw_feature_names:

            self.assertIn(
                name,
                self.feature_names,
            )

    def test_05_engineered_features(self):

        variables = [
            "HR",
            "O2Sat",
            "Temp",
            "SBP",
            "MAP",
            "Resp",
        ]

        suffixes = [
            "_delta_1h",
            "_mean_6h",
            "_std_6h",
        ]

        expected = [
            variable + suffix
            for variable in variables
            for suffix in suffixes
        ]

        self.assertEqual(
            len(expected),
            18,
        )

        for feature in expected:

            self.assertIn(
                feature,
                self.feature_names,
            )

    def test_06_target_leakage_protection(self):

        for feature in self.feature_names:

            self.assertNotIn(
                "sepsislabel",
                feature.lower(),
            )

    def test_07_observation_mask_count(self):

        masks = [
            name
            for name in self.feature_names
            if name.endswith("_observed")
        ]

        self.assertEqual(
            len(masks),
            58,
        )

    def test_08_observation_mask_binary(self):

        prepared = (
            self.pipeline.prepare_clinical_inference(
                self.raw
            )
        )

        features = prepared["features"][0]

        indices = [
            index
            for index, name in enumerate(
                self.feature_names
            )
            if name.endswith("_observed")
        ]

        self.assertEqual(
            len(indices),
            58,
        )

        masks = features[:, indices]

        self.assertTrue(
            (
                (masks == 0)
                | (masks == 1)
            ).all().item()
        )

    def test_09_raw_observation_masks(self):

        prepared = (
            self.pipeline.prepare_clinical_inference(
                self.raw
            )
        )

        features = prepared["features"][0]

        for index, name in enumerate(
            self.raw_feature_names
        ):

            mask_name = name + "_observed"

            self.assertIn(
                mask_name,
                self.feature_names,
            )

            mask_index = self.feature_names.index(
                mask_name
            )

            actual = (
                features[:, mask_index]
                .cpu()
                .numpy()
            )

            expected = (
                ~np.isnan(
                    self.raw[:, index]
                )
            ).astype(np.float32)

            np.testing.assert_array_equal(
                actual,
                expected,
            )

    def test_10_missing_value_handling(self):

        for record in self.records:

            prepared = (
                self.pipeline
                .prepare_clinical_inference(
                    record["features"]
                )
            )

            features = prepared["features"]

            self.assertTrue(
                torch.isfinite(features).all().item()
            )

            self.assertFalse(
                torch.isnan(features).any().item()
            )

    def test_11_input_preservation(self):

        original = self.raw.copy()

        self.pipeline.prepare_clinical_inference(
            self.raw
        )

        self.assertTrue(
            np.array_equal(
                self.raw,
                original,
                equal_nan=True,
            )
        )

    def test_12_target_preservation(self):

        for index, record in enumerate(
            self.records
        ):

            expected = np.asarray(
                record["labels"]
            ).reshape(-1)

            length = len(expected)

            actual = (
                self.batch["labels"]
                [index, :length]
                .cpu()
                .numpy()
            )

            np.testing.assert_array_equal(
                actual,
                expected,
            )

    def test_13_clinical_inference_shape(self):

        prepared = (
            self.pipeline.prepare_clinical_inference(
                self.raw
            )
        )

        expected = (
            1,
            len(self.raw),
            116,
        )

        self.assertEqual(
            tuple(prepared["features"].shape),
            expected,
        )

    def test_14_tensor_datatype(self):

        self.assertEqual(
            self.batch["features"].dtype,
            torch.float32,
        )

        self.assertEqual(
            self.batch["valid_mask"].dtype,
            torch.bool,
        )

        self.assertEqual(
            self.batch["lengths"].dtype,
            torch.long,
        )

    def test_15_deterministic_preprocessing(self):

        first = (
            self.pipeline.prepare_clinical_inference(
                self.raw
            )
        )

        second = (
            self.pipeline.prepare_clinical_inference(
                self.raw
            )
        )

        torch.testing.assert_close(
            first["features"],
            second["features"],
            atol=1e-6,
            rtol=1e-5,
        )

    def test_16_temporal_leakage_prevention(self):

        for record in self.records:

            raw = record["features"]

            complete = (
                self.pipeline
                .prepare_clinical_inference(
                    raw
                )
            )

            cutoffs = {
                1,
                min(6, len(raw)),
                max(1, len(raw) // 2),
            }

            for cutoff in cutoffs:

                prefix = (
                    self.pipeline
                    .prepare_clinical_inference(
                        raw[:cutoff]
                    )
                )

                torch.testing.assert_close(
                    complete["features"][:, :cutoff],
                    prefix["features"],
                    atol=1e-5,
                    rtol=1e-5,
                )

    def test_17_single_hour_preprocessing(self):

        prepared = (
            self.pipeline.prepare_clinical_inference(
                self.raw[:1]
            )
        )

        self.assertEqual(
            tuple(prepared["features"].shape),
            (1, 1, 116),
        )

        self.assertTrue(
            torch.isfinite(
                prepared["features"]
            ).all().item()
        )

    def test_18_batch_dimensions(self):

        maximum_length = max(
            len(record["features"])
            for record in self.records
        )

        self.assertEqual(
            tuple(self.batch["features"].shape),
            (8, maximum_length, 116),
        )

        self.assertEqual(
            tuple(self.batch["labels"].shape),
            (8, maximum_length),
        )

        self.assertEqual(
            tuple(self.batch["valid_mask"].shape),
            (8, maximum_length),
        )

    def test_19_sequence_lengths(self):

        actual = self.batch["lengths"].tolist()

        expected = [
            len(record["features"])
            for record in self.records
        ]

        self.assertEqual(
            actual,
            expected,
        )

    def test_20_padding_mask(self):

        mask = self.batch["valid_mask"]

        for index, record in enumerate(
            self.records
        ):

            length = len(record["features"])

            self.assertTrue(
                mask[index, :length].all().item()
            )

            self.assertFalse(
                mask[index, length:].any().item()
            )

    def test_21_feature_padding(self):

        features = self.batch["features"]

        mask = self.batch["valid_mask"]

        padded = features[~mask]

        self.assertGreater(
            padded.numel(),
            0,
        )

        self.assertTrue(
            torch.allclose(
                padded,
                torch.zeros_like(padded),
            )
        )

    def test_22_target_padding(self):

        labels = self.batch["labels"]

        mask = self.batch["valid_mask"]

        padded = labels[~mask]

        self.assertGreater(
            padded.numel(),
            0,
        )

        self.assertTrue(
            (padded == -1).all().item()
        )

    def test_23_valid_hour_count(self):

        expected = sum(
            len(record["features"])
            for record in self.records
        )

        actual = int(
            self.batch["valid_mask"].sum().item()
        )

        self.assertEqual(
            actual,
            expected,
        )

    def test_24_batch_inference_consistency(self):

        for index, record in enumerate(
            self.records
        ):

            raw = record["features"]

            individual = (
                self.pipeline
                .prepare_clinical_inference(
                    raw
                )
            )

            length = len(raw)

            batch_features = (
                self.batch["features"]
                [index, :length]
            )

            torch.testing.assert_close(
                batch_features,
                individual["features"][0],
                atol=1e-5,
                rtol=1e-5,
            )

    def test_25_validation_transformation_isolation(self):

        before = (
            self.pipeline.prepare_clinical_inference(
                self.raw
            )["features"].clone()
        )

        for record in self.validation:

            self.pipeline.prepare_clinical_inference(
                record["features"]
            )

        after = (
            self.pipeline.prepare_clinical_inference(
                self.raw
            )["features"]
        )

        torch.testing.assert_close(
            before,
            after,
            atol=1e-6,
            rtol=1e-5,
        )

    def test_26_unfitted_pipeline_protection(self):

        pipeline = build_unified_pipeline(
            feature_names=self.raw_feature_names
        )

        with self.assertRaises(
            (RuntimeError, ValueError)
        ):

            pipeline.prepare_clinical_inference(
                self.raw
            )

    def test_27_empty_clinical_batch(self):

        with self.assertRaises(
            (ValueError, RuntimeError)
        ):

            self.pipeline.prepare_clinical_batch(
                []
            )

    def test_28_invalid_feature_dimension(self):

        invalid = self.raw[:, :-1]

        with self.assertRaises(
            (ValueError, RuntimeError)
        ):

            self.pipeline.prepare_clinical_inference(
                invalid
            )

    def test_29_unlabelled_inference(self):

        raw = self.raw.copy()

        result = (
            self.pipeline.prepare_clinical_inference(
                raw
            )
        )

        self.assertIn(
            "features",
            result,
        )

        self.assertIn(
            "lengths",
            result,
        )

        self.assertEqual(
            int(result["lengths"][0]),
            len(raw),
        )

    def test_30_pipeline_serialization(self):

        original = (
            self.pipeline.prepare_clinical_inference(
                self.raw
            )
        )

        with tempfile.TemporaryDirectory() as directory:

            save_path = (
                Path(directory) / "preprocessing"
            )

            self.pipeline.save(save_path)

            restored = (
                UnifiedPreprocessingPipeline.load(
                    save_path
                )
            )

            restored_output = (
                restored.prepare_clinical_inference(
                    self.raw
                )
            )

            self.assertEqual(
                restored.get_clinical_dimension(),
                116,
            )

            self.assertEqual(
                list(
                    restored.get_clinical_feature_names()
                ),
                self.feature_names,
            )

            torch.testing.assert_close(
                original["features"],
                restored_output["features"],
                atol=1e-6,
                rtol=1e-5,
            )

    @classmethod
    def tearDownClass(cls):

        del cls.pipeline
        del cls.dataset
        del cls.training
        del cls.validation
        del cls.records
        del cls.batch
        del cls.patient
        del cls.raw

        gc.collect()


class TestImagePreprocessing(unittest.TestCase):
    """Verify NIH image loading and preprocessing."""

    @classmethod
    def setUpClass(cls):

        print("\n========== IMAGE PREPROCESSING SETUP ==========")

        cls.dataset = NIHChestXrayDataset(
            root_dir="data/raw/nih_chestxray14",
            split="train_val",
            transform=None,
        )

        cls.test_dataset = NIHChestXrayDataset(
            root_dir="data/raw/nih_chestxray14",
            split="test",
            transform=None,
        )

        if len(cls.dataset) < 4:

            raise RuntimeError(
                "At least four real NIH images are required."
            )

        cls.preprocessor = ImagePreprocessor(
            image_size=224,
            augment=False,
        )

        cls.samples = [
            cls.dataset[index]
            for index in range(4)
        ]

        cls.image = cls.samples[0]["image"]

        cls.image_path = cls.dataset.image_paths[
            cls.samples[0]["filename"]
        ]

        print(
            "Training and validation images:",
            len(cls.dataset),
        )

        print(
            "Test images:",
            len(cls.test_dataset),
        )

    def test_01_image_dataset_availability(self):

        self.assertGreater(
            len(self.dataset),
            0,
        )

        self.assertGreater(
            len(self.test_dataset),
            0,
        )

    def test_02_image_patient_isolation(self):

        training_patients = set(
            self.dataset.data["Patient ID"]
            .astype(str)
        )

        testing_patients = set(
            self.test_dataset.data["Patient ID"]
            .astype(str)
        )

        self.assertEqual(
            len(
                training_patients
                & testing_patients
            ),
            0,
        )

    def test_03_image_class_count(self):

        self.assertEqual(
            len(NIHChestXrayDataset.DISEASES),
            14,
        )

    def test_04_image_type(self):

        for sample in self.samples:

            self.assertIsInstance(
                sample["image"],
                Image.Image,
            )

    def test_05_rgb_conversion(self):

        for sample in self.samples:

            self.assertEqual(
                sample["image"].mode,
                "RGB",
            )

    def test_06_image_label_shape(self):

        for sample in self.samples:

            self.assertEqual(
                tuple(sample["labels"].shape),
                (14,),
            )

    def test_07_binary_image_labels(self):

        for sample in self.samples:

            labels = sample["labels"]

            self.assertTrue(
                (
                    (labels == 0)
                    | (labels == 1)
                ).all().item()
            )

    def test_08_image_resize(self):

        tensor = self.preprocessor(
            self.image
        )

        self.assertEqual(
            tuple(tensor.shape),
            (3, 224, 224),
        )

    def test_09_image_tensor_datatype(self):

        tensor = self.preprocessor(
            self.image
        )

        self.assertEqual(
            tensor.dtype,
            torch.float32,
        )

    def test_10_image_normalization(self):

        tensor = self.preprocessor(
            self.image
        )

        self.assertTrue(
            torch.isfinite(tensor).all().item()
        )

        self.assertGreater(
            float(tensor.std().item()),
            0,
        )

        self.assertGreaterEqual(
            float(tensor.min().item()),
            -3.0,
        )

        self.assertLessEqual(
            float(tensor.max().item()),
            3.0,
        )

    def test_11_deterministic_preprocessing(self):

        first = self.preprocessor(
            self.image
        )

        second = self.preprocessor(
            self.image
        )

        torch.testing.assert_close(
            first,
            second,
            atol=1e-6,
            rtol=1e-5,
        )

    def test_12_image_path_preprocessing(self):

        from_path = (
            self.preprocessor.preprocess_image(
                self.image_path
            )
        )

        from_image = self.preprocessor(
            self.image
        )

        torch.testing.assert_close(
            from_path,
            from_image,
            atol=1e-6,
            rtol=1e-5,
        )

    def test_13_image_inference_shape(self):

        tensor = (
            self.preprocessor.prepare_inference(
                self.image_path
            )
        )

        self.assertEqual(
            tuple(tensor.shape),
            (1, 3, 224, 224),
        )

    def test_14_image_batch_processing(self):

        batch = torch.stack(
            [
                self.preprocessor(sample["image"])
                for sample in self.samples
            ]
        )

        self.assertEqual(
            tuple(batch.shape),
            (4, 3, 224, 224),
        )

        self.assertTrue(
            torch.isfinite(batch).all().item()
        )

    def test_15_image_label_preservation(self):

        sample = self.samples[0]

        labels_before = sample[
            "labels"
        ].clone()

        self.preprocessor(
            sample["image"]
        )

        torch.testing.assert_close(
            labels_before,
            sample["labels"],
        )

    def test_16_original_image_preservation(self):

        before = np.asarray(
            self.image
        ).copy()

        self.preprocessor(
            self.image
        )

        after = np.asarray(
            self.image
        )

        np.testing.assert_array_equal(
            before,
            after,
        )

    def test_17_image_file_availability(self):

        for sample in self.samples:

            path = Path(
                self.dataset.image_paths[
                    sample["filename"]
                ]
            )

            self.assertTrue(
                path.is_file()
            )

            self.assertGreater(
                path.stat().st_size,
                0,
            )

    def test_18_image_integrity(self):

        for sample in self.samples:

            path = self.dataset.image_paths[
                sample["filename"]
            ]

            with Image.open(path) as image:

                image.verify()

    @classmethod
    def tearDownClass(cls):

        del cls.dataset
        del cls.test_dataset
        del cls.samples
        del cls.preprocessor
        del cls.image

        gc.collect()


if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )