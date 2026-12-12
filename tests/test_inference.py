
import csv
import math
import unittest

from pathlib import Path

from src.models.inference import (
    InferenceEngine,
    InferenceError,
)


ARTIFACT = Path(
    "models/artifacts/hdfs_logistic_v1.json"
)

DATASET = Path(
    "data/processed/hdfs_block_dataset.csv"
)

PREDICTIONS = Path(
    "reports/block_level_evaluation_predictions.csv"
)


class TestInferenceEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = InferenceEngine.from_file(ARTIFACT)

    def make_valid_sample(self):
        """
        Build a valid feature sample from the dataset.
        """

        with DATASET.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:

            row = next(csv.DictReader(file))

        return {
            feature: float(row[feature])
            for feature in self.engine.features
        }

    # -----------------------------------------------------
    # 1. ARTIFACT LOADING
    # -----------------------------------------------------

    def test_model_artifact_loads(self):
        self.assertEqual(
            len(self.engine.features),
            26,
        )

        self.assertEqual(
            self.engine.artifact["model_version"],
            "1.0.0",
        )

        self.assertAlmostEqual(
            self.engine.threshold,
            0.2244212418383229,
            places=12,
        )

    # -----------------------------------------------------
    # 2. BASIC INFERENCE
    # -----------------------------------------------------

    def test_single_prediction(self):
        sample = self.make_valid_sample()

        result = self.engine.predict_one(sample)

        self.assertIn(
            result["prediction"],
            {"Normal", "Anomaly"},
        )

        self.assertGreaterEqual(
            result["anomaly_probability"],
            0.0,
        )

        self.assertLessEqual(
            result["anomaly_probability"],
            1.0,
        )

        self.assertTrue(
            math.isfinite(
                result["anomaly_probability"]
            )
        )

    # -----------------------------------------------------
    # 3. INPUT VALIDATION
    # -----------------------------------------------------

    def test_missing_feature_is_rejected(self):
        sample = self.make_valid_sample()

        sample.pop(self.engine.features[0])

        with self.assertRaises(InferenceError):
            self.engine.predict_one(sample)

    def test_unexpected_feature_is_rejected(self):
        sample = self.make_valid_sample()

        sample["unexpected_feature"] = 10

        with self.assertRaises(InferenceError):
            self.engine.predict_one(sample)

    def test_negative_feature_is_rejected(self):
        sample = self.make_valid_sample()

        sample[self.engine.features[0]] = -1

        with self.assertRaises(InferenceError):
            self.engine.predict_one(sample)

    def test_nan_is_rejected(self):
        sample = self.make_valid_sample()

        sample[self.engine.features[0]] = float("nan")

        with self.assertRaises(InferenceError):
            self.engine.predict_one(sample)

    def test_infinity_is_rejected(self):
        sample = self.make_valid_sample()

        sample[self.engine.features[0]] = float("inf")

        with self.assertRaises(InferenceError):
            self.engine.predict_one(sample)

    def test_boolean_is_rejected(self):
        sample = self.make_valid_sample()

        sample[self.engine.features[0]] = True

        with self.assertRaises(InferenceError):
            self.engine.predict_one(sample)

    # -----------------------------------------------------
    # 4. BATCH CONSISTENCY
    # -----------------------------------------------------

    def test_batch_matches_individual_predictions(self):
        sample = self.make_valid_sample()

        samples = [
            sample,
            sample,
            sample,
        ]

        batch_results = self.engine.predict_many(
            samples
        )

        individual_results = [
            self.engine.predict_one(item)
            for item in samples
        ]

        self.assertEqual(
            len(batch_results),
            len(individual_results),
        )

        for batch, individual in zip(
            batch_results,
            individual_results,
        ):
            self.assertAlmostEqual(
                batch["anomaly_probability"],
                individual["anomaly_probability"],
                places=12,
            )

            self.assertEqual(
                batch["prediction"],
                individual["prediction"],
            )

    # -----------------------------------------------------
    # 5. RESEARCH PREDICTION PARITY
    # -----------------------------------------------------

    def test_inference_matches_research_predictions(self):
        """
        Compare standalone inference against the probabilities
        saved by the original research evaluation.

        All evaluation blocks are checked.
        """

        with PREDICTIONS.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:

            prediction_reader = csv.DictReader(file)

            expected = {
                row["block_id"]: row
                for row in prediction_reader
            }

        self.assertGreater(
            len(expected),
            0,
            "No research predictions found.",
        )

        checked = 0

        with DATASET.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:
                block_id = row["block_id"]

                if block_id not in expected:
                    continue

                sample = {
                    feature: float(row[feature])
                    for feature in self.engine.features
                }

                actual = self.engine.predict_one(
                    sample
                )

                recorded = expected[block_id]

                expected_probability = float(
                    recorded["raw_probability"]
                )

                self.assertAlmostEqual(
                    actual["anomaly_probability"],
                    expected_probability,
                    delta=1e-10,
                    msg=(
                        f"Probability mismatch for "
                        f"{block_id}"
                    ),
                )

                expected_label = recorded["actual_label"]

                self.assertEqual(
                    row["label"],
                    expected_label,
                )

                checked += 1

        self.assertEqual(
            checked,
            len(expected),
            "Not all saved evaluation predictions were checked.",
        )

        print(
            f"\nVerified prediction parity for "
            f"{checked:,} evaluation blocks."
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
