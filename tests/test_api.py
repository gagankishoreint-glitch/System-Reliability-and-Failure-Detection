
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.main import app


class TestInferenceAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

        cls.engine = app.state.engine

        cls.valid_features = {
            feature: 0
            for feature in cls.engine.features
        }

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)

    def test_health(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["model_loaded"])

    def test_model_info(self):
        response = self.client.get("/model/info")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["feature_count"], 26
        )

    def test_single_prediction(self):
        response = self.client.post(
            "/predict",
            json={"features": self.valid_features},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            "anomaly_probability",
            response.json(),
        )

    def test_batch_prediction(self):
        response = self.client.post(
            "/predict/batch",
            json={
                "samples": [
                    self.valid_features,
                    self.valid_features,
                ]
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], 2)

    def test_missing_features(self):
        response = self.client.post(
            "/predict",
            json={"features": {"event_receiving_block": 1}},
        )

        self.assertEqual(response.status_code, 422)

    def test_unexpected_features(self):
        features = self.valid_features.copy()
        features["unexpected_feature"] = 1

        response = self.client.post(
            "/predict",
            json={"features": features},
        )

        self.assertEqual(response.status_code, 422)

    def test_negative_value(self):
        features = self.valid_features.copy()
        features["event_receiving_block"] = -1

        response = self.client.post(
            "/predict",
            json={"features": features},
        )

        self.assertEqual(response.status_code, 422)

    def test_boolean_value(self):
        features = self.valid_features.copy()
        features["event_receiving_block"] = True

        response = self.client.post(
            "/predict",
            json={"features": features},
        )

        self.assertEqual(response.status_code, 422)

    def test_batch_size_limit(self):
        response = self.client.post(
            "/predict/batch",
            json={
                "samples": [
                    self.valid_features
                    for _ in range(1001)
                ]
            },
        )

        self.assertEqual(response.status_code, 422)

    # --------------------------------------------------
    # Raw-log endpoint tests
    # --------------------------------------------------

    def test_raw_log_upload_success(self):
        def fake_feature_extractor(path):
            yield "blk_test_001", self.valid_features
            yield "blk_test_002", self.valid_features

        with patch(
            "src.api.main.iter_log_features",
            side_effect=fake_feature_extractor,
        ):
            response = self.client.post(
                "/predict/log",
                content=b"sample HDFS log content",
                headers={"Content-Type": "text/plain"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            "application/x-ndjson",
            response.headers["content-type"],
        )

        records = [
            json.loads(line)
            for line in response.text.splitlines()
        ]

        predictions = [
            record
            for record in records
            if record["type"] == "prediction"
        ]

        summary = records[-1]

        self.assertEqual(len(predictions), 2)
        self.assertEqual(
            predictions[0]["block_id"],
            "blk_test_001",
        )
        self.assertEqual(
            predictions[1]["block_id"],
            "blk_test_002",
        )
        self.assertEqual(summary["type"], "summary")
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["blocks_processed"], 2)

    def test_empty_raw_log_rejected(self):
        response = self.client.post(
            "/predict/log",
            content=b"",
            headers={"Content-Type": "text/plain"},
        )

        self.assertEqual(response.status_code, 400)

    def test_oversized_raw_log_rejected(self):
        with patch(
            "src.api.main.MAX_LOG_UPLOAD_BYTES",
            10,
        ):
            response = self.client.post(
                "/predict/log",
                content=b"This upload is too large.",
                headers={"Content-Type": "text/plain"},
            )

        self.assertEqual(response.status_code, 413)

    def test_raw_log_processing_failure(self):
        def failing_extractor(path):
            raise RuntimeError("Simulated parser failure")
            yield

        with patch(
            "src.api.main.iter_log_features",
            side_effect=failing_extractor,
        ):
            response = self.client.post(
                "/predict/log",
                content=b"sample HDFS log content",
                headers={"Content-Type": "text/plain"},
            )

        self.assertEqual(response.status_code, 200)

        records = [
            json.loads(line)
            for line in response.text.splitlines()
        ]

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["type"], "error")
        self.assertEqual(records[0]["status"], "failed")
        self.assertEqual(records[0]["blocks_processed"], 0)

    def test_raw_log_temporary_file_cleanup(self):
        captured_paths = []

        def fake_feature_extractor(path):
            captured_paths.append(Path(path))
            yield "blk_cleanup_test", self.valid_features

        with patch(
            "src.api.main.iter_log_features",
            side_effect=fake_feature_extractor,
        ):
            response = self.client.post(
                "/predict/log",
                content=b"sample HDFS log content",
                headers={"Content-Type": "text/plain"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(captured_paths), 1)

        self.assertFalse(
            captured_paths[0].exists(),
            "Temporary upload file was not removed.",
        )


if __name__ == "__main__":
    unittest.main()
