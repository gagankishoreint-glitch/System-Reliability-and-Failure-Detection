
import json
import math

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


class InferenceError(Exception):
    """Raised when model loading or inference fails."""


class InferenceEngine:
    """
    Standalone inference engine for HDFS anomaly estimation.

    This class performs inference only.
    It does not train or modify model parameters.
    """

    SUPPORTED_ARTIFACT_VERSION = "1.0"

    def __init__(self, artifact):
        self.artifact = artifact

        self.features = artifact["features"]

        self.weights = np.asarray(
            artifact["model_parameters"]["weights"],
            dtype=np.float64,
        )

        self.intercept = float(
            artifact["model_parameters"]["intercept"]
        )

        self.means = np.asarray(
            artifact["preprocessing"]["means"],
            dtype=np.float64,
        )

        self.scales = np.asarray(
            artifact["preprocessing"]["scales"],
            dtype=np.float64,
        )

        self.threshold = float(
            artifact["decision_policy"]["threshold"]
        )

        self._validate_artifact()

        self.feature_indices = {
            name: index
            for index, name in enumerate(self.features)
        }

    @classmethod
    def from_file(cls, path):
        """
        Load an inference model from a JSON artifact.
        """

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {path}"
            )

        try:
            with path.open(
                "r",
                encoding="utf-8",
            ) as file:
                artifact = json.load(file)

        except json.JSONDecodeError as error:
            raise InferenceError(
                "Model artifact contains invalid JSON."
            ) from error

        return cls(artifact)

    def _validate_artifact(self):
        required_sections = {
            "artifact_version",
            "features",
            "preprocessing",
            "model_parameters",
            "decision_policy",
        }

        missing = required_sections - set(
            self.artifact
        )

        if missing:
            raise InferenceError(
                f"Missing artifact sections: {sorted(missing)}"
            )

        if (
            self.artifact["artifact_version"]
            != self.SUPPORTED_ARTIFACT_VERSION
        ):
            raise InferenceError(
                "Unsupported artifact version."
            )

        if not self.features:
            raise InferenceError(
                "Artifact has no features."
            )

        if len(set(self.features)) != len(self.features):
            raise InferenceError(
                "Artifact contains duplicate feature names."
            )

        feature_count = len(self.features)

        if not (
            len(self.weights)
            == len(self.means)
            == len(self.scales)
            == feature_count
        ):
            raise InferenceError(
                "Feature, weight, mean and scale dimensions differ."
            )

        arrays = (
            self.weights,
            self.means,
            self.scales,
        )

        if any(
            not np.all(np.isfinite(array))
            for array in arrays
        ):
            raise InferenceError(
                "Artifact contains non-finite model parameters."
            )

        if np.any(self.scales <= 0):
            raise InferenceError(
                "Feature scales must be positive."
            )

        if not math.isfinite(self.intercept):
            raise InferenceError(
                "Invalid model intercept."
            )

        if not (
            math.isfinite(self.threshold)
            and 0.0 <= self.threshold <= 1.0
        ):
            raise InferenceError(
                "Invalid classification threshold."
            )

    @staticmethod
    def _sigmoid(value):
        """
        Numerically stable logistic sigmoid.
        """

        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))

        exp_value = math.exp(value)

        return exp_value / (1.0 + exp_value)

    def _validate_input(self, sample):
        if not isinstance(sample, Mapping):
            raise InferenceError(
                "Input must be a feature-name/value mapping."
            )

        supplied = set(sample.keys())
        expected = set(self.features)

        missing = expected - supplied
        unexpected = supplied - expected

        if missing:
            raise InferenceError(
                f"Missing features: {sorted(missing)}"
            )

        if unexpected:
            raise InferenceError(
                f"Unexpected features: {sorted(unexpected)}"
            )

        values = []

        for feature in self.features:
            value = sample[feature]

            if isinstance(value, bool):
                raise InferenceError(
                    f"Boolean value is invalid for {feature}."
                )

            try:
                value = float(value)
            except (TypeError, ValueError) as error:
                raise InferenceError(
                    f"Invalid numeric value for {feature}."
                ) from error

            if not math.isfinite(value):
                raise InferenceError(
                    f"Non-finite value for {feature}."
                )

            if value < 0:
                raise InferenceError(
                    f"Negative event count for {feature}."
                )

            values.append(value)

        return np.asarray(
            values,
            dtype=np.float64,
        )

    def predict_one(self, sample):
        """
        Estimate the anomaly probability for one block.

        Returns the raw logistic probability and the
        threshold-based classification.
        """

        values = self._validate_input(sample)

        standardized = (
            values - self.means
        ) / self.scales

        logit = float(
            standardized @ self.weights
            + self.intercept
        )

        probability = self._sigmoid(logit)

        prediction = (
            "Anomaly"
            if probability >= self.threshold
            else "Normal"
        )

        return {
            "anomaly_probability": probability,
            "prediction": prediction,
            "threshold": self.threshold,
            "model_version": self.artifact.get(
                "model_version",
                "unknown",
            ),
        }

    def predict_many(self, samples):
        """
        Estimate anomaly probabilities for multiple blocks.
        """

        if not isinstance(samples, Sequence):
            raise InferenceError(
                "Batch input must be a sequence of mappings."
            )

        if isinstance(samples, (str, bytes)):
            raise InferenceError(
                "Batch input must contain feature mappings."
            )

        return [
            self.predict_one(sample)
            for sample in samples
        ]

    def get_model_info(self):
        """
        Return non-sensitive model metadata.
        """

        return {
            "model_name": self.artifact.get("model_name"),
            "model_version": self.artifact.get("model_version"),
            "feature_count": len(self.features),
            "threshold": self.threshold,
            "algorithm": self.artifact.get(
                "model_configuration", {}
            ).get("algorithm"),
            "calibration": self.artifact.get(
                "probability_output", {}
            ).get("calibration"),
        }
