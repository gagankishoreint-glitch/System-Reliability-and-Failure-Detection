
import json
from datetime import datetime, timezone
from pathlib import Path

from src.experiments.run_block_level_evaluation import (
    load_manifest,
    load_dataset,
    train_logistic_regression,
)

ARTIFACT_PATH = Path(
    "models/artifacts/hdfs_logistic_v1.json"
)

MANIFEST_PATH = Path(
    "reports/block_level_holdout_manifest.csv"
)

THRESHOLD = 0.2244212418383229


def main():
    print("--- LOADING TRAINING DATA ---")

    manifest = load_manifest()

    arrays, _, _, feature_columns = load_dataset(
        manifest
    )

    train = arrays["train"]

    print("\n--- TRAINING FINAL INFERENCE MODEL ---")

    model = train_logistic_regression(
        train["X"],
        train["y"],
    )

    artifact = {
        "artifact_version": "1.0",
        "model_name": "hdfs_logistic_regression",
        "model_version": "1.0.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "research_context": {
            "dataset": "LogHub HDFS_v1",
            "evaluation_protocol": "block_level_holdout",
            "training_manifest": str(MANIFEST_PATH),
            "training_rows": int(len(train["y"])),
            "training_anomalies": int(train["y"].sum()),
            "training_normal": int(
                len(train["y"]) - train["y"].sum()
            ),
            "feature_count": len(feature_columns),
        },

        "model_configuration": {
            "algorithm": "logistic_regression",
            "optimizer": "Adam",
            "learning_rate": 0.01,
            "epochs": 12,
            "batch_size": 4096,
            "l2": 0.001,
            "random_seed": 42,
        },

        "features": feature_columns,

        "preprocessing": {
            "method": "standard_scaling",
            "means": model["means"].tolist(),
            "scales": model["scales"].tolist(),
            "zero_variance_scale_replacement": 1.0,
        },

        "model_parameters": {
            "weights": model["weights"].tolist(),
            "intercept": float(model["bias"]),
        },

        "decision_policy": {
            "threshold": THRESHOLD,
            "positive_class": "Anomaly",
            "negative_class": "Normal",
            "selection_method": "maximum_calibration_f1",
        },

        "probability_output": {
            "calibration": "none",
            "interpretation": (
                "Raw logistic regression probability; "
                "not a guarantee of real-world failure probability."
            ),
        },
    }

    if len(artifact["features"]) != len(
        artifact["model_parameters"]["weights"]
    ):
        raise ValueError(
            "Feature and weight dimensions do not match."
        )

    if len(artifact["features"]) != len(
        artifact["preprocessing"]["means"]
    ):
        raise ValueError(
            "Feature and mean dimensions do not match."
        )

    if len(artifact["features"]) != len(
        artifact["preprocessing"]["scales"]
    ):
        raise ValueError(
            "Feature and scale dimensions do not match."
        )

    if any(
        scale <= 0
        for scale in artifact["preprocessing"]["scales"]
    ):
        raise ValueError(
            "All scaling values must be positive."
        )

    ARTIFACT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with ARTIFACT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            artifact,
            file,
            indent=2,
            allow_nan=False,
        )

    print("\n--- ARTIFACT VALIDATION ---")
    print("Feature count:", len(feature_columns))
    print("Weight count:", len(model["weights"]))
    print("Intercept:", model["bias"])
    print("Decision threshold:", THRESHOLD)

    print("\n--- ARTIFACT EXPORTED ---")
    print(ARTIFACT_PATH)


if __name__ == "__main__":
    main()
