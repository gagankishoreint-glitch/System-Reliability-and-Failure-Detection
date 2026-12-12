
import csv
from pathlib import Path

import numpy as np

from src.experiments.run_block_level_evaluation import (
    load_manifest,
    load_dataset,
    train_logistic_regression,
    predict_logistic,
    classification_metrics,
)

OUTPUT = Path("reports/threshold_selection_results.csv")
PREDICTIONS_OUTPUT = Path(
    "reports/threshold_evaluation_predictions.csv"
)


def select_threshold(y, probabilities):
    """
    Select the threshold that maximizes F1.

    This function uses calibration labels only.
    It evaluates every distinct predicted probability.
    Ties are resolved by higher precision, then higher threshold.
    """

    order = np.argsort(probabilities, kind="mergesort")

    sorted_probabilities = probabilities[order]
    sorted_labels = y[order].astype(np.int64)

    cumulative_positives = np.concatenate([
        np.array([0], dtype=np.int64),
        np.cumsum(sorted_labels),
    ])

    thresholds = np.unique(sorted_probabilities)

    # Include a threshold that predicts no positive cases.
    thresholds = np.append(
        thresholds,
        np.nextafter(
            sorted_probabilities[-1],
            np.inf,
        ),
    )

    indices = np.searchsorted(
        sorted_probabilities,
        thresholds,
        side="left",
    )

    total_positives = int(np.sum(y))

    tp = total_positives - cumulative_positives[indices]
    predicted_positive = len(y) - indices
    fp = predicted_positive - tp
    fn = total_positives - tp

    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros(len(thresholds), dtype=float),
        where=(tp + fp) != 0,
    )

    recall = np.divide(
        tp,
        total_positives,
        out=np.zeros(len(thresholds), dtype=float),
        where=total_positives != 0,
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(thresholds), dtype=float),
        where=(precision + recall) != 0,
    )

    # Highest F1, then highest precision, then highest threshold.
    best_index = max(
        range(len(thresholds)),
        key=lambda i: (
            f1[i],
            precision[i],
            thresholds[i],
        ),
    )

    return {
        "threshold": float(thresholds[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "f1": float(f1[best_index]),
        "tp": int(tp[best_index]),
        "fp": int(fp[best_index]),
        "fn": int(fn[best_index]),
    }


def evaluate_at_threshold(y, probabilities, threshold):
    predictions = (
        probabilities >= threshold
    ).astype(np.int8)

    metrics = classification_metrics(
        y,
        probabilities,
        threshold=threshold,
    )

    metrics["threshold"] = float(threshold)

    return metrics, predictions


def main():
    print("--- LOADING DATA ---")

    manifest = load_manifest()

    arrays, ids, signatures, feature_columns = (
        load_dataset(manifest)
    )

    train = arrays["train"]
    calibration = arrays["calibration"]
    evaluation = arrays["evaluation"]

    print("\n--- TRAINING LOGISTIC REGRESSION ---")

    model = train_logistic_regression(
        train["X"],
        train["y"],
    )

    print("\n--- CALIBRATION PARTITION ---")

    calibration_probabilities = predict_logistic(
        model,
        calibration["X"],
    )

    selected = select_threshold(
        calibration["y"],
        calibration_probabilities,
    )

    selected_threshold = selected["threshold"]

    print("\nSELECTED THRESHOLD")
    print(f"Threshold: {selected_threshold:.12f}")
    print(f"Precision: {selected['precision']:.6f}")
    print(f"Recall: {selected['recall']:.6f}")
    print(f"F1: {selected['f1']:.6f}")
    print(f"TP: {selected['tp']}")
    print(f"FP: {selected['fp']}")
    print(f"FN: {selected['fn']}")

    calibration_default, _ = evaluate_at_threshold(
        calibration["y"],
        calibration_probabilities,
        0.5,
    )

    print("\nCalibration F1 at threshold 0.5:")
    print(f"{calibration_default['f1']:.6f}")

    print("\n--- EVALUATION PARTITION ---")

    evaluation_probabilities = predict_logistic(
        model,
        evaluation["X"],
    )

    # The evaluation labels are used only after the threshold
    # has already been selected and frozen.
    evaluation_default, default_predictions = (
        evaluate_at_threshold(
            evaluation["y"],
            evaluation_probabilities,
            0.5,
        )
    )

    evaluation_selected, selected_predictions = (
        evaluate_at_threshold(
            evaluation["y"],
            evaluation_probabilities,
            selected_threshold,
        )
    )

    print("\nEVALUATION AT THRESHOLD 0.5")

    for key, value in evaluation_default.items():
        print(f"{key}: {value}")

    print("\nEVALUATION AT SELECTED THRESHOLD")

    for key, value in evaluation_selected.items():
        print(f"{key}: {value}")

    # Save a compact comparison of both policies.
    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    for policy, metrics in (
        ("default_0.5", evaluation_default),
        ("calibration_selected", evaluation_selected),
    ):
        for metric, value in metrics.items():
            rows.append({
                "policy": policy,
                "metric": metric,
                "value": value,
            })

    with OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["policy", "metric", "value"],
        )
        writer.writeheader()
        writer.writerows(rows)

    # Save evaluation predictions, not calibration predictions.
    with PREDICTIONS_OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "block_id",
            "actual_label",
            "signature_hash",
            "raw_probability",
            "prediction_at_0_5",
            "prediction_at_selected_threshold",
            "selected_threshold",
        ])

        for index, block_id in enumerate(ids["evaluation"]):
            writer.writerow([
                block_id,
                "Anomaly" if evaluation["y"][index] == 1 else "Normal",
                signatures["evaluation"][index],
                f"{evaluation_probabilities[index]:.12f}",
                int(default_predictions[index]),
                int(selected_predictions[index]),
                f"{selected_threshold:.12f}",
            ])

    print("\n--- OUTPUT FILES ---")
    print(OUTPUT)
    print(PREDICTIONS_OUTPUT)

    print("\nTHRESHOLD SELECTION COMPLETED")


if __name__ == "__main__":
    main()
