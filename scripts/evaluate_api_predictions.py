
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

API_FILE = ROOT / "reports" / "api_predictions.ndjson"
LABEL_FILE = ROOT / "data" / "preprocessed" / "anomaly_label.csv"
MANIFEST_FILE = ROOT / "reports" / "block_level_holdout_manifest.csv"
REFERENCE_FILE = ROOT / "reports" / "block_level_evaluation_predictions.csv"
OUTPUT_FILE = ROOT / "reports" / "api_evaluation_validation.json"

PROBABILITY_TOLERANCE = 1e-8


def read_evaluation_manifest():
    evaluation_ids = {}

    with MANIFEST_FILE.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["partition"] != "evaluation":
                continue

            block_id = row["block_id"]

            if block_id in evaluation_ids:
                raise ValueError(f"Duplicate manifest ID: {block_id}")

            evaluation_ids[block_id] = row["actual_label"]

    return evaluation_ids


def read_ground_truth(evaluation_ids):
    labels = {}

    with LABEL_FILE.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            block_id = row["BlockId"]

            if block_id in evaluation_ids:
                labels[block_id] = row["Label"]

    return labels


def read_reference_predictions(evaluation_ids):
    predictions = {}

    with REFERENCE_FILE.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            block_id = row["block_id"]

            if block_id not in evaluation_ids:
                continue

            predictions[block_id] = float(row["raw_probability"])

    return predictions


def read_api_predictions(evaluation_ids):
    predictions = {}

    total_predictions = 0
    total_anomaly = 0
    total_normal = 0
    total_errors = 0
    summary = None

    with API_FILE.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            record_type = record.get("type")

            if record_type == "summary":
                summary = record
                continue

            if record_type == "error":
                total_errors += 1
                continue

            if record_type != "prediction":
                raise ValueError(
                    f"Unexpected record type on line {line_number}"
                )

            total_predictions += 1
            prediction = record["prediction"]

            if prediction == "Anomaly":
                total_anomaly += 1
            elif prediction == "Normal":
                total_normal += 1
            else:
                raise ValueError(
                    f"Unknown prediction class: {prediction}"
                )

            block_id = record["block_id"]

            if block_id not in evaluation_ids:
                continue

            if block_id in predictions:
                raise ValueError(
                    f"Duplicate API prediction: {block_id}"
                )

            probability = float(record["anomaly_probability"])

            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(
                    f"Invalid probability for {block_id}"
                )

            predictions[block_id] = {
                "probability": probability,
                "prediction": prediction,
                "threshold": float(record["threshold"]),
            }

    return {
        "predictions": predictions,
        "total_predictions": total_predictions,
        "total_anomaly": total_anomaly,
        "total_normal": total_normal,
        "total_errors": total_errors,
        "summary": summary,
    }


def calculate_average_precision(y, scores):
    """
    Average precision with expected contribution within tied
    score groups.

    This implementation matches the tie-corrected calculation
    used by src/experiments/run_block_level_evaluation.py.
    """

    ranked = sorted(
        zip(scores, y),
        key=lambda item: item[0],
        reverse=True,
    )

    total_positive = sum(y)

    if total_positive == 0:
        return 0.0

    cumulative_tp = 0
    cumulative_count = 0
    average_precision = 0.0

    start = 0

    while start < len(ranked):
        end = start + 1

        while (
            end < len(ranked)
            and ranked[end][0] == ranked[start][0]
        ):
            end += 1

        group_size = end - start

        group_positive = sum(
            label for _, label in ranked[start:end]
        )

        if group_positive:
            ranks = [
                float(position)
                for position in range(1, group_size + 1)
            ]

            expected_previous_positives = [
                (position - 1)
                * max(group_positive - 1, 0)
                / max(group_size - 1, 1)
                for position in ranks
            ]

            expected_precision = [
                (
                    cumulative_tp
                    + 1
                    + previous_positives
                )
                / (cumulative_count + position)
                for position, previous_positives
                in zip(ranks, expected_previous_positives)
            ]

            group_contribution = (
                group_positive
                / group_size
                * sum(expected_precision)
            )

            average_precision += (
                group_contribution / total_positive
            )

        cumulative_tp += group_positive
        cumulative_count += group_size
        start = end

    return average_precision


def calculate_metrics(actual, predicted, probabilities):
    tp = sum(
        a == 1 and p == 1
        for a, p in zip(actual, predicted)
    )

    fp = sum(
        a == 0 and p == 1
        for a, p in zip(actual, predicted)
    )

    tn = sum(
        a == 0 and p == 0
        for a, p in zip(actual, predicted)
    )

    fn = sum(
        a == 1 and p == 0
        for a, p in zip(actual, predicted)
    )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    brier = sum(
        (probability - label) ** 2
        for probability, label in zip(probabilities, actual)
    ) / len(actual)

    epsilon = 1e-15

    log_loss = -sum(
        label * math.log(max(probability, epsilon))
        + (1 - label) * math.log(max(1 - probability, epsilon))
        for probability, label in zip(probabilities, actual)
    ) / len(actual)

    average_precision = calculate_average_precision(
        actual,
        probabilities,
    )

    return {
        "confusion_matrix": {
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
        },
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier_score": brier,
        "log_loss": log_loss,
        "average_precision": average_precision,
    }


def main():
    print("Loading evaluation partition...")

    evaluation_labels = read_evaluation_manifest()

    print(f"Evaluation blocks in manifest: {len(evaluation_labels)}")

    if not evaluation_labels:
        raise ValueError("No evaluation blocks found.")

    print("Checking ground-truth labels...")

    ground_truth = read_ground_truth(evaluation_labels)

    if set(ground_truth) != set(evaluation_labels):
        raise ValueError("Ground-truth IDs do not match evaluation IDs.")

    for block_id, manifest_label in evaluation_labels.items():
        if ground_truth[block_id] != manifest_label:
            raise ValueError(
                f"Label mismatch between manifest and label file: {block_id}"
            )

    print("Loading reference evaluation predictions...")

    reference = read_reference_predictions(evaluation_labels)

    print("Reading API prediction stream...")

    api_data = read_api_predictions(evaluation_labels)
    api_predictions = api_data["predictions"]

    summary = api_data["summary"]

    if summary is None:
        raise ValueError("API output has no final summary record.")

    if summary.get("status") != "completed":
        raise ValueError(f"API processing did not complete: {summary}")

    if api_data["total_errors"] != 0:
        raise ValueError("API output contains error records.")

    if api_data["total_predictions"] != summary["blocks_processed"]:
        raise ValueError("Prediction count does not match API summary.")

    expected_ids = set(evaluation_labels)

    if set(api_predictions) != expected_ids:
        missing = expected_ids - set(api_predictions)
        extra = set(api_predictions) - expected_ids

        raise ValueError(
            f"API evaluation ID mismatch. "
            f"Missing: {len(missing)}, extra: {len(extra)}"
        )

    if set(reference) != expected_ids:
        raise ValueError(
            "Reference predictions do not cover the complete evaluation set."
        )

    ordered_ids = sorted(expected_ids)

    actual = []
    predicted = []
    probabilities = []

    max_probability_difference = 0.0
    probability_mismatches = 0
    classification_mismatches = 0
    threshold_values = set()

    for block_id in ordered_ids:
        label = ground_truth[block_id]
        api_result = api_predictions[block_id]

        if label not in {"Normal", "Anomaly"}:
            raise ValueError(f"Unknown ground-truth label: {label}")

        actual_value = 1 if label == "Anomaly" else 0
        probability = api_result["probability"]
        prediction = api_result["prediction"]
        threshold = api_result["threshold"]

        expected_prediction = (
            "Anomaly" if probability >= threshold else "Normal"
        )

        if prediction != expected_prediction:
            classification_mismatches += 1

        difference = abs(
            probability - reference[block_id]
        )

        max_probability_difference = max(
            max_probability_difference,
            difference,
        )

        if difference > PROBABILITY_TOLERANCE:
            probability_mismatches += 1

        threshold_values.add(threshold)

        actual.append(actual_value)
        predicted.append(1 if prediction == "Anomaly" else 0)
        probabilities.append(probability)

    if len(threshold_values) != 1:
        raise ValueError(
            f"Inconsistent thresholds in API output: {threshold_values}"
        )

    threshold = next(iter(threshold_values))

    metrics = calculate_metrics(
        actual,
        predicted,
        probabilities,
    )

    result = {
        "validation_status": (
            "PASS"
            if probability_mismatches == 0
            and classification_mismatches == 0
            else "CHECK"
        ),
        "api_summary": {
            "status": summary["status"],
            "blocks_processed": summary["blocks_processed"],
            "bytes_received": summary["bytes_received"],
            "total_prediction_records": api_data["total_predictions"],
            "predicted_anomaly": api_data["total_anomaly"],
            "predicted_normal": api_data["total_normal"],
            "error_records": api_data["total_errors"],
        },
        "evaluation": {
            "blocks": len(actual),
            "actual_anomaly": sum(actual),
            "actual_normal": len(actual) - sum(actual),
            "threshold": threshold,
            **metrics,
        },
        "reference_comparison": {
            "probability_tolerance": PROBABILITY_TOLERANCE,
            "probability_mismatches": probability_mismatches,
            "classification_mismatches": classification_mismatches,
            "max_absolute_probability_difference": (
                max_probability_difference
            ),
        },
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print("\n========== API EVALUATION ==========")
    print(f"Validation status: {result['validation_status']}")
    print(f"Evaluation blocks: {len(actual)}")
    print(f"Threshold: {threshold:.12f}")

    print("\nConfusion matrix:")

    for name, value in metrics["confusion_matrix"].items():
        print(f"  {name}: {value}")

    print("\nMetrics:")

    for name in (
        "precision",
        "recall",
        "f1",
        "brier_score",
        "log_loss",
        "average_precision",
    ):
        print(f"  {name}: {metrics[name]:.10f}")

    print("\nReference comparison:")
    print(f"  Probability mismatches: {probability_mismatches}")
    print(f"  Classification mismatches: {classification_mismatches}")

    print(
        "  Maximum absolute probability difference: "
        f"{max_probability_difference:.12g}"
    )

    print(f"\nFull report saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
