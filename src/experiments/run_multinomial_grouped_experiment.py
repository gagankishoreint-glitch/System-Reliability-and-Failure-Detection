"""Grouped Multinomial Naive Bayes experiment.

Reconstructed from the surviving Python 3.14 bytecode.

Safe default:
    python -m src.experiments.run_multinomial_grouped_experiment

This recomputes the deterministic signature split and audits it against the
existing prediction files. It does not train a model or write any files.

To run the model:
    python -m src.experiments.run_multinomial_grouped_experiment --run-model

If the existing prediction files should be replaced, explicitly add:
    --overwrite
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

from src.models.multinomial_naive_bayes import MultinomialNaiveBayes


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data/processed/hdfs_block_dataset.csv"
OUTPUT_DIR = ROOT / "reports"
VALIDATION_PREDICTIONS_FILE = (
    OUTPUT_DIR / "multinomial_grouped_validation_predictions.csv"
)
TEST_PREDICTIONS_FILE = OUTPUT_DIR / "multinomial_grouped_test_predictions.csv"

ALPHA = 1.0
THRESHOLD = 0.5
EXPECTED_ROWS = 575_061
EXPECTED_FEATURES = 26

EXPECTED_SPLIT_COUNTS = {
    "train": {"Normal": 422_289, "Anomaly": 11_786, "signatures": 29},
    "validation": {"Normal": 74_253, "Anomaly": 2_526, "signatures": 28},
    "test": {"Normal": 61_681, "Anomaly": 2_526, "signatures": 35},
}


def get_feature_columns(columns: list[str]) -> list[str]:
    """Select event-count predictors, excluding uncertain catch-all fields."""
    excluded = {"event_unclassified", "event_other_event"}
    return [
        column
        for column in columns
        if column.startswith("event_") and column not in excluded
    ]


def make_signature(
    row: dict[str, str], feature_columns: list[str]
) -> tuple[int, ...]:
    """Represent event presence/absence as an integer binary tuple."""
    return tuple(
        1 if int(row[column]) > 0 else 0
        for column in feature_columns
    )


def make_count_vector(
    row: dict[str, str], feature_columns: list[str]
) -> tuple[int, ...]:
    """Represent the original event frequencies as an integer tuple."""
    return tuple(int(row[column]) for column in feature_columns)


def stable_key(signature: tuple[int, ...]) -> bytes:
    """Deterministic tie-break key used by the original split algorithm."""
    value = ",".join(map(str, signature)).encode("utf-8")
    return hashlib.blake2b(value, digest_size=8).digest()


def assign_groups(
    groups: dict[tuple[int, ...], dict[str, int]],
) -> tuple[dict[tuple[int, ...], str], dict[str, dict[str, int]]]:
    """Greedily assign whole signatures to train/validation/test.

    The objective is the sum of squared, class-normalized deviations from
    the target Normal and Anomaly counts in all three partitions.
    """
    total_normal = sum(counts["Normal"] for counts in groups.values())
    total_anomaly = sum(counts["Anomaly"] for counts in groups.values())

    if total_normal == 0 or total_anomaly == 0:
        raise ValueError("Both classes must be present to assign grouped splits.")

    targets = {
        "train": (0.70 * total_normal, 0.70 * total_anomaly),
        "validation": (0.15 * total_normal, 0.15 * total_anomaly),
        "test": (0.15 * total_normal, 0.15 * total_anomaly),
    }

    assigned_counts = {
        split: {"Normal": 0, "Anomaly": 0}
        for split in targets
    }

    ordered_groups = sorted(
        groups,
        key=lambda signature: (
            -(groups[signature]["Normal"] + groups[signature]["Anomaly"]),
            stable_key(signature),
        ),
    )

    assignment: dict[tuple[int, ...], str] = {}

    for signature in ordered_groups:
        normal = groups[signature]["Normal"]
        anomaly = groups[signature]["Anomaly"]

        best_split = None
        best_score = float("inf")

        for split in ("train", "validation", "test"):
            score = 0.0

            for candidate in targets:
                normal_count = assigned_counts[candidate]["Normal"]
                anomaly_count = assigned_counts[candidate]["Anomaly"]

                if candidate == split:
                    normal_count += normal
                    anomaly_count += anomaly

                target_normal, target_anomaly = targets[candidate]

                score += ((normal_count - target_normal) / total_normal) ** 2
                score += ((anomaly_count - target_anomaly) / total_anomaly) ** 2

            if score < best_score:
                best_score = score
                best_split = split

        if best_split is None:
            raise RuntimeError(f"Could not assign signature {signature!r}")

        assignment[signature] = best_split
        assigned_counts[best_split]["Normal"] += normal
        assigned_counts[best_split]["Anomaly"] += anomaly

    return assignment, assigned_counts


def calculate_average_precision(
    records: list[tuple[str, float]],
) -> float:
    """Calculate average precision while grouping identical probability scores."""
    positives = sum(actual == "Anomaly" for actual, _ in records)
    if positives == 0:
        return 0.0

    grouped_scores = defaultdict(lambda: {"positive": 0, "negative": 0})

    for actual, probability in records:
        if actual == "Anomaly":
            grouped_scores[probability]["positive"] += 1
        else:
            grouped_scores[probability]["negative"] += 1

    cumulative_tp = 0
    cumulative_fp = 0
    average_precision = 0.0

    for probability in sorted(grouped_scores, reverse=True):
        group = grouped_scores[probability]
        cumulative_tp += group["positive"]
        cumulative_fp += group["negative"]

        precision = cumulative_tp / (cumulative_tp + cumulative_fp)
        recall_increment = group["positive"] / positives
        average_precision += precision * recall_increment

    return average_precision


def calculate_metrics(
    records: list[tuple[str, float]], threshold: float
) -> dict[str, int | float]:
    tp = fp = tn = fn = 0
    brier_sum = 0.0
    log_loss_sum = 0.0
    epsilon = 1e-15

    for actual, probability in records:
        actual_binary = int(actual == "Anomaly")
        predicted = probability >= threshold

        if predicted and actual_binary:
            tp += 1
        elif predicted and not actual_binary:
            fp += 1
        elif not predicted and actual_binary:
            fn += 1
        else:
            tn += 1

        brier_sum += (probability - actual_binary) ** 2

        clipped = min(max(probability, epsilon), 1 - epsilon)
        log_loss_sum -= (
            actual_binary * math.log(clipped)
            + (1 - actual_binary) * math.log1p(-clipped)
        )

    total = len(records)
    if total == 0:
        raise ValueError("Empty evaluation partition")

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "samples": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier_score": brier_sum / total,
        "log_loss": log_loss_sum / total,
        "average_precision": calculate_average_precision(records),
    }


def print_metrics(name: str, metrics: dict[str, int | float]) -> None:
    print(f"\n--- {name} ---")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value:,}")


def read_group_counts() -> tuple[
    list[str],
    dict[tuple[int, ...], dict[str, int]],
    int,
]:
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    groups: dict[tuple[int, ...], dict[str, int]] = defaultdict(
        lambda: {"Normal": 0, "Anomaly": 0}
    )
    rows = 0

    with DATA_FILE.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        feature_columns = get_feature_columns(reader.fieldnames or [])

        if not feature_columns:
            raise ValueError("No event features selected")
        if len(feature_columns) != EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {EXPECTED_FEATURES} event predictors, "
                f"found {len(feature_columns)}: {feature_columns}"
            )

        for row in reader:
            label = row["label"]
            if label not in {"Normal", "Anomaly"}:
                raise ValueError(f"Unexpected label: {label}")

            signature = make_signature(row, feature_columns)
            groups[signature][label] += 1
            rows += 1

    if rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows, got {rows:,}")

    return feature_columns, groups, rows


def build_split() -> tuple[
    list[str],
    dict[tuple[int, ...], str],
    dict[str, dict[str, int]],
]:
    print("Reading dataset and identifying signatures...")
    feature_columns, groups, rows = read_group_counts()

    print(f"Rows: {rows:,}")
    print(f"Selected predictors: {len(feature_columns)}")
    print(f"Unique signatures: {len(groups):,}")

    assignment, split_counts = assign_groups(groups)

    print("\n--- RECONSTRUCTED GROUPED SPLIT ---")
    for split, counts in split_counts.items():
        total = sum(counts.values())
        signature_count = sum(
            assigned_split == split for assigned_split in assignment.values()
        )
        print(f"\n{split.upper()}")
        print(f"Blocks: {total:,}")
        print(f"Normal: {counts['Normal']:,}")
        print(f"Anomaly: {counts['Anomaly']:,}")
        print(f"Signatures: {signature_count:,}")

    return feature_columns, assignment, split_counts


def load_existing_partition_ids(
    path: Path, expected_split: str
) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot verify against existing evidence; missing {path}"
        )

    result: dict[str, str] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"block_id", "actual_label", "signature_split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected prediction schema in {path}")

        for row in reader:
            block_id = row["block_id"]
            if block_id in result:
                raise ValueError(f"Duplicate block ID in {path}: {block_id}")
            if row["signature_split"] != expected_split:
                raise ValueError(
                    f"Unexpected split for block {block_id} in {path}: "
                    f"{row['signature_split']}"
                )
            if row["actual_label"] not in {"Normal", "Anomaly"}:
                raise ValueError(f"Invalid label for block {block_id}")
            result[block_id] = row["actual_label"]

    return result


def verify_existing_evidence(
    feature_columns: list[str],
    assignment: dict[tuple[int, ...], str],
    split_counts: dict[str, dict[str, int]],
) -> None:
    print("\n--- CHECKING RECOVERED SPLIT AGAINST RECORDED EVIDENCE ---")

    for split, expected in EXPECTED_SPLIT_COUNTS.items():
        actual = split_counts[split]
        actual_signatures = sum(
            assigned_split == split for assigned_split in assignment.values()
        )

        checks = {
            "Normal": actual["Normal"] == expected["Normal"],
            "Anomaly": actual["Anomaly"] == expected["Anomaly"],
            "signatures": actual_signatures == expected["signatures"],
        }

        for name, passed in checks.items():
            print(f"{split} {name}: {'PASS' if passed else 'FAIL'}")

        if not all(checks.values()):
            raise AssertionError(
                f"{split} partition counts do not match the recorded results."
            )

    recorded_by_split = {
        "validation": load_existing_partition_ids(
            VALIDATION_PREDICTIONS_FILE, "validation"
        ),
        "test": load_existing_partition_ids(TEST_PREDICTIONS_FILE, "test"),
    }
    expected_by_split = {"validation": {}, "test": {}}

    with DATA_FILE.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            signature = make_signature(row, feature_columns)
            split = assignment[signature]
            if split in expected_by_split:
                expected_by_split[split][row["block_id"]] = row["label"]

    for split in ("validation", "test"):
        recorded = recorded_by_split[split]
        expected_ids = expected_by_split[split]
        if recorded != expected_ids:
            missing = len(set(expected_ids) - set(recorded))
            extra = len(set(recorded) - set(expected_ids))
            mismatched_labels = sum(
                block_id in recorded
                and recorded[block_id] != label
                for block_id, label in expected_ids.items()
            )
            raise AssertionError(
                f"{split} IDs do not match reconstructed assignment: "
                f"missing={missing:,}, extra={extra:,}, "
                f"label_mismatches={mismatched_labels:,}"
            )
        print(f"{split} exact block-ID and label match: PASS ({len(recorded):,})")

    print("\nSPLIT VERIFICATION: PASSED")
    print("No dataset or report files were modified.")


def run_model(
    feature_columns: list[str],
    assignment: dict[tuple[int, ...], str],
    overwrite: bool,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs_exist = (
        VALIDATION_PREDICTIONS_FILE.exists()
        or TEST_PREDICTIONS_FILE.exists()
    )
    if outputs_exist and not overwrite:
        raise FileExistsError(
            "Prediction reports already exist. To preserve them, this run "
            "was stopped. Add --overwrite only if you intentionally want "
            "to replace both prediction files."
        )

    print("\nLoading training observations...")
    X_train: list[tuple[int, ...]] = []
    y_train: list[str] = []

    with DATA_FILE.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            signature = make_signature(row, feature_columns)
            if assignment[signature] == "train":
                X_train.append(make_count_vector(row, feature_columns))
                y_train.append(row["label"])

    print(f"Training observations: {len(X_train):,}")
    print("\nTraining Multinomial Naive Bayes...")
    model = MultinomialNaiveBayes(alpha=ALPHA)
    model.fit(X_train, y_train)
    del X_train, y_train

    validation_records: list[tuple[str, float]] = []
    test_records: list[tuple[str, float]] = []
    seen_signatures = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    prediction_fields = [
        "block_id",
        "actual_label",
        "predicted_probability_anomaly",
        "predicted_label",
        "signature_split",
    ]

    with DATA_FILE.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        with (
            VALIDATION_PREDICTIONS_FILE.open(
                "w", newline="", encoding="utf-8"
            ) as validation_output,
            TEST_PREDICTIONS_FILE.open(
                "w", newline="", encoding="utf-8"
            ) as test_output,
        ):
            validation_writer = csv.DictWriter(
                validation_output, fieldnames=prediction_fields
            )
            test_writer = csv.DictWriter(
                test_output, fieldnames=prediction_fields
            )
            validation_writer.writeheader()
            test_writer.writeheader()

            for row in reader:
                signature = make_signature(row, feature_columns)
                split = assignment[signature]
                seen_signatures[split].add(signature)

                if split == "train":
                    continue

                count_vector = make_count_vector(row, feature_columns)
                probabilities = model.predict_proba([count_vector])[0]
                anomaly_probability = probabilities["Anomaly"]

                if not math.isfinite(anomaly_probability):
                    raise ValueError(
                        f"Non-finite probability for {row['block_id']}"
                    )
                if not 0 <= anomaly_probability <= 1:
                    raise ValueError(
                        f"Invalid probability for {row['block_id']}"
                    )

                predicted_label = (
                    "Anomaly"
                    if anomaly_probability >= THRESHOLD
                    else "Normal"
                )
                record = (row["label"], anomaly_probability)

                output_row = {
                    "block_id": row["block_id"],
                    "actual_label": row["label"],
                    "predicted_probability_anomaly": anomaly_probability,
                    "predicted_label": predicted_label,
                    "signature_split": split,
                }

                if split == "validation":
                    validation_records.append(record)
                    validation_writer.writerow(output_row)
                else:
                    test_records.append(record)
                    test_writer.writerow(output_row)

    train_signatures = seen_signatures["train"]
    validation_signatures = seen_signatures["validation"]
    test_signatures = seen_signatures["test"]

    if train_signatures & validation_signatures:
        raise AssertionError("Train/validation signature overlap")
    if train_signatures & test_signatures:
        raise AssertionError("Train/test signature overlap")
    if validation_signatures & test_signatures:
        raise AssertionError("Validation/test signature overlap")

    print("\nSignature separation: PASSED")
    validation_metrics = calculate_metrics(validation_records, THRESHOLD)
    test_metrics = calculate_metrics(test_records, THRESHOLD)

    print_metrics("GROUPED VALIDATION RESULTS", validation_metrics)
    print_metrics("GROUPED TEST RESULTS", test_metrics)

    print("\n--- EXPERIMENT CONFIGURATION ---")
    print("Model: Multinomial Naive Bayes")
    print(f"Alpha: {ALPHA}")
    print(f"Threshold: {THRESHOLD}")
    print("Grouping: exact binary predictor signature")
    print("Split target: 70/15/15")
    print("Average precision: tied scores grouped")

    print("\n--- OUTPUT FILES ---")
    print(f"Validation: {VALIDATION_PREDICTIONS_FILE}")
    print(f"Test: {TEST_PREDICTIONS_FILE}")
    print("\nMULTINOMIAL EXPERIMENT COMPLETED")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct and verify the grouped Multinomial NB experiment."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-split",
        action="store_true",
        help="Recompute and audit the split without training or writing files (default).",
    )
    mode.add_argument(
        "--run-model",
        action="store_true",
        help="Train the model and write validation/test predictions.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow --run-model to replace existing prediction CSVs.",
    )
    args = parser.parse_args()

    if args.overwrite and not args.run_model:
        parser.error("--overwrite can only be used with --run-model")

    feature_columns, groups, rows = read_group_counts()
    print(f"Rows: {rows:,}")
    print(f"Selected predictors: {len(feature_columns)}")
    print(f"Unique signatures: {len(groups):,}")

    assignment, split_counts = assign_groups(groups)

    print("\n--- RECONSTRUCTED GROUPED SPLIT ---")
    for split, counts in split_counts.items():
        total = sum(counts.values())
        signature_count = sum(
            assigned_split == split for assigned_split in assignment.values()
        )
        print(f"\n{split.upper()}")
        print(f"Blocks: {total:,}")
        print(f"Normal: {counts['Normal']:,}")
        print(f"Anomaly: {counts['Anomaly']:,}")
        print(f"Signatures: {signature_count:,}")

    if args.run_model:
        # Refuse to train unless the recovered split exactly matches old evidence.
        verify_existing_evidence(feature_columns, assignment, split_counts)
        run_model(feature_columns, assignment, args.overwrite)
    else:
        verify_existing_evidence(feature_columns, assignment, split_counts)


if __name__ == "__main__":
    main()
