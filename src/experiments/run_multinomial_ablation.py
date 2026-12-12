
import csv
import math
import os
from collections import Counter

from src.models.multinomial_naive_bayes import MultinomialNaiveBayes


DATASET = "data/processed/hdfs_block_dataset.csv"
VALIDATION = "reports/multinomial_grouped_validation_predictions.csv"
TEST = "reports/multinomial_grouped_test_predictions.csv"

OUTPUT = "reports/multinomial_ablation_results.csv"

ALPHA = 1.0
THRESHOLD = 0.5

EXCLUDED = {"event_unclassified"}

ABLATIONS = {
    "baseline": [],
    "without_transfer": [
        "event_transfer_thread_started",
        "event_replication_request",
        "event_block_transfer_received",
    ],
    "without_serving_exception": [
        "event_block_serving_exception",
    ],
}


def load_ids(path):
    ids = set()

    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            ids.add(row["block_id"])

    return ids


def average_precision(y_true, scores):
    pairs = sorted(
        zip(scores, y_true),
        key=lambda x: x[0],
        reverse=True,
    )

    total_positive = sum(y_true)

    if total_positive == 0:
        return 0.0

    tp = 0
    fp = 0
    previous_score = None
    precision_sum = 0.0
    previous_recall = 0.0

    for score, label in pairs:
        if previous_score is not None and score != previous_score:
            recall = tp / total_positive
            precision = tp / (tp + fp)

            precision_sum += (
                recall - previous_recall
            ) * precision

            previous_recall = recall

        if label == 1:
            tp += 1
        else:
            fp += 1

        previous_score = score

    recall = tp / total_positive
    precision = tp / (tp + fp)

    precision_sum += (
        recall - previous_recall
    ) * precision

    return precision_sum


def calculate_metrics(actual, probabilities):
    predictions = [
        1 if p >= THRESHOLD else 0
        for p in probabilities
    ]

    tp = sum(
        y == 1 and p == 1
        for y, p in zip(actual, predictions)
    )

    fp = sum(
        y == 0 and p == 1
        for y, p in zip(actual, predictions)
    )

    tn = sum(
        y == 0 and p == 0
        for y, p in zip(actual, predictions)
    )

    fn = sum(
        y == 1 and p == 0
        for y, p in zip(actual, predictions)
    )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    brier = sum(
        (p - y) ** 2
        for y, p in zip(actual, probabilities)
    ) / len(actual)

    epsilon = 1e-15

    log_loss = -sum(
        y * math.log(max(p, epsilon))
        + (1 - y) * math.log(max(1 - p, epsilon))
        for y, p in zip(actual, probabilities)
    ) / len(actual)

    return {
        "blocks": len(actual),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier,
        "log_loss": log_loss,
        "average_precision": average_precision(actual, probabilities),
    }


def main():
    validation_ids = load_ids(VALIDATION)
    test_ids = load_ids(TEST)
    held_out_ids = validation_ids | test_ids

    training_X = []
    training_y = []

    test_X_by_id = {}
    test_y_by_id = {}

    feature_names = None

    print("Loading dataset...")

    with open(DATASET, newline="") as file:
        reader = csv.DictReader(file)

        feature_names = [
            name for name in reader.fieldnames
            if name.startswith("event_")
            and name not in EXCLUDED
        ]

        for row in reader:
            block_id = row["block_id"]

            if block_id in validation_ids:
                continue

            features = [
                int(row[name])
                for name in feature_names
            ]

            label = row["label"]

            if block_id in test_ids:
                test_X_by_id[block_id] = features
                test_y_by_id[block_id] = label
            else:
                training_X.append(features)
                training_y.append(label)

    test_ids_ordered = sorted(test_ids)

    if set(test_X_by_id) != test_ids:
        raise RuntimeError("Test IDs do not match dataset")

    test_X = [
        test_X_by_id[block_id]
        for block_id in test_ids_ordered
    ]

    test_y = [
        test_y_by_id[block_id]
        for block_id in test_ids_ordered
    ]

    if len(training_X) != 434075 or len(test_X) != 64207:
        raise RuntimeError("Unexpected partition sizes")

    actual = [
        1 if label == "Anomaly" else 0
        for label in test_y
    ]

    print(f"Training blocks: {len(training_X):,}")
    print(f"Test blocks: {len(test_X):,}")
    print(f"Features: {len(feature_names)}")

    results = []

    for experiment, removed_features in ABLATIONS.items():
        selected = [
            i for i, name in enumerate(feature_names)
            if name not in removed_features
        ]

        X_train = [
            [row[i] for i in selected]
            for row in training_X
        ]

        X_test = [
            [row[i] for i in selected]
            for row in test_X
        ]

        model = MultinomialNaiveBayes(alpha=ALPHA)
        model.fit(X_train, training_y)

        probabilities = [
            row["Anomaly"]
            for row in model.predict_proba(X_test)
        ]

        metrics = calculate_metrics(actual, probabilities)

        result = {
            "experiment": experiment,
            "features": len(selected),
            **metrics,
        }

        results.append(result)

        print(f"\n{experiment.upper()}")
        print("-" * 55)

        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key:20s}: {value:.6f}")
            else:
                print(f"{key:20s}: {value}")

        # Also evaluate the two event-count populations.
        for name, low, high in [
            ("16-20", 16, 20),
            ("21-25", 21, 25),
        ]:
            indices = [
                i for i, row in enumerate(test_X)
                if low <= sum(row) <= high
            ]

            group_actual = [actual[i] for i in indices]
            group_probabilities = [
                probabilities[i] for i in indices
            ]

            group_metrics = calculate_metrics(
                group_actual,
                group_probabilities,
            )

            print(
                f"\n{name} events: "
                f"blocks={group_metrics['blocks']}, "
                f"FP={group_metrics['fp']}, "
                f"FN={group_metrics['fn']}, "
                f"Brier={group_metrics['brier']:.6f}, "
                f"AP={group_metrics['average_precision']:.6f}"
            )

    os.makedirs("reports", exist_ok=True)

    with open(OUTPUT, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
