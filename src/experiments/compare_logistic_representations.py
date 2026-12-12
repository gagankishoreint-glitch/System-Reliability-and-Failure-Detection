
import csv
import math
import random
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/processed/hdfs_block_dataset.csv"
VALIDATION_IDS = ROOT / "reports/multinomial_grouped_validation_predictions.csv"
TEST_IDS = ROOT / "reports/multinomial_grouped_test_predictions.csv"

RESULTS_OUT = ROOT / "reports/logistic_representation_results.csv"
PREDICTIONS_OUT = ROOT / "reports/logistic_representation_predictions.csv"

FEATURES = [
    "event_receiving_block",
    "event_block_map_updated",
    "event_packetresponder_terminating",
    "event_block_received",
    "event_block_file_deletion",
    "event_delete",
    "event_allocateBlock",
    "event_block_served",
    "event_block_serving_exception",
    "event_block_verification_succeeded",
    "event_block_transfer_received",
    "event_transfer_thread_started",
    "event_replication_request",
    "event_block_transmitted",
    "event_writeblock_exception",
    "event_empty_packet_received",
    "event_unowned_block_registration_request",
    "event_redundant_registration_request",
    "event_block_receiver_exception",
    "event_packet_responder_interrupted",
    "event_packetresponder_exception",
    "event_block_file_offset_changed",
    "event_replication_timeout",
    "event_existing_block_detected",
    "event_block_transfer_failed",
    "event_remove_from_needed_replications",
]

LEARNING_RATE = 0.01
EPOCHS = 12
BATCH_SIZE = 4096
L2 = 0.001
SEED = 42
THRESHOLD = 0.5


def read_ids(path):
    with path.open(newline="") as handle:
        return {row["block_id"] for row in csv.DictReader(handle)}


def load_dataset():
    ids = []
    rows = []
    labels = []

    with DATASET.open(newline="") as handle:
        reader = csv.DictReader(handle)

        required = {"block_id", "label", *FEATURES}
        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        for row in reader:
            ids.append(row["block_id"])
            rows.append([float(row[name]) for name in FEATURES])

            if row["label"] == "Normal":
                labels.append(0)
            elif row["label"] == "Anomaly":
                labels.append(1)
            else:
                raise ValueError(f"Unexpected label: {row['label']}")

    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int8)

    if not np.isfinite(X).all() or (X < 0).any():
        raise ValueError("Invalid feature values")

    return ids, X, y


def sigmoid(value):
    value = np.clip(value, -700, 700)
    return 1.0 / (1.0 + np.exp(-value))


def train_model(X, y):
    n_rows, n_features = X.shape

    means = X.mean(axis=0)
    scales = X.std(axis=0)
    scales[scales < 1e-12] = 1.0

    positives = int(y.sum())
    negatives = n_rows - positives

    if positives == 0 or negatives == 0:
        raise ValueError("Training data must contain both classes")

    weights = np.zeros(n_features, dtype=np.float64)
    bias = math.log(positives / negatives)

    first_w = np.zeros(n_features)
    second_w = np.zeros(n_features)

    first_b = 0.0
    second_b = 0.0

    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8
    step = 0

    rng = random.Random(SEED)
    indices = list(range(n_rows))

    for epoch in range(EPOCHS):
        rng.shuffle(indices)

        for start in range(0, n_rows, BATCH_SIZE):
            batch_indices = indices[start:start + BATCH_SIZE]

            xb = (X[batch_indices] - means) / scales
            yb = y[batch_indices].astype(np.float64)

            probabilities = sigmoid(xb @ weights + bias)
            errors = probabilities - yb

            grad_w = xb.T @ errors / len(yb) + L2 * weights
            grad_b = float(errors.mean())

            step += 1

            first_w = beta1 * first_w + (1 - beta1) * grad_w
            second_w = beta2 * second_w + (1 - beta2) * grad_w**2

            first_b = beta1 * first_b + (1 - beta1) * grad_b
            second_b = beta2 * second_b + (1 - beta2) * grad_b**2

            corrected_first_w = first_w / (1 - beta1**step)
            corrected_second_w = second_w / (1 - beta2**step)

            corrected_first_b = first_b / (1 - beta1**step)
            corrected_second_b = second_b / (1 - beta2**step)

            weights -= LEARNING_RATE * corrected_first_w / (
                np.sqrt(corrected_second_w) + epsilon
            )

            bias -= LEARNING_RATE * corrected_first_b / (
                math.sqrt(corrected_second_b) + epsilon
            )

        print(f"Epoch {epoch + 1}/{EPOCHS} complete")

    return weights, bias, means, scales


def predict(X, model):
    weights, bias, means, scales = model
    return sigmoid(((X - means) / scales) @ weights + bias)


def average_precision(y, probabilities):
    order = np.argsort(-probabilities, kind="mergesort")
    sorted_y = y[order]
    sorted_p = probabilities[order]

    positives = int(y.sum())
    if positives == 0:
        return 0.0

    tp = 0
    fp = 0
    previous_recall = 0.0
    result = 0.0

    i = 0
    while i < len(sorted_y):
        score = sorted_p[i]
        j = i

        while j < len(sorted_y) and sorted_p[j] == score:
            if sorted_y[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1

        recall = tp / positives
        precision = tp / (tp + fp)

        result += (recall - previous_recall) * precision
        previous_recall = recall
        i = j

    return result


def calculate_metrics(y, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(np.int8)

    tp = int(((y == 1) & (predictions == 1)).sum())
    fp = int(((y == 0) & (predictions == 1)).sum())
    tn = int(((y == 0) & (predictions == 0)).sum())
    fn = int(((y == 1) & (predictions == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    clipped = np.clip(probabilities, 1e-15, 1 - 1e-15)

    brier = float(np.mean((probabilities - y) ** 2))
    log_loss = float(-np.mean(
        y * np.log(clipped) + (1 - y) * np.log(1 - clipped)
    ))

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier,
        "log_loss": log_loss,
        "average_precision": average_precision(y, probabilities),
    }


def main():
    print("Loading dataset...")

    block_ids, X_counts, y = load_dataset()

    validation_ids = read_ids(VALIDATION_IDS)
    test_ids = read_ids(TEST_IDS)

    if validation_ids & test_ids:
        raise ValueError("Validation and test IDs overlap")

    id_to_index = {block_id: i for i, block_id in enumerate(block_ids)}

    unknown = (validation_ids | test_ids) - set(id_to_index)
    if unknown:
        raise ValueError(f"Unknown partition IDs: {len(unknown)}")

    validation_indices = np.array(
        [id_to_index[x] for x in validation_ids], dtype=np.int64
    )
    test_indices = np.array(
        [id_to_index[x] for x in test_ids], dtype=np.int64
    )

    held_out = validation_ids | test_ids

    train_indices = np.array(
        [i for i, block_id in enumerate(block_ids) if block_id not in held_out],
        dtype=np.int64,
    )

    if len(train_indices) != 434075:
        raise ValueError("Unexpected training size")

    if len(validation_indices) != 76779:
        raise ValueError("Unexpected validation size")

    if len(test_indices) != 64207:
        raise ValueError("Unexpected test size")

    print(
        f"Train: {len(train_indices):,} | "
        f"Validation: {len(validation_indices):,} | "
        f"Test: {len(test_indices):,}"
    )

    representations = {
        "binary": (X_counts > 0).astype(np.float64),
        "count": X_counts,
    }

    results = []
    predictions_out = []

    for name, X in representations.items():
        print(f"\nTraining {name} logistic regression...")

        model = train_model(X[train_indices], y[train_indices])

        for split, indices in [
            ("validation", validation_indices),
            ("test", test_indices),
        ]:
            probabilities = predict(X[indices], model)
            metrics = calculate_metrics(y[indices], probabilities)

            results.append({
                "representation": name,
                "split": split,
                "rows": len(indices),
                **metrics,
            })

            print(f"\n{name.upper()} / {split.upper()}")
            for key, value in metrics.items():
                print(
                    f"  {key}: {value:.6f}"
                    if isinstance(value, float)
                    else f"  {key}: {value}"
                )

            for index, probability in zip(indices, probabilities):
                predictions_out.append({
                    "block_id": block_ids[index],
                    "actual_label": (
                        "Anomaly" if y[index] else "Normal"
                    ),
                    "representation": name,
                    "split": split,
                    "predicted_probability_anomaly": float(probability),
                    "predicted_label": (
                        "Anomaly" if probability >= THRESHOLD else "Normal"
                    ),
                })

    with RESULTS_OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    with PREDICTIONS_OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(predictions_out[0])
        )
        writer.writeheader()
        writer.writerows(predictions_out)

    print("\nExperiment completed.")
    print("Metrics:", RESULTS_OUT)
    print("Predictions:", PREDICTIONS_OUT)


if __name__ == "__main__":
    main()
