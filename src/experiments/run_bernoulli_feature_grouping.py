
from __future__ import annotations

import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data/processed/hdfs_block_dataset.csv"
RESULTS_FILE = ROOT / "reports/bernoulli_feature_grouping_results.csv"
PREDICTIONS_FILE = ROOT / "reports/bernoulli_feature_grouping_predictions.csv"

EXPECTED_ROWS = 575_061
EXPECTED_FEATURES = 26
EXPECTED_SIGNATURES = 92

EXPECTED_COUNTS = {
    "train": {"Normal": 422_289, "Anomaly": 11_786},
    "validation": {"Normal": 74_253, "Anomaly": 2_526},
    "test": {"Normal": 61_681, "Anomaly": 2_526},
}

ALPHA = 1.0
BETA = 1.0
THRESHOLD = 0.5

# Each pair was found to have zero disagreements in the training partition.
# We verify equality across the entire dataset before dropping a duplicate.
REDUNDANT_PAIRS = [
    (
        "event_block_map_updated",
        "event_block_received",
        "event_block_registration_activity",
    ),
    (
        "event_block_transfer_received",
        "event_block_transmitted",
        "event_block_transfer_activity",
    ),
    (
        "event_transfer_thread_started",
        "event_replication_request",
        "event_replication_activity",
    ),
]


def get_feature_columns(columns):
    excluded = {"event_unclassified", "event_other_event"}

    return [
        name for name in columns
        if name.startswith("event_") and name not in excluded
    ]


def make_signature(row, features):
    return tuple(
        1 if int(row[name]) > 0 else 0
        for name in features
    )


def stable_key(signature):
    value = ",".join(map(str, signature)).encode("utf-8")
    return hashlib.blake2b(value, digest_size=8).digest()


def assign_groups(groups):
    total_normal = sum(v["Normal"] for v in groups.values())
    total_anomaly = sum(v["Anomaly"] for v in groups.values())

    targets = {
        "train": (0.70 * total_normal, 0.70 * total_anomaly),
        "validation": (0.15 * total_normal, 0.15 * total_anomaly),
        "test": (0.15 * total_normal, 0.15 * total_anomaly),
    }

    assigned = {
        split: {"Normal": 0, "Anomaly": 0}
        for split in targets
    }

    ordered = sorted(
        groups,
        key=lambda signature: (
            -sum(groups[signature].values()),
            stable_key(signature),
        ),
    )

    assignment = {}

    for signature in ordered:
        normal = groups[signature]["Normal"]
        anomaly = groups[signature]["Anomaly"]

        best_split = None
        best_score = float("inf")

        for candidate in ("train", "validation", "test"):
            score = 0.0

            for split in targets:
                n = assigned[split]["Normal"]
                a = assigned[split]["Anomaly"]

                if split == candidate:
                    n += normal
                    a += anomaly

                target_n, target_a = targets[split]

                score += ((n - target_n) / total_normal) ** 2
                score += ((a - target_a) / total_anomaly) ** 2

            if score < best_score:
                best_score = score
                best_split = candidate

        assignment[signature] = best_split
        assigned[best_split]["Normal"] += normal
        assigned[best_split]["Anomaly"] += anomaly

    return assignment, assigned


def build_reduced_columns(features):
    removed = set()
    mapping = []

    for feature_a, feature_b, group_name in REDUNDANT_PAIRS:
        if feature_a not in features or feature_b not in features:
            raise ValueError(
                f"Missing expected feature pair: {feature_a}, {feature_b}"
            )

        removed.add(feature_b)
        mapping.append((group_name, feature_a, feature_b))

    reduced = [
        name for name in features
        if name not in removed
    ]

    if len(features) != 26 or len(reduced) != 23:
        raise ValueError(
            f"Unexpected feature dimensions: "
            f"{len(features)} original, {len(reduced)} reduced"
        )

    return reduced, mapping


class BernoulliNaiveBayes:
    def __init__(self, alpha=1.0, beta=1.0):
        if alpha <= 0 or beta <= 0:
            raise ValueError("alpha and beta must be positive")

        self.alpha = alpha
        self.beta = beta

    def fit(self, X, y):
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("Invalid training matrix")

        self.classes = np.array([0, 1], dtype=np.uint8)
        self.n_features = X.shape[1]

        self.log_prior = {}
        self.log_p1 = {}
        self.log_p0 = {}

        for label in self.classes:
            mask = y == label
            count = int(mask.sum())

            if count == 0:
                raise ValueError(f"Training class {label} is empty")

            self.log_prior[label] = math.log(count / len(y))

            feature_ones = X[mask].sum(axis=0, dtype=np.float64)

            probability = (
                feature_ones + self.alpha
            ) / (
                count + self.alpha + self.beta
            )

            self.log_p1[label] = np.log(probability)
            self.log_p0[label] = np.log1p(-probability)

        return self

    def predict_proba(self, X):
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError("Invalid prediction matrix")

        scores = np.empty((len(X), 2), dtype=np.float64)

        for label in (0, 1):
            scores[:, label] = (
                self.log_prior[label]
                + X @ self.log_p1[label]
                + (1 - X) @ self.log_p0[label]
            )

        scores -= scores.max(axis=1, keepdims=True)

        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=1, keepdims=True)

        return probabilities[:, 1]


def average_precision(y, probabilities):
    order = np.argsort(-probabilities, kind="stable")
    sorted_scores = probabilities[order]
    sorted_y = y[order]

    positives = int(y.sum())

    if positives == 0:
        return 0.0

    tp = 0
    fp = 0
    previous_recall = 0.0
    result = 0.0
    index = 0

    while index < len(sorted_scores):
        score = sorted_scores[index]
        end = index

        while end < len(sorted_scores) and sorted_scores[end] == score:
            if sorted_y[end] == 1:
                tp += 1
            else:
                fp += 1
            end += 1

        recall = tp / positives
        precision = tp / (tp + fp)

        result += (recall - previous_recall) * precision
        previous_recall = recall
        index = end

    return result


def calculate_metrics(y, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(np.uint8)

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

    eps = 1e-15
    clipped = np.clip(probabilities, eps, 1 - eps)

    brier = float(np.mean((probabilities - y) ** 2))

    log_loss = float(-np.mean(
        y * np.log(clipped)
        + (1 - y) * np.log1p(-clipped)
    ))

    return {
        "blocks": len(y),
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
    print("Pass 1: reconstructing grouped partition...")

    groups = defaultdict(lambda: {"Normal": 0, "Anomaly": 0})
    features = None
    rows = 0

    with DATA_FILE.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        features = get_feature_columns(reader.fieldnames or [])

        if len(features) != EXPECTED_FEATURES:
            raise ValueError(f"Expected 26 features, found {len(features)}")

        for row in reader:
            label = row["label"]

            if label not in ("Normal", "Anomaly"):
                raise ValueError(f"Invalid label: {label}")

            signature = make_signature(row, features)
            groups[signature][label] += 1
            rows += 1

    if rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, found {rows}")

    if len(groups) != EXPECTED_SIGNATURES:
        raise ValueError(f"Expected 92 signatures, found {len(groups)}")

    assignment, split_counts = assign_groups(groups)

    for split, expected in EXPECTED_COUNTS.items():
        if split_counts[split] != expected:
            raise ValueError(
                f"{split} counts differ: {split_counts[split]} != {expected}"
            )

    print(f"Rows: {rows:,}")
    print(f"Signatures: {len(groups)}")
    print("Grouped partition verification: PASS")

    reduced_features, mapping = build_reduced_columns(features)

    original_indices = [features.index(name) for name in reduced_features]

    print("\nReduced feature mapping:")
    for group_name, feature_a, feature_b in mapping:
        print(f"  {group_name} = {feature_a} + {feature_b}")

    print("\nPass 2: loading data and verifying redundant pairs...")

    matrices = {}
    labels = {}
    block_ids = {}

    for split, counts in EXPECTED_COUNTS.items():
        size = sum(counts.values())
        matrices[split] = np.zeros((size, len(features)), dtype=np.uint8)
        labels[split] = np.zeros(size, dtype=np.uint8)
        block_ids[split] = [""] * size

    positions = {split: 0 for split in EXPECTED_COUNTS}
    pair_disagreements = {
        (a, b): 0 for a, b, _ in REDUNDANT_PAIRS
    }

    with DATA_FILE.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            signature = make_signature(row, features)
            split = assignment[signature]
            index = positions[split]

            for feature_a, feature_b, _ in REDUNDANT_PAIRS:
                if row[feature_a] != row[feature_b]:
                    # Compare binary presence, not raw counts.
                    a = int(row[feature_a]) > 0
                    b = int(row[feature_b]) > 0

                    if a != b:
                        pair_disagreements[(feature_a, feature_b)] += 1

            matrices[split][index] = signature
            labels[split][index] = int(row["label"] == "Anomaly")
            block_ids[split][index] = row["block_id"]

            positions[split] += 1

    for split, expected in EXPECTED_COUNTS.items():
        actual = int(labels[split].sum())
        if actual != expected["Anomaly"]:
            raise ValueError(f"{split} anomaly count mismatch")

    for pair, disagreements in pair_disagreements.items():
        print(f"{pair[0]} / {pair[1]} disagreements: {disagreements}")

        if disagreements != 0:
            raise RuntimeError(
                "Feature pair is not identical across the full dataset. "
                "Aborting reduction."
            )

    print("Full-dataset redundancy verification: PASS")

    reduced_matrices = {
        split: matrix[:, original_indices]
        for split, matrix in matrices.items()
    }

    if reduced_matrices["train"].shape[1] != 23:
        raise RuntimeError("Reduced matrix does not have 23 features")

    print("\nTraining baseline model (26 features)...")
    baseline = BernoulliNaiveBayes(ALPHA, BETA).fit(
        matrices["train"],
        labels["train"],
    )

    print("Training reduced model (23 features)...")
    reduced = BernoulliNaiveBayes(ALPHA, BETA).fit(
        reduced_matrices["train"],
        labels["train"],
    )

    result_rows = []
    prediction_rows = []

    for split in ("validation", "test"):
        print(f"\nEvaluating {split.upper()}...")

        y = labels[split]

        p_baseline = baseline.predict_proba(matrices[split])
        p_reduced = reduced.predict_proba(reduced_matrices[split])

        metrics = {
            "baseline_26": calculate_metrics(y, p_baseline),
            "reduced_23": calculate_metrics(y, p_reduced),
        }

        for model_name, values in metrics.items():
            row = {
                "split": split,
                "model": model_name,
                "features": 26 if model_name == "baseline_26" else 23,
                "alpha": ALPHA,
                "beta": BETA,
                "threshold": THRESHOLD,
                **values,
            }
            result_rows.append(row)

            print(
                f"{model_name:<12} "
                f"Precision={values['precision']:.6f} "
                f"Recall={values['recall']:.6f} "
                f"F1={values['f1']:.6f} "
                f"Brier={values['brier']:.6f} "
                f"LogLoss={values['log_loss']:.6f} "
                f"AP={values['average_precision']:.6f}"
            )

        for i, block_id in enumerate(block_ids[split]):
            prediction_rows.append({
                "split": split,
                "block_id": block_id,
                "label": "Anomaly" if y[i] else "Normal",
                "baseline_26_probability": f"{p_baseline[i]:.12g}",
                "reduced_23_probability": f"{p_reduced[i]:.12g}",
            })

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as file:
        fieldnames = list(result_rows[0].keys())
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result_rows)

    with PREDICTIONS_FILE.open("w", newline="", encoding="utf-8") as file:
        fieldnames = list(prediction_rows[0].keys())
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(prediction_rows)

    print("\nResults saved:")
    print(RESULTS_FILE)
    print(PREDICTIONS_FILE)

    print("\nExperiment complete.")
    print("Original dataset modified: NO")
    print("Existing reports overwritten: NO")
    print("Validation/test labels used for training: NO")


if __name__ == "__main__":
    main()
