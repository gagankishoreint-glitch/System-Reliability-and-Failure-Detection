
import csv
import os
import math
from collections import defaultdict, Counter

from src.models.multinomial_naive_bayes import MultinomialNaiveBayes


DATASET = "data/processed/hdfs_block_dataset.csv"

VALIDATION = (
    "reports/multinomial_grouped_validation_predictions.csv"
)

TEST = (
    "reports/multinomial_grouped_test_predictions.csv"
)

OUTPUT = (
    "reports/multinomial_train_test_distribution_comparison.csv"
)

ALPHA = 1.0
TOLERANCE = 1e-7

FEATURES = [
    "event_block_serving_exception",
    "event_block_served",
    "event_block_verification_succeeded",
    "event_block_transfer_received",
    "event_transfer_thread_started",
    "event_replication_request",
]

EXCLUDED_FEATURES = {
    "event_unclassified",
}

GROUPS = {
    "16-20": (16, 20),
    "21-25": (21, 25),
}


def load_predictions(path):
    predictions = {}

    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            block_id = row["block_id"]

            if block_id in predictions:
                raise ValueError(
                    f"Duplicate prediction ID: {block_id}"
                )

            predictions[block_id] = {
                "actual": row["actual_label"],
                "predicted": row["predicted_label"],
                "probability": float(
                    row["predicted_probability_anomaly"]
                ),
            }

    return predictions


def get_group(total_events):
    for name, (low, high) in GROUPS.items():
        if low <= total_events <= high:
            return name

    return None


def calculate_stats(values):
    if not values:
        return None

    ordered = sorted(values)
    n = len(ordered)

    return {
        "count": n,
        "mean": sum(ordered) / n,
        "median": ordered[n // 2]
        if n % 2
        else (ordered[n // 2 - 1] + ordered[n // 2]) / 2,
        "nonzero_rate": sum(value > 0 for value in ordered) / n,
        "minimum": ordered[0],
        "maximum": ordered[-1],
    }


def load_and_train():
    validation = load_predictions(VALIDATION)
    test = load_predictions(TEST)

    held_out = set(validation) | set(test)

    feature_names = None
    feature_indices = {}

    training_X = []
    training_y = []

    training_stats = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    test_stats = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    test_X_by_id = {}
    dataset_ids = set()

    print("Reading dataset and reconstructing training partition...")

    with open(DATASET, newline="") as file:
        reader = csv.DictReader(file)

        feature_names = [
            name
            for name in reader.fieldnames
            if name.startswith("event_")
            and name not in EXCLUDED_FEATURES
        ]

        missing_features = set(FEATURES) - set(feature_names)

        if missing_features:
            raise ValueError(
                f"Missing features: {sorted(missing_features)}"
            )

        feature_indices = {
            name: feature_names.index(name)
            for name in FEATURES
        }

        for row in reader:
            block_id = row["block_id"]

            if block_id in dataset_ids:
                raise ValueError(
                    f"Duplicate dataset ID: {block_id}"
                )

            dataset_ids.add(block_id)

            features = [
                int(row[name])
                for name in feature_names
            ]

            label = row["label"]
            total_events = sum(features)
            group = get_group(total_events)

            if block_id in held_out:
                if block_id in test:
                    test_X_by_id[block_id] = features

                    if group:
                        for feature_name in FEATURES:
                            value = features[
                                feature_indices[feature_name]
                            ]

                            test_stats[group][label][
                                feature_name
                            ].append(value)

                continue

            training_X.append(features)
            training_y.append(label)

            # Store training statistics for each event-count group.
            if group:
                for feature_name in FEATURES:
                    value = features[
                        feature_indices[feature_name]
                    ]

                    training_stats[group][label][
                        feature_name
                    ].append(value)

            # Store complete training population statistics.
            for feature_name in FEATURES:
                value = features[
                    feature_indices[feature_name]
                ]

                training_stats["ALL"][label][
                    feature_name
                ].append(value)

    missing_ids = held_out - dataset_ids

    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} prediction IDs absent from dataset"
        )

    test_ids = list(test)

    if set(test_X_by_id) != set(test):
        raise ValueError("Test IDs do not match prediction file")

    test_X = [
        test_X_by_id[block_id]
        for block_id in test_ids
    ]

    print(f"Dataset blocks: {len(dataset_ids):,}")
    print(f"Training blocks: {len(training_X):,}")
    print(f"Validation blocks: {len(validation):,}")
    print(f"Test blocks: {len(test_X):,}")

    print("\nTraining class distribution:")
    print(dict(Counter(training_y)))

    print("\nFitting Multinomial Naive Bayes...")

    model = MultinomialNaiveBayes(alpha=ALPHA)
    model.fit(training_X, training_y)

    print("Model fitted.")

    print("\nValidating reconstructed model...")

    probabilities = model.predict_proba(test_X)

    mismatches = 0

    for i, block_id in enumerate(test_ids):
        reconstructed = probabilities[i]["Anomaly"]
        saved = test[block_id]["probability"]

        if abs(reconstructed - saved) > TOLERANCE:
            mismatches += 1

    print(f"Probability mismatches: {mismatches}")

    if mismatches:
        raise RuntimeError(
            "Reconstructed probabilities do not match saved results."
        )

    print("All probabilities match.")

    return (
        model,
        feature_indices,
        training_stats,
        test_stats,
    )


def main():
    os.makedirs("reports", exist_ok=True)

    (
        model,
        feature_indices,
        training_stats,
        test_stats,
    ) = load_and_train()

    rows = []

    print("\nTRAINING VS TEST FEATURE DISTRIBUTIONS")
    print("=" * 105)

    for feature_name in FEATURES:
        print(f"\nFEATURE: {feature_name}")
        print("-" * 105)

        print(
            f"{'Population':18s} "
            f"{'Class':10s} "
            f"{'N':>9s} "
            f"{'Mean':>12s} "
            f"{'Median':>10s} "
            f"{'Nonzero %':>12s}"
        )

        populations = [
            ("TRAIN ALL", training_stats["ALL"]),
            ("TRAIN 16-20", training_stats["16-20"]),
            ("TEST 16-20", test_stats["16-20"]),
            ("TRAIN 21-25", training_stats["21-25"]),
            ("TEST 21-25", test_stats["21-25"]),
        ]

        for population_name, population in populations:
            for label in ("Normal", "Anomaly"):
                values = population[label][feature_name]
                stats = calculate_stats(values)

                if stats is None:
                    continue

                print(
                    f"{population_name:18s} "
                    f"{label:10s} "
                    f"{stats['count']:9,} "
                    f"{stats['mean']:12.5f} "
                    f"{stats['median']:10.3f} "
                    f"{stats['nonzero_rate'] * 100:11.3f}%"
                )

                rows.append({
                    "feature": feature_name,
                    "population": population_name,
                    "actual_class": label,
                    **stats,
                })

    # ---------------------------------------------------------
    # Model learned class-conditional event probabilities.
    # These are multinomial token probabilities, not binary
    # probabilities that a block contains the event.
    # ---------------------------------------------------------

    print("\nMODEL-LEARNED MULTINOMIAL EVENT PROBABILITIES")
    print("=" * 105)

    print(
        f"{'Feature':48s} "
        f"{'P(event|Normal)':>20s} "
        f"{'P(event|Anomaly)':>20s} "
        f"{'Log ratio':>14s}"
    )

    for feature_name in FEATURES:
        index = feature_indices[feature_name]

        normal_probability = math.exp(
            model.feature_log_prob["Normal"][index]
        )

        anomaly_probability = math.exp(
            model.feature_log_prob["Anomaly"][index]
        )

        log_ratio = math.log(
            anomaly_probability / normal_probability
        )

        print(
            f"{feature_name:48s} "
            f"{normal_probability:20.10f} "
            f"{anomaly_probability:20.10f} "
            f"{log_ratio:14.6f}"
        )

    # ---------------------------------------------------------
    # Save the distribution comparison.
    # ---------------------------------------------------------

    with open(OUTPUT, "w", newline="") as file:
        fieldnames = [
            "feature",
            "population",
            "actual_class",
            "count",
            "mean",
            "median",
            "nonzero_rate",
            "minimum",
            "maximum",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved distribution comparison:")
    print(OUTPUT)


if __name__ == "__main__":
    main()
