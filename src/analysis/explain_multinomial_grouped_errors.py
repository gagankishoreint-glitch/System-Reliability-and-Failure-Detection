
import csv
import os
from collections import Counter, defaultdict

from src.models.multinomial_naive_bayes import MultinomialNaiveBayes


DATASET = "data/processed/hdfs_block_dataset.csv"
VALIDATION = "reports/multinomial_grouped_validation_predictions.csv"
TEST = "reports/multinomial_grouped_test_predictions.csv"

OUTPUT_DIR = "reports"

ALPHA = 1.0
PROBABILITY_TOLERANCE = 1e-7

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
                "probability": float(
                    row["predicted_probability_anomaly"]
                ),
                "predicted": row["predicted_label"],
            }

    return predictions


def load_data():
    validation = load_predictions(VALIDATION)
    test = load_predictions(TEST)

    held_out_ids = set(validation) | set(test)

    training_X = []
    training_y = []

    test_X_by_id = {}
    test_metadata = {}

    feature_names = None
    dataset_ids = set()

    print("Reading labelled dataset...")

    with open(DATASET, newline="") as file:
        reader = csv.DictReader(file)

        feature_names = [
            name
            for name in reader.fieldnames
            if name.startswith("event_")
            and name not in EXCLUDED_FEATURES
        ]

        if not feature_names:
            raise ValueError("No event features found")

        for row in reader:
            block_id = row["block_id"]

            if block_id in dataset_ids:
                raise ValueError(
                    f"Duplicate dataset block ID: {block_id}"
                )

            dataset_ids.add(block_id)

            features = [
                int(row[name])
                for name in feature_names
            ]

            label = row["label"]

            if block_id in held_out_ids:
                if block_id in test:
                    test_X_by_id[block_id] = features

                    test_metadata[block_id] = {
                        "actual": label,
                        "total_events": sum(features),
                    }

                continue

            training_X.append(features)
            training_y.append(label)

    missing_validation = set(validation) - dataset_ids
    missing_test = set(test) - dataset_ids

    if missing_validation or missing_test:
        raise ValueError(
            f"Missing validation IDs: {len(missing_validation)}, "
            f"missing test IDs: {len(missing_test)}"
        )

    test_ids = list(test)

    if set(test_X_by_id) != set(test):
        raise ValueError("Test prediction IDs do not match dataset IDs")

    test_X = [
        test_X_by_id[block_id]
        for block_id in test_ids
    ]

    test_metadata_ordered = {
        block_id: test_metadata[block_id]
        for block_id in test_ids
    }

    print(f"Dataset blocks: {len(dataset_ids):,}")
    print(f"Training blocks: {len(training_X):,}")
    print(f"Validation blocks: {len(validation):,}")
    print(f"Test blocks: {len(test_X):,}")
    print(f"Event features: {len(feature_names)}")

    return (
        feature_names,
        training_X,
        training_y,
        test_ids,
        test_X,
        test_metadata_ordered,
        test,
    )


def get_event_group(total_events):
    for group_name, (low, high) in GROUPS.items():
        if low <= total_events <= high:
            return group_name

    return None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    (
        feature_names,
        training_X,
        training_y,
        test_ids,
        test_X,
        test_metadata,
        saved_predictions,
    ) = load_data()

    print("\nTraining Multinomial Naive Bayes...")

    model = MultinomialNaiveBayes(alpha=ALPHA)
    model.fit(training_X, training_y)

    print("Class counts:", dict(Counter(training_y)))

    probabilities = model.predict_proba(test_X)

    grouped_records = defaultdict(list)
    contribution_rows = []

    probability_errors = []
    anomaly_index = model.classes.index("Anomaly")

    print("\nChecking reconstructed probabilities...")

    for i, block_id in enumerate(test_ids):
        reconstructed_probability = probabilities[i]["Anomaly"]
        saved_probability = saved_predictions[block_id]["probability"]

        difference = abs(
            reconstructed_probability - saved_probability
        )

        if difference > PROBABILITY_TOLERANCE:
            probability_errors.append(
                (block_id, reconstructed_probability, saved_probability)
            )

        metadata = test_metadata[block_id]
        group_name = get_event_group(metadata["total_events"])

        if group_name is None:
            continue

        scores = model._joint_log_likelihood(test_X[i])

        log_odds = (
            scores["Anomaly"] - scores["Normal"]
        )

        feature_contributions = []

        for j, feature_name in enumerate(feature_names):
            contribution = test_X[i][j] * (
                model.feature_log_prob["Anomaly"][j]
                - model.feature_log_prob["Normal"][j]
            )

            feature_contributions.append(
                (feature_name, contribution)
            )

            contribution_rows.append({
                "block_id": block_id,
                "event_group": group_name,
                "actual": metadata["actual"],
                "predicted": saved_predictions[block_id]["predicted"],
                "feature": feature_name,
                "feature_count": test_X[i][j],
                "contribution": contribution,
            })

        grouped_records[group_name].append({
            "block_id": block_id,
            "actual": metadata["actual"],
            "predicted": saved_predictions[block_id]["predicted"],
            "probability": reconstructed_probability,
            "log_odds": log_odds,
            "contributions": feature_contributions,
        })

    if probability_errors:
        print(
            f"\nERROR: {len(probability_errors)} probability "
            "mismatches detected."
        )

        for block_id, reconstructed, saved in probability_errors[:10]:
            print(
                block_id,
                f"reconstructed={reconstructed:.12f}",
                f"saved={saved:.12f}",
            )

        raise RuntimeError(
            "Reconstructed model does not reproduce saved predictions. "
            "Do not interpret the posterior contributions yet."
        )

    print("All reconstructed test probabilities match.")
    print("\nPOSTERIOR CONTRIBUTION ANALYSIS")
    print("=" * 80)

    for group_name in GROUPS:
        records = grouped_records[group_name]

        if not records:
            print(f"\nNo records found for {group_name}")
            continue

        label_counts = Counter(
            record["actual"] for record in records
        )

        prediction_counts = Counter(
            record["predicted"] for record in records
        )

        print(f"\n{group_name} events")
        print("-" * 65)

        print(f"Blocks: {len(records):,}")
        print("Actual labels:", dict(label_counts))
        print("Predictions:", dict(prediction_counts))

        anomaly_rate = (
            label_counts["Anomaly"] / len(records)
        )

        mean_probability = sum(
            record["probability"] for record in records
        ) / len(records)

        mean_log_odds = sum(
            record["log_odds"] for record in records
        ) / len(records)

        print(f"Actual anomaly rate: {anomaly_rate:.4%}")
        print(
            f"Mean predicted anomaly probability: "
            f"{mean_probability:.6f}"
        )
        print(f"Mean posterior log-odds: {mean_log_odds:.6f}")

        feature_totals = defaultdict(float)

        for record in records:
            for feature_name, contribution in record["contributions"]:
                feature_totals[feature_name] += contribution

        feature_means = {
            name: value / len(records)
            for name, value in feature_totals.items()
        }

        ranked = sorted(
            feature_means.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )

        print("\nLargest average feature contributions:")
        print(
            f"{'Feature':48s} {'Contribution':>14s}  Direction"
        )
        print("-" * 80)

        for feature_name, contribution in ranked[:15]:
            direction = (
                "Anomaly"
                if contribution > 0
                else "Normal"
            )

            print(
                f"{feature_name:48s} "
                f"{contribution:14.6f}  {direction}"
            )

    output_path = os.path.join(
        OUTPUT_DIR,
        "multinomial_posterior_contributions.csv",
    )

    with open(output_path, "w", newline="") as file:
        fieldnames = [
            "block_id",
            "event_group",
            "actual",
            "predicted",
            "feature",
            "feature_count",
            "contribution",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(contribution_rows)

    print("\nSaved detailed contributions:")
    print(output_path)


if __name__ == "__main__":
    main()
