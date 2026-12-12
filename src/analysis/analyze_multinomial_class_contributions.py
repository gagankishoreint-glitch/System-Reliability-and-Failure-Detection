
import csv
import os
import math
from collections import Counter, defaultdict

from src.models.multinomial_naive_bayes import MultinomialNaiveBayes


DATASET = "data/processed/hdfs_block_dataset.csv"
VALIDATION = "reports/multinomial_grouped_validation_predictions.csv"
TEST = "reports/multinomial_grouped_test_predictions.csv"

OUTPUT_DIR = "reports"

ALPHA = 1.0
TOLERANCE = 1e-7

EXCLUDED_FEATURES = {
    "event_unclassified",
}

GROUPS = {
    "16-20": (16, 20),
    "21-25": (21, 25),
}

TARGET_FEATURE = "event_block_serving_exception"


def load_predictions(path):
    predictions = {}

    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            block_id = row["block_id"]

            predictions[block_id] = {
                "actual": row["actual_label"],
                "predicted": row["predicted_label"],
                "probability": float(
                    row["predicted_probability_anomaly"]
                ),
            }

    return predictions


def load_data():
    validation = load_predictions(VALIDATION)
    test = load_predictions(TEST)

    held_out = set(validation) | set(test)

    training_X = []
    training_y = []

    test_X_by_id = {}
    test_metadata = {}

    feature_names = None
    dataset_ids = set()

    with open(DATASET, newline="") as file:
        reader = csv.DictReader(file)

        feature_names = [
            name
            for name in reader.fieldnames
            if name.startswith("event_")
            and name not in EXCLUDED_FEATURES
        ]

        if TARGET_FEATURE not in feature_names:
            raise ValueError(
                f"Missing target feature: {TARGET_FEATURE}"
            )

        for row in reader:
            block_id = row["block_id"]

            if block_id in dataset_ids:
                raise ValueError(
                    f"Duplicate block ID: {block_id}"
                )

            dataset_ids.add(block_id)

            features = [
                int(row[name])
                for name in feature_names
            ]

            label = row["label"]

            if block_id in held_out:
                if block_id in test:
                    test_X_by_id[block_id] = features

                    test_metadata[block_id] = {
                        "actual": label,
                        "total_events": sum(features),
                    }
                continue

            training_X.append(features)
            training_y.append(label)

    missing = held_out - dataset_ids

    if missing:
        raise ValueError(
            f"{len(missing)} prediction IDs missing from dataset"
        )

    test_ids = list(test)

    test_X = [
        test_X_by_id[block_id]
        for block_id in test_ids
    ]

    return (
        feature_names,
        training_X,
        training_y,
        test_ids,
        test_X,
        test_metadata,
        test,
    )


def get_group(total_events):
    for name, (low, high) in GROUPS.items():
        if low <= total_events <= high:
            return name
    return None


def quantile(values, q):
    if not values:
        return float("nan")

    ordered = sorted(values)

    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def describe(values):
    if not values:
        return {}

    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "median": quantile(values, 0.50),
        "p90": quantile(values, 0.90),
        "p95": quantile(values, 0.95),
        "min": min(values),
        "max": max(values),
        "nonzero_rate": sum(v > 0 for v in values) / len(values),
    }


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

    print("DATA")
    print("=" * 75)
    print(f"Features: {len(feature_names)}")
    print(f"Training blocks: {len(training_X):,}")
    print(f"Test blocks: {len(test_X):,}")
    print("Training labels:", dict(Counter(training_y)))

    model = MultinomialNaiveBayes(alpha=ALPHA)
    model.fit(training_X, training_y)

    probabilities = model.predict_proba(test_X)

    anomaly_prior = model.class_log_prior["Anomaly"]
    normal_prior = model.class_log_prior["Normal"]

    prior_contribution = anomaly_prior - normal_prior

    print("\nMODEL REPRODUCTION CHECK")
    print("=" * 75)

    mismatches = 0

    for i, block_id in enumerate(test_ids):
        reconstructed = probabilities[i]["Anomaly"]
        saved = saved_predictions[block_id]["probability"]

        if abs(reconstructed - saved) > TOLERANCE:
            mismatches += 1

    print(f"Probability mismatches: {mismatches}")

    if mismatches:
        raise RuntimeError(
            "Model reproduction failed. Stop analysis."
        )

    print("All probabilities reproduced successfully.")

    feature_contributions = defaultdict(list)
    target_values = defaultdict(list)
    target_contributions = defaultdict(list)
    group_records = defaultdict(list)

    detailed_rows = []

    target_index = feature_names.index(TARGET_FEATURE)

    for i, block_id in enumerate(test_ids):
        metadata = test_metadata[block_id]
        prediction = saved_predictions[block_id]

        group = get_group(metadata["total_events"])

        if group is None:
            continue

        actual = metadata["actual"]
        predicted = prediction["predicted"]

        row = test_X[i]

        contributions = {}

        for j, feature_name in enumerate(feature_names):
            value = row[j] * (
                model.feature_log_prob["Anomaly"][j]
                - model.feature_log_prob["Normal"][j]
            )

            contributions[feature_name] = value

            feature_contributions[
                (group, actual, feature_name)
            ].append(value)

            detailed_rows.append({
                "block_id": block_id,
                "event_group": group,
                "actual": actual,
                "predicted": predicted,
                "predicted_probability_anomaly":
                    probabilities[i]["Anomaly"],
                "feature": feature_name,
                "feature_count": row[j],
                "log_likelihood_contribution": value,
            })

        target_count = row[target_index]
        target_contribution = contributions[TARGET_FEATURE]

        target_values[(group, actual)].append(target_count)
        target_contributions[(group, actual)].append(
            target_contribution
        )

        group_records[(group, actual)].append({
            "block_id": block_id,
            "predicted": predicted,
            "probability": probabilities[i]["Anomaly"],
            "log_odds": (
                model._joint_log_likelihood(row)["Anomaly"]
                - model._joint_log_likelihood(row)["Normal"]
            ),
        })

    # ---------------------------------------------------------
    # 1. Target feature distribution
    # ---------------------------------------------------------

    print("\nTARGET FEATURE DISTRIBUTION")
    print("=" * 90)
    print(TARGET_FEATURE)

    for group in GROUPS:
        for actual in ("Normal", "Anomaly"):
            values = target_values[(group, actual)]
            stats = describe(values)

            if not stats:
                continue

            print(f"\n{group} events | Actual: {actual}")
            print(f"Blocks: {stats['count']:,}")
            print(f"Mean: {stats['mean']:.6f}")
            print(f"Median: {stats['median']:.6f}")
            print(f"P90: {stats['p90']:.6f}")
            print(f"P95: {stats['p95']:.6f}")
            print(f"Min: {stats['min']:.6f}")
            print(f"Max: {stats['max']:.6f}")
            print(
                f"Nonzero rate: "
                f"{stats['nonzero_rate']:.4%}"
            )

    # ---------------------------------------------------------
    # 2. Target feature contribution
    # ---------------------------------------------------------

    print("\nTARGET FEATURE POSTERIOR CONTRIBUTION")
    print("=" * 90)

    for group in GROUPS:
        for actual in ("Normal", "Anomaly"):
            values = target_contributions[(group, actual)]

            if not values:
                continue

            stats = describe(values)

            print(f"\n{group} events | Actual: {actual}")
            print(f"Mean contribution: {stats['mean']:.6f}")
            print(f"Median contribution: {stats['median']:.6f}")
            print(f"P90 contribution: {stats['p90']:.6f}")

    # ---------------------------------------------------------
    # 3. Prediction behaviour by actual class
    # ---------------------------------------------------------

    print("\nPREDICTION BEHAVIOUR")
    print("=" * 90)

    for group in GROUPS:
        for actual in ("Normal", "Anomaly"):
            records = group_records[(group, actual)]

            if not records:
                continue

            predicted_counts = Counter(
                record["predicted"]
                for record in records
            )

            mean_probability = sum(
                record["probability"]
                for record in records
            ) / len(records)

            mean_log_odds = sum(
                record["log_odds"]
                for record in records
            ) / len(records)

            print(f"\n{group} events | Actual: {actual}")
            print(f"Blocks: {len(records):,}")
            print("Predictions:", dict(predicted_counts))
            print(
                f"Mean anomaly probability: "
                f"{mean_probability:.6f}"
            )
            print(
                f"Mean posterior log-odds: "
                f"{mean_log_odds:.6f}"
            )

    # ---------------------------------------------------------
    # 4. Feature contributions by actual class
    # ---------------------------------------------------------

    print("\nFEATURE CONTRIBUTIONS BY ACTUAL CLASS")
    print("=" * 90)

    for group in GROUPS:
        for actual in ("Normal", "Anomaly"):
            print(f"\n{group} events | Actual: {actual}")

            ranked = []

            for feature_name in feature_names:
                values = feature_contributions[
                    (group, actual, feature_name)
                ]

                if not values:
                    continue

                ranked.append((
                    feature_name,
                    sum(values) / len(values),
                ))

            ranked.sort(
                key=lambda item: abs(item[1]),
                reverse=True,
            )

            print(
                f"{'Feature':48s} "
                f"{'Mean contribution':>18s}  Direction"
            )
            print("-" * 85)

            for name, value in ranked[:12]:
                direction = (
                    "Anomaly" if value > 0 else "Normal"
                )

                print(
                    f"{name:48s} "
                    f"{value:18.6f}  {direction}"
                )

    # ---------------------------------------------------------
    # 5. Save detailed output
    # ---------------------------------------------------------

    output_path = os.path.join(
        OUTPUT_DIR,
        "multinomial_class_contributions.csv",
    )

    with open(output_path, "w", newline="") as file:
        fields = [
            "block_id",
            "event_group",
            "actual",
            "predicted",
            "predicted_probability_anomaly",
            "feature",
            "feature_count",
            "log_likelihood_contribution",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(detailed_rows)

    print("\nSaved detailed contribution data:")
    print(output_path)


if __name__ == "__main__":
    main()
