
import csv
from collections import defaultdict

DATASET_FILE = "data/processed/hdfs_block_dataset.csv"

PREDICTIONS_FILE = (
    "reports/multinomial_grouped_test_predictions.csv"
)

POPULATIONS = {
    "16-20 events": (16, 20),
    "21-25 events": (21, 25),
}

EXCLUDED = {
    "event_unclassified",
    "event_other_event",
}


def load_test_ids():
    test_ids = set()

    with open(PREDICTIONS_FILE, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            test_ids.add(row["block_id"])

    return test_ids


def main():
    test_ids = load_test_ids()
    populations = defaultdict(list)

    matched = set()

    with open(DATASET_FILE, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        event_columns = [
            column for column in reader.fieldnames
            if column.startswith("event_")
            and column not in EXCLUDED
        ]

        for row in reader:
            block_id = row["block_id"]

            if block_id not in test_ids:
                continue

            matched.add(block_id)

            counts = {
                column: int(float(row[column]))
                for column in event_columns
            }

            total_events = sum(counts.values())

            for name, (lower, upper) in POPULATIONS.items():
                if lower <= total_events <= upper:
                    populations[name].append({
                        "label": row["label"],
                        "features": counts,
                    })

    if matched != test_ids:
        raise ValueError(
            f"Test ID mismatch: "
            f"{len(test_ids - matched)} prediction IDs "
            f"were not found in the labelled dataset."
        )

    summaries = {}

    for name, records in populations.items():
        normal = sum(
            record["label"] == "Normal"
            for record in records
        )

        anomaly = sum(
            record["label"] == "Anomaly"
            for record in records
        )

        summaries[name] = records

        print(f"\n{name}")
        print("-" * 60)
        print("Total blocks:", len(records))
        print("Normal:", normal)
        print("Anomaly:", anomaly)

        if records:
            print(
                "Anomaly rate:",
                f"{anomaly / len(records) * 100:.2f}%"
            )

    first_name, second_name = POPULATIONS.keys()

    first = summaries[first_name]
    second = summaries[second_name]

    print("\nEVENT FEATURE COMPARISON")
    print("=" * 90)

    print(
        f"{'Feature':<42}"
        f"{'16-20 mean':>16}"
        f"{'21-25 mean':>16}"
        f"{'Difference':>16}"
    )

    print("-" * 90)

    for feature in event_columns:
        if not first or not second:
            continue

        first_mean = sum(
            record["features"][feature]
            for record in first
        ) / len(first)

        second_mean = sum(
            record["features"][feature]
            for record in second
        ) / len(second)

        if first_mean == 0 and second_mean == 0:
            continue

        print(
            f"{feature:<42}"
            f"{first_mean:>16.5f}"
            f"{second_mean:>16.5f}"
            f"{first_mean - second_mean:>16.5f}"
        )


if __name__ == "__main__":
    main()

