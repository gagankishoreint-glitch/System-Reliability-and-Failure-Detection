
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

TEMPORAL = ROOT / "data/processed/hdfs_temporal_features.csv"
LABELED = ROOT / "data/processed/hdfs_block_dataset.csv"


def main():
    print("Loading temporal features...")

    temporal = {}

    with TEMPORAL.open(newline="") as handle:
        for row in csv.DictReader(handle):
            block_id = row["block_id"]

            if block_id in temporal:
                raise ValueError(f"Duplicate temporal block: {block_id}")

            temporal[block_id] = {
                "event_count": int(row["event_count"]),
                "duration": int(row["observed_duration_seconds"]),
                "zero_gap_fraction": float(row["zero_gap_fraction"]),
                "mean_positive_gap": float(
                    row["mean_positive_gap_seconds"]
                ),
                "maximum_positive_gap": int(
                    row["maximum_positive_gap_seconds"]
                ),
            }

    print(f"Temporal blocks: {len(temporal):,}")
    print("Checking against labelled dataset...")

    seen = set()
    unmatched = 0
    event_count_mismatches = 0

    class_values = {
        "Normal": {
            "duration": [],
            "zero_gap_fraction": [],
            "mean_positive_gap": [],
            "maximum_positive_gap": [],
        },
        "Anomaly": {
            "duration": [],
            "zero_gap_fraction": [],
            "mean_positive_gap": [],
            "maximum_positive_gap": [],
        },
    }

    labels = {"Normal": 0, "Anomaly": 0}

    with LABELED.open(newline="") as handle:
        reader = csv.DictReader(handle)

        for row in reader:
            block_id = row["block_id"]
            label = row["label"]

            if label not in class_values:
                raise ValueError(f"Unexpected label: {label}")

            labels[label] += 1
            seen.add(block_id)

            features = temporal.get(block_id)

            if features is None:
                unmatched += 1
                continue

            expected_count = int(row["total_event_count"])

            if features["event_count"] != expected_count:
                event_count_mismatches += 1

            for name, key in [
                ("duration", "duration"),
                ("zero_gap_fraction", "zero_gap_fraction"),
                ("mean_positive_gap", "mean_positive_gap"),
                ("maximum_positive_gap", "maximum_positive_gap"),
            ]:
                class_values[label][name].append(features[key])

    extra_temporal_ids = set(temporal) - seen

    if unmatched or extra_temporal_ids or event_count_mismatches:
        raise ValueError(
            "Temporal validation failed: "
            f"unmatched={unmatched}, "
            f"extra={len(extra_temporal_ids)}, "
            f"event_count_mismatches={event_count_mismatches}"
        )

    print("\nIDENTITY AND EVENT COUNT VALIDATION")
    print(f"Labelled blocks: {len(seen):,}")
    print(f"Temporal blocks: {len(temporal):,}")
    print(f"Unmatched labelled blocks: {unmatched}")
    print(f"Extra temporal blocks: {len(extra_temporal_ids)}")
    print(f"Event count mismatches: {event_count_mismatches}")

    print("\nCLASS COUNTS")
    for label, count in labels.items():
        print(f"{label}: {count:,}")

    print("\nTEMPORAL FEATURE DISTRIBUTIONS")

    for label, features in class_values.items():
        print(f"\n{label.upper()}")

        for name, values in features.items():
            values = np.asarray(values, dtype=np.float64)

            q25, median, q75 = np.percentile(
                values, [25, 50, 75]
            )

            print(
                f"{name}: "
                f"mean={values.mean():.6f}, "
                f"median={median:.6f}, "
                f"q25={q25:.6f}, "
                f"q75={q75:.6f}"
            )

    print("\nVALIDATION PASSED")


if __name__ == "__main__":
    main()
