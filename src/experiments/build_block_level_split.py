
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

DATASET = Path("data/processed/hdfs_block_dataset.csv")
OUTPUT = Path("reports/block_level_holdout_manifest.csv")

SEED = "hdfs-block-level-split-v1"

TRAIN_RATIO = 0.70
CALIBRATION_RATIO = 0.15
EVALUATION_RATIO = 0.15

EXCLUDED_FEATURES = {
    "event_unclassified",
    "event_other_event",
}


def stable_hash(value):
    return hashlib.blake2b(
        f"{SEED}:{value}".encode("utf-8"),
        digest_size=16,
    ).hexdigest()


def assign_partition(rows):
    """
    Split one label stratum deterministically.

    Sorting by a stable hash makes assignment independent
    of the original CSV row order.
    """
    rows = sorted(
        rows,
        key=lambda row: stable_hash(row["block_id"]),
    )

    total = len(rows)

    train_end = int(total * TRAIN_RATIO)
    calibration_end = int(
        total * (TRAIN_RATIO + CALIBRATION_RATIO)
    )

    assignments = {}

    for index, row in enumerate(rows):
        if index < train_end:
            partition = "train"
        elif index < calibration_end:
            partition = "calibration"
        else:
            partition = "evaluation"

        assignments[row["block_id"]] = partition

    return assignments


def make_signature(row, feature_columns):
    return tuple(
        1 if float(row[column]) > 0 else 0
        for column in feature_columns
    )


def main():
    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    label_groups = defaultdict(list)
    signatures_by_block = {}
    seen_ids = set()

    with DATASET.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Dataset has no header.")

        required = {"block_id", "label"}
        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        feature_columns = [
            column
            for column in reader.fieldnames
            if column.startswith("event_")
            and column not in EXCLUDED_FEATURES
        ]

        if len(feature_columns) != 26:
            raise ValueError(
                f"Expected 26 features, found {len(feature_columns)}"
            )

        for row in reader:
            block_id = row["block_id"]
            label = row["label"]

            if not block_id:
                raise ValueError("Empty block_id found.")

            if block_id in seen_ids:
                raise ValueError(
                    f"Duplicate block ID: {block_id}"
                )

            if label not in {"Normal", "Anomaly"}:
                raise ValueError(
                    f"Unexpected label: {label!r}"
                )

            seen_ids.add(block_id)

            signature = make_signature(
                row,
                feature_columns,
            )

            signatures_by_block[block_id] = signature

            label_groups[label].append({
                "block_id": block_id,
                "label": label,
            })

    assignments = {}

    for label, rows in label_groups.items():
        assignments.update(assign_partition(rows))

    if set(assignments) != seen_ids:
        raise AssertionError(
            "Some blocks were not assigned exactly once."
        )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    partition_counts = {
        name: Counter()
        for name in ("train", "calibration", "evaluation")
    }

    signature_partitions = defaultdict(set)

    with OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "block_id",
            "actual_label",
            "signature_hash",
            "partition",
        ])

        for label, rows in label_groups.items():
            for row in rows:
                block_id = row["block_id"]
                partition = assignments[block_id]
                signature = signatures_by_block[block_id]

                signature_hash = hashlib.blake2b(
                    repr(signature).encode("utf-8"),
                    digest_size=16,
                ).hexdigest()

                writer.writerow([
                    block_id,
                    label,
                    signature_hash,
                    partition,
                ])

                partition_counts[partition][label] += 1
                signature_partitions[signature_hash].add(
                    partition
                )

    print(f"Dataset rows: {len(seen_ids):,}")
    print(f"Selected features: {len(feature_columns)}")
    print(
        "Unique signatures:",
        len(set(signatures_by_block.values())),
    )

    print("\n--- PARTITION DISTRIBUTION ---")

    for partition in (
        "train",
        "calibration",
        "evaluation",
    ):
        counts = partition_counts[partition]

        normal = counts["Normal"]
        anomaly = counts["Anomaly"]
        total = normal + anomaly

        print(f"\n{partition.upper()}")
        print(f"Blocks: {total:,}")
        print(f"Normal: {normal:,}")
        print(f"Anomaly: {anomaly:,}")
        print(
            "Anomaly rate:",
            f"{anomaly / total:.4%}" if total else "N/A",
        )

    overlapping_signatures = sum(
        1
        for partitions in signature_partitions.values()
        if len(partitions) > 1
    )

    print("\n--- VALIDATION ---")
    print(f"Unique block IDs: {len(seen_ids):,}")
    print(
        "Assigned blocks:",
        sum(sum(c.values()) for c in partition_counts.values()),
    )
    print(
        "Signatures appearing in multiple partitions:",
        overlapping_signatures,
    )
    print("Duplicate block IDs: NONE")
    print("Missing block assignments: NONE")

    if overlapping_signatures == 0:
        print(
            "WARNING: No signature overlap detected; "
            "inspect the split design."
        )
    else:
        print(
            "Signature overlap: PRESENT (intentional)"
        )

    print(f"\nManifest saved: {OUTPUT}")
    print("\nBLOCK-LEVEL SPLIT: PASSED")


if __name__ == "__main__":
    main()
