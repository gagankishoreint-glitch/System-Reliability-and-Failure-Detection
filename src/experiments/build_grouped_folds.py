
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

DATASET = Path("data/processed/hdfs_block_dataset.csv")
OUTPUT = Path("reports/grouped_five_fold_manifest.csv")

N_FOLDS = 5
SEED = "hdfs-grouped-cv-v1"

EXCLUDED_FEATURES = {
    "event_unclassified",
    "event_other_event",
}


def signature_for(row, feature_columns):
    return tuple(
        1 if int(float(row[column])) > 0 else 0
        for column in feature_columns
    )


def stable_hash(value):
    return hashlib.blake2b(
        repr(value).encode("utf-8"),
        digest_size=16,
    ).hexdigest()


def main():
    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    groups = defaultdict(lambda: {
        "Normal": 0,
        "Anomaly": 0,
        "rows": [],
    })

    with DATASET.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Dataset has no header.")

        required = {"block_id", "label"}
        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        feature_columns = [
            column
            for column in reader.fieldnames
            if column.startswith("event_")
            and column not in EXCLUDED_FEATURES
        ]

        if not feature_columns:
            raise ValueError("No event features were selected.")

        seen_ids = set()

        for row in reader:
            block_id = row["block_id"]
            label = row["label"]

            if not block_id:
                raise ValueError("Found an empty block_id.")

            if block_id in seen_ids:
                raise ValueError(f"Duplicate block_id: {block_id}")

            seen_ids.add(block_id)

            if label not in {"Normal", "Anomaly"}:
                raise ValueError(
                    f"Unexpected label {label!r} for {block_id}"
                )

            signature = signature_for(row, feature_columns)

            groups[signature]["rows"].append(
                (block_id, label)
            )
            groups[signature][label] += 1

    if len(groups) < N_FOLDS:
        raise ValueError("Fewer signature groups than folds.")

    total_normal = sum(g["Normal"] for g in groups.values())
    total_anomaly = sum(g["Anomaly"] for g in groups.values())

    target_normal = total_normal / N_FOLDS
    target_anomaly = total_anomaly / N_FOLDS

    # Large groups are assigned first. The stable hash makes
    # tie-breaking reproducible.
    ordered_groups = sorted(
        groups.items(),
        key=lambda item: (
            -len(item[1]["rows"]),
            stable_hash((SEED, item[0])),
        ),
    )

    fold_counts = [
        {"Normal": 0, "Anomaly": 0, "groups": 0}
        for _ in range(N_FOLDS)
    ]

    assignments = {}

    for signature, stats in ordered_groups:
        best_fold = None
        best_score = None

        for fold_index in range(N_FOLDS):
            candidate_score = 0.0

            for index, counts in enumerate(fold_counts):
                normal = counts["Normal"]
                anomaly = counts["Anomaly"]

                if index == fold_index:
                    normal += stats["Normal"]
                    anomaly += stats["Anomaly"]

                candidate_score += (
                    (normal - target_normal) / max(target_normal, 1)
                ) ** 2

                candidate_score += (
                    (anomaly - target_anomaly) / max(target_anomaly, 1)
                ) ** 2

            tie_break = stable_hash(
                (SEED, signature, fold_index)
            )

            score = (candidate_score, tie_break)

            if best_score is None or score < best_score:
                best_score = score
                best_fold = fold_index

        assignments[signature] = best_fold

        fold_counts[best_fold]["Normal"] += stats["Normal"]
        fold_counts[best_fold]["Anomaly"] += stats["Anomaly"]
        fold_counts[best_fold]["groups"] += 1

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    total_written = 0

    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "block_id",
            "actual_label",
            "signature_hash",
            "fold",
        ])

        for signature, stats in groups.items():
            fold = assignments[signature]

            for block_id, label in stats["rows"]:
                writer.writerow([
                    block_id,
                    label,
                    stable_hash(signature),
                    fold,
                ])
                total_written += 1

    # Independent structural checks on the assignment.
    signature_folds = defaultdict(set)
    block_ids = set()

    with OUTPUT.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            block_id = row["block_id"]
            signature_hash = row["signature_hash"]
            fold = int(row["fold"])

            if block_id in block_ids:
                raise AssertionError(
                    f"Duplicate block in manifest: {block_id}"
                )

            if not 0 <= fold < N_FOLDS:
                raise AssertionError(f"Invalid fold: {fold}")

            block_ids.add(block_id)
            signature_folds[signature_hash].add(fold)

    if any(len(folds) != 1 for folds in signature_folds.values()):
        raise AssertionError("A signature appears in multiple folds.")

    if total_written != sum(len(g["rows"]) for g in groups.values()):
        raise AssertionError("Manifest row count mismatch.")

    print(f"Dataset rows: {len(seen_ids):,}")
    print(f"Selected features: {len(feature_columns)}")
    print(f"Unique signatures: {len(groups)}")
    print(f"Folds: {N_FOLDS}")
    print(f"Manifest rows: {total_written:,}")

    print("\n--- FOLD DISTRIBUTION ---")

    for index, counts in enumerate(fold_counts):
        total = counts["Normal"] + counts["Anomaly"]
        anomaly_rate = (
            counts["Anomaly"] / total if total else 0
        )

        print(f"\nFOLD {index}")
        print(f"Blocks: {total:,}")
        print(f"Normal: {counts['Normal']:,}")
        print(f"Anomaly: {counts['Anomaly']:,}")
        print(f"Signatures: {counts['groups']}")
        print(f"Anomaly rate: {anomaly_rate:.4%}")

    print("\n--- VALIDATION ---")
    print(f"Unique block IDs: {len(block_ids):,}")
    print(f"Unique signature assignments: {len(signature_folds)}")
    print("No signature crosses folds: PASS")
    print("No duplicate block IDs: PASS")
    print("All blocks assigned: PASS")
    print(f"Manifest saved: {OUTPUT}")
    print("\nFIVE-FOLD ASSIGNMENT: PASSED")


if __name__ == "__main__":
    main()
