
from __future__ import annotations

import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data/processed/hdfs_block_dataset.csv"
OUTPUT_FILE = ROOT / "reports/feature_dependence_training.csv"

EXPECTED_ROWS = 575_061
EXPECTED_FEATURES = 26
EXPECTED_SIGNATURES = 92

EXPECTED_TRAIN = {
    "Normal": 422_289,
    "Anomaly": 11_786,
}

EXPECTED_TRAIN_ROWS = sum(EXPECTED_TRAIN.values())


def get_feature_columns(columns: list[str]) -> list[str]:
    excluded = {"event_unclassified", "event_other_event"}

    return [
        column
        for column in columns
        if column.startswith("event_") and column not in excluded
    ]


def make_signature(
    row: dict[str, str],
    feature_columns: list[str],
) -> tuple[int, ...]:
    return tuple(
        1 if int(row[column]) > 0 else 0
        for column in feature_columns
    )


def stable_key(signature: tuple[int, ...]) -> bytes:
    value = ",".join(map(str, signature)).encode("utf-8")
    return hashlib.blake2b(value, digest_size=8).digest()


def assign_groups(
    groups: dict[tuple[int, ...], dict[str, int]],
) -> tuple[dict[tuple[int, ...], str], dict[str, dict[str, int]]]:

    total_normal = sum(
        counts["Normal"] for counts in groups.values()
    )
    total_anomaly = sum(
        counts["Anomaly"] for counts in groups.values()
    )

    if total_normal == 0 or total_anomaly == 0:
        raise ValueError("Both classes must be present.")

    targets = {
        "train": (0.70 * total_normal, 0.70 * total_anomaly),
        "validation": (0.15 * total_normal, 0.15 * total_anomaly),
        "test": (0.15 * total_normal, 0.15 * total_anomaly),
    }

    assigned_counts = {
        split: {"Normal": 0, "Anomaly": 0}
        for split in targets
    }

    ordered_groups = sorted(
        groups,
        key=lambda signature: (
            -sum(groups[signature].values()),
            stable_key(signature),
        ),
    )

    assignment: dict[tuple[int, ...], str] = {}

    for signature in ordered_groups:
        normal = groups[signature]["Normal"]
        anomaly = groups[signature]["Anomaly"]

        best_split = None
        best_score = float("inf")

        for split in ("train", "validation", "test"):
            score = 0.0

            for candidate in targets:
                normal_count = assigned_counts[candidate]["Normal"]
                anomaly_count = assigned_counts[candidate]["Anomaly"]

                if candidate == split:
                    normal_count += normal
                    anomaly_count += anomaly

                target_normal, target_anomaly = targets[candidate]

                score += (
                    (normal_count - target_normal) / total_normal
                ) ** 2

                score += (
                    (anomaly_count - target_anomaly) / total_anomaly
                ) ** 2

            if score < best_score:
                best_score = score
                best_split = split

        if best_split is None:
            raise RuntimeError("Could not assign a signature.")

        assignment[signature] = best_split

        assigned_counts[best_split]["Normal"] += normal
        assigned_counts[best_split]["Anomaly"] += anomaly

    return assignment, assigned_counts


def reconstruct_training_partition():
    groups = defaultdict(
        lambda: {"Normal": 0, "Anomaly": 0}
    )

    rows = 0
    feature_columns = None

    print("Pass 1: reconstructing grouped signatures...")

    with DATA_FILE.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as handle:

        reader = csv.DictReader(handle)

        feature_columns = get_feature_columns(
            reader.fieldnames or []
        )

        if len(feature_columns) != EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {EXPECTED_FEATURES} features, "
                f"found {len(feature_columns)}."
            )

        for row in reader:
            label = row["label"]

            if label not in {"Normal", "Anomaly"}:
                raise ValueError(f"Invalid label: {label}")

            signature = make_signature(row, feature_columns)

            groups[signature][label] += 1
            rows += 1

    if rows != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} rows, found {rows:,}."
        )

    if len(groups) != EXPECTED_SIGNATURES:
        raise ValueError(
            f"Expected {EXPECTED_SIGNATURES} signatures, "
            f"found {len(groups)}."
        )

    assignment, split_counts = assign_groups(groups)

    train_counts = split_counts["train"]

    if train_counts != EXPECTED_TRAIN:
        raise ValueError(
            "Reconstructed training counts do not match "
            f"the verified partition: {train_counts}"
        )

    print(f"Dataset rows: {rows:,}")
    print(f"Unique signatures: {len(groups)}")
    print(f"Training rows: {sum(train_counts.values()):,}")
    print(f"Training Normal: {train_counts['Normal']:,}")
    print(f"Training Anomaly: {train_counts['Anomaly']:,}")
    print("Grouped partition verification: PASS")

    return feature_columns, assignment


def load_training_matrices(feature_columns, assignment):
    normal = np.zeros(
        (EXPECTED_TRAIN["Normal"], len(feature_columns)),
        dtype=np.uint8,
    )

    anomaly = np.zeros(
        (EXPECTED_TRAIN["Anomaly"], len(feature_columns)),
        dtype=np.uint8,
    )

    normal_index = 0
    anomaly_index = 0

    print("\nPass 2: extracting training-only feature matrix...")

    with DATA_FILE.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as handle:

        reader = csv.DictReader(handle)

        for row in reader:
            signature = make_signature(row, feature_columns)

            if assignment[signature] != "train":
                continue

            label = row["label"]

            if label == "Normal":
                if normal_index >= len(normal):
                    raise ValueError("Unexpected Normal row count.")

                normal[normal_index] = signature
                normal_index += 1

            else:
                if anomaly_index >= len(anomaly):
                    raise ValueError("Unexpected Anomaly row count.")

                anomaly[anomaly_index] = signature
                anomaly_index += 1

    if normal_index != len(normal):
        raise ValueError("Normal training row count mismatch.")

    if anomaly_index != len(anomaly):
        raise ValueError("Anomaly training row count mismatch.")

    print("Training matrix extraction: PASS")

    return {
        "Normal": normal,
        "Anomaly": anomaly,
    }


def calculate_dependence(
    matrix: np.ndarray,
    feature_columns: list[str],
    label: str,
) -> list[dict[str, int | float | str]]:

    sample_count = len(matrix)

    if sample_count == 0:
        raise ValueError(f"No samples for class {label}.")

    # uint32 is sufficient because the maximum count is below 2^32.
    binary = matrix.astype(np.uint32, copy=False)

    # Joint occurrence counts for every feature pair.
    joint_counts = binary.T @ binary

    # Marginal occurrence counts.
    marginal_counts = binary.sum(axis=0, dtype=np.uint64)

    results = []

    for i in range(len(feature_columns)):
        for j in range(i + 1, len(feature_columns)):

            n11 = int(joint_counts[i, j])
            n1 = int(marginal_counts[i])
            n2 = int(marginal_counts[j])

            n10 = n1 - n11
            n01 = n2 - n11
            n00 = sample_count - n11 - n10 - n01

            p1 = n1 / sample_count
            p2 = n2 / sample_count

            observed_joint = n11 / sample_count
            expected_joint = p1 * p2

            lift = (
                observed_joint / expected_joint
                if expected_joint > 0
                else float("nan")
            )

            denominator = math.sqrt(
                n1
                * (sample_count - n1)
                * n2
                * (sample_count - n2)
            )

            phi = (
                (n11 * n00 - n10 * n01) / denominator
                if denominator > 0
                else float("nan")
            )

            results.append({
                "class": label,
                "feature_a": feature_columns[i],
                "feature_b": feature_columns[j],
                "class_samples": sample_count,
                "joint_count": n11,
                "support": observed_joint,
                "p_feature_a": p1,
                "p_feature_b": p2,
                "observed_joint_probability": observed_joint,
                "expected_joint_probability": expected_joint,
                "lift": lift,
                "phi_correlation": phi,
                "absolute_phi": abs(phi),
                "joint_probability_difference": (
                    observed_joint - expected_joint
                ),
            })

    results.sort(
        key=lambda row: (
            -row["absolute_phi"]
            if math.isfinite(row["absolute_phi"])
            else float("inf")
        )
    )

    return results


def write_results(results):
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not results:
        raise ValueError("No dependence results generated.")

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults written to: {OUTPUT_FILE}")


def print_top_results(results, label, limit=15):
    selected = [
        row for row in results
        if row["class"] == label
    ]

    print(f"\n--- TOP {limit} DEPENDENCIES: {label.upper()} ---")

    print(
        f"{'Feature A':38} "
        f"{'Feature B':38} "
        f"{'Phi':>9} "
        f"{'Lift':>9} "
        f"{'Joint N':>10}"
    )

    for row in selected[:limit]:
        print(
            f"{row['feature_a'][:38]:38} "
            f"{row['feature_b'][:38]:38} "
            f"{row['phi_correlation']:9.4f} "
            f"{row['lift']:9.3f} "
            f"{row['joint_count']:10,d}"
        )


def main():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    feature_columns, assignment = (
        reconstruct_training_partition()
    )

    matrices = load_training_matrices(
        feature_columns,
        assignment,
    )

    all_results = []

    for label, matrix in matrices.items():
        print(f"\nCalculating {label} feature dependence...")

        results = calculate_dependence(
            matrix,
            feature_columns,
            label,
        )

        all_results.extend(results)

    write_results(all_results)

    print_top_results(all_results, "Normal")
    print_top_results(all_results, "Anomaly")

    print("\n--- ANALYSIS SUMMARY ---")
    print(f"Predictors: {len(feature_columns)}")
    print(
        "Pairs per class: "
        f"{len(feature_columns) * (len(feature_columns) - 1) // 2}"
    )
    print(f"Total dependence measurements: {len(all_results)}")
    print("Partition: training only")
    print("Validation/test labels accessed: NO")
    print("Existing datasets modified: NO")
    print("Existing reports overwritten: NO")


if __name__ == "__main__":
    main()
