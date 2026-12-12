
import csv
import json
import sqlite3
import tempfile

from pathlib import Path

from src.features.block_feature_extractor import (
    FEATURES,
    iter_log_features,
)


ROOT = Path(__file__).resolve().parents[2]

RAW_LOG = ROOT / "data" / "raw" / "HDFS.log"

REFERENCE_FILE = (
    ROOT / "data" / "processed"
    / "hdfs_block_dataset.csv"
)

REPORT_DIR = ROOT / "reports"

MISMATCH_FILE = REPORT_DIR / "raw_pipeline_parity_mismatches.csv"
SUMMARY_FILE = REPORT_DIR / "raw_pipeline_parity_summary.json"

BATCH_SIZE = 25_000


def create_database(connection):
    connection.execute("""
        CREATE TABLE generated_counts (
            block_id TEXT NOT NULL,
            feature TEXT NOT NULL,
            event_count INTEGER NOT NULL,
            PRIMARY KEY (block_id, feature)
        ) WITHOUT ROWID
    """)

    connection.execute("""
        CREATE TABLE reference_blocks (
            block_id TEXT PRIMARY KEY
        ) WITHOUT ROWID
    """)


def generate_features(connection):
    print("\nPHASE 1: RAW LOG → FEATURES")
    print("=" * 65)

    generated_blocks = 0
    nonzero_features = 0
    batch = []

    for block_id, features in iter_log_features(RAW_LOG):
        generated_blocks += 1

        if len(features) != len(FEATURES):
            raise ValueError(
                f"Incorrect feature count for {block_id}"
            )

        for feature in FEATURES:
            value = features[feature]

            if not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"Invalid value: {block_id}, {feature}, {value}"
                )

            if value:
                batch.append((block_id, feature, value))
                nonzero_features += 1

        if len(batch) >= BATCH_SIZE:
            with connection:
                connection.executemany(
                    """
                    INSERT INTO generated_counts
                    (block_id, feature, event_count)
                    VALUES (?, ?, ?)
                    """,
                    batch,
                )
            batch.clear()

        if generated_blocks % 100_000 == 0:
            print(
                f"Generated {generated_blocks:,} blocks | "
                f"Nonzero feature values: {nonzero_features:,}"
            )

    if batch:
        with connection:
            connection.executemany(
                """
                INSERT INTO generated_counts
                (block_id, feature, event_count)
                VALUES (?, ?, ?)
                """,
                batch,
            )

    print("\nRaw pipeline feature generation complete.")
    print("Generated blocks:", f"{generated_blocks:,}")
    print("Nonzero feature values:", f"{nonzero_features:,}")

    return {
        "generated_blocks": generated_blocks,
        "nonzero_feature_values": nonzero_features,
    }


def compare_reference(connection):
    print("\nPHASE 2: REFERENCE COMPARISON")
    print("=" * 65)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    compared_blocks = 0
    mismatched_blocks = 0
    mismatch_cells = 0
    reference_rows = 0

    with REFERENCE_FILE.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as source, MISMATCH_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as mismatch_output:

        reader = csv.DictReader(source)

        required = {"block_id", "label"} | set(FEATURES)
        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Reference dataset missing columns: {missing}"
            )

        writer = csv.DictWriter(
            mismatch_output,
            fieldnames=[
                "block_id",
                "feature",
                "expected",
                "observed",
                "difference",
            ],
        )
        writer.writeheader()

        for row in reader:
            reference_rows += 1
            block_id = row["block_id"]

            try:
                connection.execute(
                    "INSERT INTO reference_blocks (block_id) VALUES (?)",
                    (block_id,),
                )
            except sqlite3.IntegrityError:
                raise ValueError(
                    f"Duplicate reference block ID: {block_id}"
                )

            generated = dict(
                connection.execute(
                    """
                    SELECT feature, event_count
                    FROM generated_counts
                    WHERE block_id = ?
                    """,
                    (block_id,),
                ).fetchall()
            )

            block_mismatch = False

            for feature in FEATURES:
                try:
                    expected = int(row[feature])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Invalid reference value: "
                        f"{block_id}, {feature}, {row[feature]}"
                    )

                observed = generated.get(feature, 0)

                if expected != observed:
                    block_mismatch = True
                    mismatch_cells += 1

                    writer.writerow({
                        "block_id": block_id,
                        "feature": feature,
                        "expected": expected,
                        "observed": observed,
                        "difference": observed - expected,
                    })

            compared_blocks += 1

            if block_mismatch:
                mismatched_blocks += 1

            if compared_blocks % 100_000 == 0:
                print(
                    f"Compared {compared_blocks:,} blocks | "
                    f"Mismatched: {mismatched_blocks:,}"
                )

    extra_generated_blocks = connection.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT block_id
            FROM generated_counts
        ) AS generated
        LEFT JOIN reference_blocks AS reference
        ON generated.block_id = reference.block_id
        WHERE reference.block_id IS NULL
    """).fetchone()[0]

    reference_without_generated_features = connection.execute("""
        SELECT COUNT(*)
        FROM reference_blocks AS reference
        LEFT JOIN (
            SELECT DISTINCT block_id
            FROM generated_counts
        ) AS generated
        ON reference.block_id = generated.block_id
        WHERE generated.block_id IS NULL
    """).fetchone()[0]

    print("\nComparison complete.")
    print("Reference rows:", f"{reference_rows:,}")
    print("Compared blocks:", f"{compared_blocks:,}")
    print("Mismatched blocks:", f"{mismatched_blocks:,}")
    print("Mismatched feature values:", f"{mismatch_cells:,}")
    print("Extra generated blocks:", f"{extra_generated_blocks:,}")
    print(
        "Reference blocks without generated features:",
        f"{reference_without_generated_features:,}",
    )

    return {
        "reference_rows": reference_rows,
        "compared_blocks": compared_blocks,
        "mismatched_blocks": mismatched_blocks,
        "mismatch_cells": mismatch_cells,
        "extra_generated_blocks": extra_generated_blocks,
        "reference_without_generated_features": (
            reference_without_generated_features
        ),
    }


def main():
    if not RAW_LOG.exists():
        raise FileNotFoundError(RAW_LOG)

    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(REFERENCE_FILE)

    print("=" * 65)
    print("END-TO-END HDFS RAW PIPELINE VALIDATION")
    print("=" * 65)

    print("Raw log:", RAW_LOG)
    print("Reference:", REFERENCE_FILE)
    print("Features:", len(FEATURES))

    with tempfile.TemporaryDirectory(
        prefix="hdfs_raw_pipeline_"
    ) as temporary_directory:

        database_path = (
            Path(temporary_directory) / "raw_pipeline.sqlite"
        )

        connection = sqlite3.connect(database_path)

        try:
            connection.execute("PRAGMA journal_mode = OFF")
            connection.execute("PRAGMA synchronous = OFF")
            connection.execute("PRAGMA cache_size = -100000")

            create_database(connection)

            generation = generate_features(connection)
            comparison = compare_reference(connection)

        finally:
            connection.close()

    passed = (
        generation["generated_blocks"] == 575_061
        and comparison["compared_blocks"] == 575_061
        and comparison["mismatched_blocks"] == 0
        and comparison["mismatch_cells"] == 0
        and comparison["extra_generated_blocks"] == 0
        and comparison["reference_without_generated_features"] == 0
    )

    summary = {
        "validation": "PASS" if passed else "FAIL",
        "feature_count": len(FEATURES),
        "generation": generation,
        "comparison": comparison,
        "feature_order": list(FEATURES),
    }

    with SUMMARY_FILE.open("w", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)

    print("\n" + "=" * 65)
    print("FINAL RESULT")
    print("=" * 65)

    print("Raw pipeline parity:", "PASS" if passed else "FAIL")
    print("Mismatch report:", MISMATCH_FILE)
    print("Summary report:", SUMMARY_FILE)

    if not passed:
        raise SystemExit(
            "Validation failed. Inspect the mismatch report."
        )

    print(
        "\nRaw-log parsing, classification and aggregation "
        "reproduced all 26 reference features."
    )


if __name__ == "__main__":
    main()
