
import csv
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

EVENT_FILE = (
    ROOT / "data" / "intermediate"
    / "unified_block_events_v2.csv"
)

REFERENCE_FILE = (
    ROOT / "data" / "processed"
    / "hdfs_block_dataset.csv"
)

REPORT_DIR = ROOT / "reports"

MISMATCH_FILE = REPORT_DIR / "feature_parity_mismatches.csv"
SUMMARY_FILE = REPORT_DIR / "feature_parity_summary.json"


# Exact model feature order.
FEATURES = [
    "event_receiving_block",
    "event_block_map_updated",
    "event_packetresponder_terminating",
    "event_block_received",
    "event_block_file_deletion",
    "event_delete",
    "event_allocateBlock",
    "event_block_served",
    "event_block_serving_exception",
    "event_block_verification_succeeded",
    "event_block_transfer_received",
    "event_transfer_thread_started",
    "event_replication_request",
    "event_block_transmitted",
    "event_writeblock_exception",
    "event_empty_packet_received",
    "event_unowned_block_registration_request",
    "event_redundant_registration_request",
    "event_block_receiver_exception",
    "event_packet_responder_interrupted",
    "event_packetresponder_exception",
    "event_block_file_offset_changed",
    "event_replication_timeout",
    "event_existing_block_detected",
    "event_block_transfer_failed",
    "event_remove_from_needed_replications",
]

# The intermediate event names map directly to the suffix
# of the corresponding model feature name.
EVENT_TO_FEATURE = {
    feature.removeprefix("event_"): feature
    for feature in FEATURES
}


BATCH_SIZE = 25_000

UPSERT_SQL = """
INSERT INTO event_counts (block_id, event_type, event_count)
VALUES (?, ?, 1)
ON CONFLICT(block_id, event_type)
DO UPDATE SET event_count = event_count + 1
"""


def validate_input_files():
    if not EVENT_FILE.exists():
        raise FileNotFoundError(EVENT_FILE)

    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(REFERENCE_FILE)


def create_database(connection):
    connection.execute("""
        CREATE TABLE event_counts (
            block_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            event_count INTEGER NOT NULL,
            PRIMARY KEY (block_id, event_type)
        ) WITHOUT ROWID
    """)

    connection.execute("""
        CREATE TABLE reference_blocks (
            block_id TEXT PRIMARY KEY
        ) WITHOUT ROWID
    """)


def aggregate_events(connection):
    print("\nPHASE 1: AGGREGATING EVENT RECORDS")
    print("=" * 65)

    batch = []
    event_rows = 0
    recognized_rows = 0
    ignored_rows = 0

    event_type_counts = Counter()
    ignored_event_counts = Counter()

    with EVENT_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as source:

        reader = csv.DictReader(source)

        required = {
            "block_id",
            "event_type",
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Intermediate CSV missing columns: "
                f"{required - set(reader.fieldnames or [])}"
            )

        with connection:
            for row in reader:
                event_rows += 1

                block_id = row["block_id"]
                event_type = row["event_type"]

                if not block_id:
                    raise ValueError(
                        f"Empty block ID at event row {event_rows}"
                    )

                if event_type in EVENT_TO_FEATURE:
                    batch.append((block_id, event_type))
                    recognized_rows += 1
                    event_type_counts[event_type] += 1

                else:
                    ignored_rows += 1
                    ignored_event_counts[event_type] += 1

                if len(batch) >= BATCH_SIZE:
                    connection.executemany(UPSERT_SQL, batch)
                    batch.clear()

                if event_rows % 1_000_000 == 0:
                    print(
                        f"Processed {event_rows:,} event rows | "
                        f"Recognized: {recognized_rows:,} | "
                        f"Ignored: {ignored_rows:,}"
                    )

            if batch:
                connection.executemany(UPSERT_SQL, batch)

    unique_blocks = connection.execute(
        "SELECT COUNT(DISTINCT block_id) FROM event_counts"
    ).fetchone()[0]

    print("\nAggregation complete.")
    print("Total event rows:", f"{event_rows:,}")
    print("Recognized event rows:", f"{recognized_rows:,}")
    print("Ignored event rows:", f"{ignored_rows:,}")
    print("Blocks with recognized events:", f"{unique_blocks:,}")

    return {
        "event_rows": event_rows,
        "recognized_rows": recognized_rows,
        "ignored_rows": ignored_rows,
        "unique_blocks": unique_blocks,
        "event_type_counts": dict(event_type_counts),
        "ignored_event_counts": dict(ignored_event_counts),
    }


def compare_features(connection):
    print("\nPHASE 2: COMPARING FEATURES")
    print("=" * 65)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    compared_blocks = 0
    mismatched_blocks = 0
    mismatch_cells = 0
    reference_rows = 0

    reference_ids = set()

    with REFERENCE_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as source, MISMATCH_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as mismatch_output:

        reader = csv.DictReader(source)

        required = {"block_id", "label"} | set(FEATURES)

        missing_columns = required - set(reader.fieldnames or [])

        if missing_columns:
            raise ValueError(
                f"Reference dataset missing columns: {missing_columns}"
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

            if not block_id:
                raise ValueError(
                    f"Empty block ID in reference row {reference_rows}"
                )

            try:
                connection.execute(
                    "INSERT INTO reference_blocks (block_id) VALUES (?)",
                    (block_id,),
                )
            except sqlite3.IntegrityError:
                raise ValueError(
                    f"Duplicate block ID in reference dataset: {block_id}"
                )

            observed_counts = dict(
                connection.execute(
                    """
                    SELECT event_type, event_count
                    FROM event_counts
                    WHERE block_id = ?
                    """,
                    (block_id,),
                ).fetchall()
            )

            block_has_mismatch = False

            for feature in FEATURES:
                event_type = feature.removeprefix("event_")

                try:
                    expected = int(row[feature])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Invalid expected count for "
                        f"{block_id}, {feature}: {row[feature]}"
                    )

                observed = observed_counts.get(event_type, 0)

                if expected != observed:
                    block_has_mismatch = True
                    mismatch_cells += 1

                    writer.writerow({
                        "block_id": block_id,
                        "feature": feature,
                        "expected": expected,
                        "observed": observed,
                        "difference": observed - expected,
                    })

            compared_blocks += 1

            if block_has_mismatch:
                mismatched_blocks += 1

            if compared_blocks % 100_000 == 0:
                print(
                    f"Compared {compared_blocks:,} blocks | "
                    f"Mismatched: {mismatched_blocks:,}"
                )

    # Check for blocks present in the event aggregation but absent
    # from the reference dataset.
    extra_aggregated_blocks = connection.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT block_id
            FROM event_counts
        ) AS aggregated
        LEFT JOIN reference_blocks AS reference
        ON aggregated.block_id = reference.block_id
        WHERE reference.block_id IS NULL
    """).fetchone()[0]

    # Check reference blocks that have no recognized event rows.
    reference_blocks_without_events = connection.execute("""
        SELECT COUNT(*)
        FROM reference_blocks AS reference
        LEFT JOIN (
            SELECT DISTINCT block_id
            FROM event_counts
        ) AS aggregated
        ON reference.block_id = aggregated.block_id
        WHERE aggregated.block_id IS NULL
    """).fetchone()[0]

    print("\nComparison complete.")
    print("Reference rows:", f"{reference_rows:,}")
    print("Compared blocks:", f"{compared_blocks:,}")
    print("Mismatched blocks:", f"{mismatched_blocks:,}")
    print("Mismatched feature values:", f"{mismatch_cells:,}")
    print(
        "Aggregated blocks absent from reference:",
        f"{extra_aggregated_blocks:,}",
    )
    print(
        "Reference blocks without recognized events:",
        f"{reference_blocks_without_events:,}",
    )

    return {
        "reference_rows": reference_rows,
        "compared_blocks": compared_blocks,
        "mismatched_blocks": mismatched_blocks,
        "mismatch_cells": mismatch_cells,
        "extra_aggregated_blocks": extra_aggregated_blocks,
        "reference_blocks_without_events": (
            reference_blocks_without_events
        ),
    }


def main():
    validate_input_files()

    print("=" * 65)
    print("HDFS FEATURE PARITY VALIDATION")
    print("=" * 65)

    print("Event file:", EVENT_FILE)
    print("Reference file:", REFERENCE_FILE)
    print("Model features:", len(FEATURES))

    with tempfile.TemporaryDirectory(
        prefix="hdfs_feature_parity_"
    ) as temporary_directory:

        database_path = (
            Path(temporary_directory) / "feature_counts.sqlite"
        )

        connection = sqlite3.connect(database_path)

        try:
            connection.execute("PRAGMA journal_mode = OFF")
            connection.execute("PRAGMA synchronous = OFF")
            connection.execute("PRAGMA temp_store = FILE")
            connection.execute("PRAGMA cache_size = -100000")

            create_database(connection)

            aggregation = aggregate_events(connection)
            comparison = compare_features(connection)

        finally:
            connection.close()

    passed = (
        comparison["mismatched_blocks"] == 0
        and comparison["mismatch_cells"] == 0
        and comparison["extra_aggregated_blocks"] == 0
        and comparison["reference_blocks_without_events"] == 0
        and comparison["compared_blocks"] == 575_061
    )

    summary = {
        "validation": "PASS" if passed else "FAIL",
        "model_feature_count": len(FEATURES),
        "aggregation": aggregation,
        "comparison": comparison,
        "feature_order": FEATURES,
    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8"
    ) as output:
        json.dump(summary, output, indent=2)

    print("\n" + "=" * 65)
    print("FINAL RESULT")
    print("=" * 65)

    print("Feature parity:", "PASS" if passed else "FAIL")
    print("Mismatch report:", MISMATCH_FILE)
    print("Summary report:", SUMMARY_FILE)

    if not passed:
        print(
            "\nInvestigate the mismatch CSV before "
            "using the new feature extractor."
        )
        raise SystemExit(1)

    print(
        "\nAll 26 event-count features match the "
        "reference dataset for all validated blocks."
    )


if __name__ == "__main__":
    main()
