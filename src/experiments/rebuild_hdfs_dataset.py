
import csv
import json
import sqlite3
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

EVENT_FILE = ROOT / "data/intermediate/unified_block_events_v2.csv"
LABEL_FILE = ROOT / "data/preprocessed/anomaly_label.csv"
REFERENCE_FILE = ROOT / "data/processed/hdfs_block_dataset.csv"

OUTPUT_FILE = ROOT / "data/processed/hdfs_block_dataset_rebuilt.csv"
REPORT_FILE = ROOT / "reports/dataset_reconstruction_validation.json"
MISMATCH_FILE = ROOT / "reports/dataset_reconstruction_mismatches.csv"

BATCH_SIZE = 25_000

EVENT_FEATURES = (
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
)

COMPONENTS = (
    "dfs.FSNamesystem",
    "dfs.DataNode$PacketResponder",
    "dfs.DataNode$DataXceiver",
    "dfs.FSDataset",
    "dfs.DataBlockScanner",
    "dfs.DataNode",
    "dfs.DataNode$DataTransfer",
    "dfs.DataNode$BlockReceiver",
    "dfs.PendingReplicationBlocks$PendingReplicationMonitor",
)

COMPONENT_FEATURES = {
    component: "component_" + component.replace(".", "_").replace("$", "_")
    for component in COMPONENTS
}

EVENT_TO_FEATURE = {
    feature.removeprefix("event_"): feature
    for feature in EVENT_FEATURES
}

EVENT_TO_FEATURE["unclassified"] = "event_unclassified"

FEATURE_COLUMNS = (
    "block_id",
    "total_event_count",
    "distinct_event_types",
    "distinct_components",
    "observed_duration_seconds",
    *EVENT_FEATURES,
    "event_unclassified",
    "other_event_count",
    *COMPONENT_FEATURES.values(),
    "other_component_count",
    "label",
)


def create_database(connection):
    counter_columns = [
        f'"{feature}" INTEGER NOT NULL DEFAULT 0'
        for feature in (
            *EVENT_FEATURES,
            "event_unclassified",
            "other_event_count",
            *COMPONENT_FEATURES.values(),
            "other_component_count",
        )
    ]

    connection.execute(
        f"""
        CREATE TABLE block_stats (
            block_id TEXT PRIMARY KEY,
            total_event_count INTEGER NOT NULL DEFAULT 0,
            min_timestamp TEXT NOT NULL,
            max_timestamp TEXT NOT NULL,
            {", ".join(counter_columns)}
        ) WITHOUT ROWID
        """
    )

    connection.execute("""
        CREATE TABLE block_event_types (
            block_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            PRIMARY KEY (block_id, event_type)
        ) WITHOUT ROWID
    """)

    connection.execute("""
        CREATE TABLE block_components (
            block_id TEXT NOT NULL,
            component TEXT NOT NULL,
            PRIMARY KEY (block_id, component)
        ) WITHOUT ROWID
    """)


def load_events(connection):
    print("\nPHASE 1: AGGREGATING INTERMEDIATE EVENTS")
    print("=" * 65)

    processed = 0
    batch = []

    with EVENT_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as source:
        reader = csv.DictReader(source)

        required = {
            "block_id",
            "timestamp",
            "component",
            "event_type",
        }

        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing event columns: {missing}")

        for row in reader:
            block_id = row["block_id"]
            timestamp = row["timestamp"]
            component = row["component"]
            event_type = row["event_type"]

            if not block_id:
                raise ValueError("Empty block ID encountered")

            if len(timestamp) != 12 or not timestamp.isdigit():
                raise ValueError(
                    f"Invalid timestamp for {block_id}: {timestamp}"
                )

            batch.append(
                (block_id, timestamp, component, event_type)
            )

            if len(batch) >= BATCH_SIZE:
                process_batch(connection, batch)
                processed += len(batch)
                batch.clear()

                if processed % 500_000 == 0:
                    print(f"Processed {processed:,} event rows")

    if batch:
        process_batch(connection, batch)
        processed += len(batch)

    print(f"Total event rows processed: {processed:,}")
    return processed


def process_batch(connection, batch):
    with connection:
        for block_id, timestamp, component, event_type in batch:
            connection.execute(
                """
                INSERT INTO block_stats (
                    block_id, total_event_count,
                    min_timestamp, max_timestamp
                )
                VALUES (?, 1, ?, ?)
                ON CONFLICT(block_id) DO UPDATE SET
                    total_event_count = total_event_count + 1,
                    min_timestamp = MIN(min_timestamp, excluded.min_timestamp),
                    max_timestamp = MAX(max_timestamp, excluded.max_timestamp)
                """,
                (block_id, timestamp, timestamp),
            )

            connection.execute(
                """
                INSERT OR IGNORE INTO block_event_types
                VALUES (?, ?)
                """,
                (block_id, event_type),
            )

            connection.execute(
                """
                INSERT OR IGNORE INTO block_components
                VALUES (?, ?)
                """,
                (block_id, component),
            )

            event_feature = EVENT_TO_FEATURE.get(event_type)

            if event_feature:
                connection.execute(
                    f"""
                    UPDATE block_stats
                    SET "{event_feature}" = "{event_feature}" + 1
                    WHERE block_id = ?
                    """,
                    (block_id,),
                )
            else:
                connection.execute(
                    """
                    UPDATE block_stats
                    SET other_event_count = other_event_count + 1
                    WHERE block_id = ?
                    """,
                    (block_id,),
                )

            component_feature = COMPONENT_FEATURES.get(component)

            if component_feature:
                connection.execute(
                    f"""
                    UPDATE block_stats
                    SET "{component_feature}" =
                        "{component_feature}" + 1
                    WHERE block_id = ?
                    """,
                    (block_id,),
                )
            else:
                connection.execute(
                    """
                    UPDATE block_stats
                    SET other_component_count =
                        other_component_count + 1
                    WHERE block_id = ?
                    """,
                    (block_id,),
                )


def load_labels():
    print("\nPHASE 2: LOADING ORIGINAL LABELS")
    print("=" * 65)

    labels = {}

    with LABEL_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as source:
        reader = csv.DictReader(source)

        if not {"BlockId", "Label"}.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError("Unexpected label file schema")

        for row in reader:
            block_id = row["BlockId"]
            label = row["Label"]

            if block_id in labels:
                raise ValueError(f"Duplicate label ID: {block_id}")

            if label not in {"Normal", "Anomaly"}:
                raise ValueError(
                    f"Invalid label for {block_id}: {label}"
                )

            labels[block_id] = label

    print(f"Unique labelled blocks: {len(labels):,}")
    return labels


def export_dataset(connection, labels):
    print("\nPHASE 3: EXPORTING RECONSTRUCTED DATASET")
    print("=" * 65)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    exported = 0
    missing_labels = []

    query = """
        SELECT
            s.block_id,
            s.total_event_count,
            s.min_timestamp,
            s.max_timestamp,
            s.*
        FROM block_stats s
        ORDER BY s.block_id
    """

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=FEATURE_COLUMNS,
        )
        writer.writeheader()

        for row in connection.execute(query):
            block_id = row[0]
            min_timestamp = row[2]
            max_timestamp = row[3]

            if block_id not in labels:
                missing_labels.append(block_id)
                continue

            start = datetime.strptime(
                min_timestamp, "%y%m%d%H%M%S"
            )
            end = datetime.strptime(
                max_timestamp, "%y%m%d%H%M%S"
            )

            duration = (end - start).total_seconds()

            event_type_count = connection.execute(
                """
                SELECT COUNT(*)
                FROM block_event_types
                WHERE block_id = ?
                """,
                (block_id,),
            ).fetchone()[0]

            component_count = connection.execute(
                """
                SELECT COUNT(*)
                FROM block_components
                WHERE block_id = ?
                """,
                (block_id,),
            ).fetchone()[0]

            stats = connection.execute(
                """
                SELECT *
                FROM block_stats
                WHERE block_id = ?
                """,
                (block_id,),
            ).fetchone()

            column_names = [
                description[0]
                for description in connection.execute(
                    "SELECT * FROM block_stats LIMIT 0"
                ).description
            ]

            values = dict(zip(column_names, stats))

            output_row = {
                "block_id": block_id,
                "total_event_count": values["total_event_count"],
                "distinct_event_types": event_type_count,
                "distinct_components": component_count,
                "observed_duration_seconds": duration,
                **{
                    feature: values[feature]
                    for feature in (
                        *EVENT_FEATURES,
                        "event_unclassified",
                        "other_event_count",
                        *COMPONENT_FEATURES.values(),
                        "other_component_count",
                    )
                },
                "label": labels[block_id],
            }

            writer.writerow(output_row)
            exported += 1

            if exported % 100_000 == 0:
                print(f"Exported {exported:,} blocks")

    if missing_labels:
        raise ValueError(
            f"{len(missing_labels)} blocks have no original label"
        )

    print(f"Reconstructed blocks: {exported:,}")
    print(f"Candidate dataset: {OUTPUT_FILE}")

    return exported


def compare_datasets():
    print("\nPHASE 4: COMPARING AGAINST ORIGINAL DATASET")
    print("=" * 65)

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    compared = 0
    mismatched_cells = 0
    mismatched_rows = 0
    missing_ids = 0
    extra_ids = 0

    mismatch_fields = [
        "block_id",
        "column",
        "reference_value",
        "rebuilt_value",
    ]

    with (
        REFERENCE_FILE.open(
            "r", newline="", encoding="utf-8"
        ) as reference,
        OUTPUT_FILE.open(
            "r", newline="", encoding="utf-8"
        ) as rebuilt,
        MISMATCH_FILE.open(
            "w", newline="", encoding="utf-8"
        ) as mismatch_file,
    ):
        reference_reader = csv.DictReader(reference)
        rebuilt_reader = csv.DictReader(rebuilt)
        mismatch_writer = csv.DictWriter(
            mismatch_file,
            fieldnames=mismatch_fields,
        )
        mismatch_writer.writeheader()

        reference_rows = {
            row["block_id"]: row
            for row in reference_reader
        }

        rebuilt_rows = {
            row["block_id"]: row
            for row in rebuilt_reader
        }

        reference_ids = set(reference_rows)
        rebuilt_ids = set(rebuilt_rows)

        missing_ids = len(reference_ids - rebuilt_ids)
        extra_ids = len(rebuilt_ids - reference_ids)

        for block_id in reference_ids & rebuilt_ids:
            compared += 1
            row_mismatch = False

            for column in FEATURE_COLUMNS:
                expected = reference_rows[block_id][column]
                observed = rebuilt_rows[block_id][column]

                if column == "observed_duration_seconds":
                    equal = abs(
                        float(expected) - float(observed)
                    ) <= 1e-9
                else:
                    equal = expected == observed

                if not equal:
                    mismatched_cells += 1
                    row_mismatch = True

                    mismatch_writer.writerow({
                        "block_id": block_id,
                        "column": column,
                        "reference_value": expected,
                        "rebuilt_value": observed,
                    })

            if row_mismatch:
                mismatched_rows += 1

    passed = (
        compared == 575061
        and missing_ids == 0
        and extra_ids == 0
        and mismatched_rows == 0
        and mismatched_cells == 0
    )

    report = {
        "status": "PASS" if passed else "FAIL",
        "compared_blocks": compared,
        "missing_blocks": missing_ids,
        "extra_blocks": extra_ids,
        "mismatched_rows": mismatched_rows,
        "mismatched_cells": mismatched_cells,
        "reference_dataset": str(REFERENCE_FILE),
        "rebuilt_dataset": str(OUTPUT_FILE),
        "mismatch_file": str(MISMATCH_FILE),
    }

    with REPORT_FILE.open("w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)

    print(json.dumps(report, indent=2))

    if not passed:
        raise SystemExit("DATASET RECONSTRUCTION: FAIL")

    print("\nDATASET RECONSTRUCTION: PASS")


def main():
    if not EVENT_FILE.exists():
        raise FileNotFoundError(EVENT_FILE)

    if not LABEL_FILE.exists():
        raise FileNotFoundError(LABEL_FILE)

    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(REFERENCE_FILE)

    connection = sqlite3.connect(":memory:")

    try:
        connection.execute("PRAGMA temp_store = MEMORY")
        connection.execute("PRAGMA cache_size = -100000")

        create_database(connection)

        event_rows = load_events(connection)
        labels = load_labels()
        exported = export_dataset(connection, labels)

        print("\nBASIC COUNTS")
        print("=" * 65)
        print("Event rows:", f"{event_rows:,}")
        print("Label records:", f"{len(labels):,}")
        print("Exported blocks:", f"{exported:,}")

    finally:
        connection.close()

    compare_datasets()


if __name__ == "__main__":
    main()

