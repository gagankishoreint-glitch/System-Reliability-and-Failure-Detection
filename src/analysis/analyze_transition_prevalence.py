
import csv
import sqlite3
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/processed/hdfs_block_dataset.csv"
EVENTS = ROOT / "data/intermediate/unified_block_events_v2.csv"

VALIDATION = ROOT / "reports/multinomial_grouped_validation_predictions.csv"
TEST = ROOT / "reports/multinomial_grouped_test_predictions.csv"

OUTPUT = ROOT / "reports/training_transition_prevalence.csv"

MIN_SHARED_BLOCKS = 100


def find_column(fieldnames, candidates):
    lookup = {name.lower(): name for name in fieldnames}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Missing column. Expected one of {candidates}"
    )


def read_held_out_ids(path):
    result = set()

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        id_column = find_column(
            reader.fieldnames,
            ["block_id", "BlockId"]
        )

        for row in reader:
            result.add(row[id_column])

    return result


def main():
    print("Loading validation and test IDs...")

    validation_ids = read_held_out_ids(VALIDATION)
    test_ids = read_held_out_ids(TEST)

    if validation_ids & test_ids:
        raise ValueError("Validation and test IDs overlap.")

    held_out_ids = validation_ids | test_ids

    print("\nLoading training labels...")

    labels = {}

    with DATASET.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        id_column = find_column(
            reader.fieldnames,
            ["block_id", "BlockId"]
        )

        label_column = find_column(
            reader.fieldnames,
            ["label", "Label"]
        )

        for row in reader:
            block_id = row[id_column]

            if block_id in held_out_ids:
                continue

            label = row[label_column]

            if label not in ("Normal", "Anomaly"):
                raise ValueError(f"Unexpected label: {label}")

            labels[block_id] = label

    normal_total = sum(
        value == "Normal" for value in labels.values()
    )

    anomaly_total = sum(
        value == "Anomaly" for value in labels.values()
    )

    print(f"Training blocks: {len(labels):,}")
    print(f"Normal blocks:   {normal_total:,}")
    print(f"Anomaly blocks:  {anomaly_total:,}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    temp_file = tempfile.NamedTemporaryFile(
        prefix="transition_prevalence_",
        suffix=".sqlite",
        dir=ROOT / "data/intermediate",
        delete=False
    )

    temp_path = Path(temp_file.name)
    temp_file.close()

    conn = None

    try:
        conn = sqlite3.connect(temp_path)
        cursor = conn.cursor()

        cursor.execute("PRAGMA journal_mode = OFF")
        cursor.execute("PRAGMA synchronous = OFF")

        cursor.execute("""
            CREATE TABLE training_labels (
                block_id TEXT PRIMARY KEY,
                label TEXT NOT NULL
            )
        """)

        cursor.executemany(
            "INSERT INTO training_labels VALUES (?, ?)",
            labels.items()
        )

        cursor.execute("""
            CREATE TABLE transition_presence (
                block_id TEXT NOT NULL,
                source_event TEXT NOT NULL,
                destination_event TEXT NOT NULL,
                PRIMARY KEY (
                    block_id,
                    source_event,
                    destination_event
                )
            )
        """)

        print("\nScanning events and recording block-level transitions...")

        previous_event = {}
        batch = []

        events_seen = 0
        consecutive_pairs = 0
        excluded_unclassified = 0
        line_number_previous = 0

        with EVENTS.open(
            newline="",
            encoding="utf-8"
        ) as file:
            reader = csv.DictReader(file)

            required = {
                "block_id",
                "event_type",
                "line_number"
            }

            if not required.issubset(reader.fieldnames):
                raise ValueError(
                    f"Missing event columns: "
                    f"{required - set(reader.fieldnames)}"
                )

            for row in reader:
                block_id = row["block_id"]

                if block_id not in labels:
                    continue

                line_number = int(row["line_number"])

                if line_number < line_number_previous:
                    raise ValueError(
                        "Event file is not in line order."
                    )

                line_number_previous = line_number

                event_type = row["event_type"]
                events_seen += 1

                previous = previous_event.get(block_id)

                if previous is not None:
                    consecutive_pairs += 1

                    # Exclude pairs involving unclassified events.
                    # Do not bridge across those events.
                    if (
                        previous == "unclassified"
                        or event_type == "unclassified"
                    ):
                        excluded_unclassified += 1
                    else:
                        batch.append((
                            block_id,
                            previous,
                            event_type
                        ))

                previous_event[block_id] = event_type

                if len(batch) >= 100_000:
                    cursor.executemany(
                        """
                        INSERT OR IGNORE INTO transition_presence
                        VALUES (?, ?, ?)
                        """,
                        batch
                    )
                    conn.commit()
                    batch.clear()

        if batch:
            cursor.executemany(
                """
                INSERT OR IGNORE INTO transition_presence
                VALUES (?, ?, ?)
                """,
                batch
            )
            conn.commit()

        blocks_seen = len(previous_event)

        if blocks_seen != len(labels):
            raise ValueError(
                f"Expected {len(labels)} blocks, "
                f"found {blocks_seen}."
            )

        print("\nAggregating distinct block prevalence...")

        query = """
            SELECT
                p.source_event,
                p.destination_event,
                COUNT(*) AS total_blocks,
                SUM(
                    CASE WHEN l.label = 'Normal'
                    THEN 1 ELSE 0 END
                ) AS normal_blocks,
                SUM(
                    CASE WHEN l.label = 'Anomaly'
                    THEN 1 ELSE 0 END
                ) AS anomaly_blocks
            FROM transition_presence p
            JOIN training_labels l
                ON p.block_id = l.block_id
            GROUP BY
                p.source_event,
                p.destination_event
        """

        results = []

        for row in cursor.execute(query):
            source, destination, total, normal, anomaly = row

            normal_prevalence = normal / normal_total
            anomaly_prevalence = anomaly / anomaly_total

            prevalence_ratio = (
                anomaly_prevalence / normal_prevalence
                if normal_prevalence > 0
                else None
            )

            results.append({
                "source_event": source,
                "destination_event": destination,
                "total_blocks": total,
                "normal_blocks": normal,
                "anomaly_blocks": anomaly,
                "normal_prevalence": normal_prevalence,
                "anomaly_prevalence": anomaly_prevalence,
                "prevalence_ratio": prevalence_ratio,
            })

        anomaly_exclusive = [
            row for row in results
            if row["normal_blocks"] == 0
            and row["anomaly_blocks"] > 0
        ]

        shared = [
            row for row in results
            if row["normal_blocks"] > 0
            and row["anomaly_blocks"] > 0
            and row["total_blocks"] >= MIN_SHARED_BLOCKS
        ]

        anomaly_exclusive.sort(
            key=lambda row: row["anomaly_blocks"],
            reverse=True
        )

        shared.sort(
            key=lambda row: row["prevalence_ratio"],
            reverse=True
        )

        columns = [
            "source_event",
            "destination_event",
            "total_blocks",
            "normal_blocks",
            "anomaly_blocks",
            "normal_prevalence",
            "anomaly_prevalence",
            "prevalence_ratio",
        ]

        # Save every transition, not just the top-ranked ones.
        with OUTPUT.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=columns
            )

            writer.writeheader()

            for row in results:
                writer.writerow(row)

        print("\n========== PREVALENCE RESULTS ==========")
        print(f"Training events:              {events_seen:,}")
        print(f"Consecutive pairs:            {consecutive_pairs:,}")
        print(f"Unclassified pairs excluded:  {excluded_unclassified:,}")
        print(f"Distinct transition types:    {len(results):,}")
        print(f"Anomaly-exclusive:            {len(anomaly_exclusive):,}")
        print(
            f"Shared transitions with "
            f"support >= {MIN_SHARED_BLOCKS}: {len(shared):,}"
        )

        print("\nTOP 15 ANOMALY-EXCLUSIVE TRANSITIONS")

        for row in anomaly_exclusive[:15]:
            print(
                f"{row['source_event']} -> "
                f"{row['destination_event']} | "
                f"Anomaly blocks: {row['anomaly_blocks']:,} | "
                f"Anomaly prevalence: "
                f"{row['anomaly_prevalence']:.4%}"
            )

        print("\nTOP 20 SHARED TRANSITIONS BY PREVALENCE RATIO")

        for row in shared[:20]:
            print(
                f"{row['source_event']} -> "
                f"{row['destination_event']}\n"
                f"  Blocks: {row['total_blocks']:,} | "
                f"Normal: {row['normal_blocks']:,} | "
                f"Anomaly: {row['anomaly_blocks']:,}\n"
                f"  Normal prevalence: "
                f"{row['normal_prevalence']:.4%} | "
                f"Anomaly prevalence: "
                f"{row['anomaly_prevalence']:.4%} | "
                f"PR: {row['prevalence_ratio']:.3f}"
            )

        print(f"\nSaved: {OUTPUT}")

    finally:
        if conn is not None:
            conn.close()

        temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
