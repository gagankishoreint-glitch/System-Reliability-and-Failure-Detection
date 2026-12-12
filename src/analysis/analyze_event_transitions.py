
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/processed/hdfs_block_dataset.csv"
EVENTS = ROOT / "data/intermediate/unified_block_events_v2.csv"

VALIDATION = ROOT / "reports/multinomial_grouped_validation_predictions.csv"
TEST = ROOT / "reports/multinomial_grouped_test_predictions.csv"

OUTPUT = ROOT / "reports/training_event_transition_inventory.csv"


def find_column(fieldnames, candidates):
    lookup = {name.lower(): name for name in fieldnames}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Could not find any of {candidates}. "
        f"Available columns: {fieldnames}"
    )


def read_held_out_ids(path):
    held_out = set()

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        id_column = find_column(
            reader.fieldnames,
            ["block_id", "BlockId"]
        )

        for row in reader:
            held_out.add(row[id_column])

    return held_out


def main():
    print("Loading grouped validation and test IDs...")

    validation_ids = read_held_out_ids(VALIDATION)
    test_ids = read_held_out_ids(TEST)

    overlap = validation_ids & test_ids

    if overlap:
        raise ValueError(
            f"Validation/test overlap detected: {len(overlap)} IDs"
        )

    held_out_ids = validation_ids | test_ids

    print(f"Validation blocks: {len(validation_ids):,}")
    print(f"Test blocks:       {len(test_ids):,}")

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

            if block_id not in held_out_ids:
                label = row[label_column]

                if label not in ("Normal", "Anomaly"):
                    raise ValueError(
                        f"Unexpected label: {label}"
                    )

                labels[block_id] = label

    training_ids = set(labels)

    print(f"Training blocks:   {len(training_ids):,}")

    if training_ids & held_out_ids:
        raise ValueError("Training/held-out overlap detected.")

    # Keep the last event separately for every block.
    previous_event = {}

    # Each transition stores occurrence counts by class.
    transitions = defaultdict(
        lambda: {
            "total": 0,
            "normal": 0,
            "anomaly": 0
        }
    )

    total_training_events = 0
    total_transitions = 0
    excluded_unclassified = 0
    self_transitions = 0
    blocks_seen = set()

    print("\nScanning original event records...")

    with EVENTS.open(newline="", encoding="utf-8") as file:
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

        previous_line_number = 0

        for row in reader:
            block_id = row["block_id"]

            if block_id not in training_ids:
                continue

            line_number = int(row["line_number"])

            if line_number < previous_line_number:
                raise ValueError(
                    "Event file is not in chronological line order."
                )

            previous_line_number = line_number

            event_type = row["event_type"]

            total_training_events += 1
            blocks_seen.add(block_id)

            previous = previous_event.get(block_id)

            if previous is not None:
                total_transitions += 1

                if previous == event_type:
                    self_transitions += 1

                # Do not bridge across unclassified events.
                if (
                    previous == "unclassified"
                    or event_type == "unclassified"
                ):
                    excluded_unclassified += 1
                else:
                    key = (previous, event_type)
                    counts = transitions[key]

                    counts["total"] += 1

                    if labels[block_id] == "Normal":
                        counts["normal"] += 1
                    else:
                        counts["anomaly"] += 1

            previous_event[block_id] = event_type

    if blocks_seen != training_ids:
        missing = training_ids - blocks_seen

        raise ValueError(
            f"{len(missing)} training blocks have no events."
        )

    print("\nWriting transition inventory...")

    rows = []

    for (source, destination), counts in transitions.items():
        rows.append({
            "source_event": source,
            "destination_event": destination,
            "total_occurrences": counts["total"],
            "normal_occurrences": counts["normal"],
            "anomaly_occurrences": counts["anomaly"],
        })

    rows.sort(
        key=lambda row: row["total_occurrences"],
        reverse=True
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "source_event",
                "destination_event",
                "total_occurrences",
                "normal_occurrences",
                "anomaly_occurrences",
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n========== TRANSITION INVENTORY ==========")
    print(f"Training blocks:             {len(blocks_seen):,}")
    print(f"Training events:             {total_training_events:,}")
    print(f"Total consecutive pairs:     {total_transitions:,}")
    print(f"Unclassified pairs excluded: {excluded_unclassified:,}")
    print(f"Self-transitions:            {self_transitions:,}")
    print(f"Distinct transitions:        {len(rows):,}")

    print("\nTOP 20 TRANSITIONS")

    for row in rows[:20]:
        print(
            f"{row['source_event']} -> "
            f"{row['destination_event']} | "
            f"Total: {row['total_occurrences']:,} | "
            f"Normal: {row['normal_occurrences']:,} | "
            f"Anomaly: {row['anomaly_occurrences']:,}"
        )

    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
