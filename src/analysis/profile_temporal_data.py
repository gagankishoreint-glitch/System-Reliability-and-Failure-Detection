
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "data/intermediate/unified_block_events_v2.csv"
OUTPUT = ROOT / "reports/temporal_data_profile.txt"

TIMESTAMP_FORMAT = "%y%m%d%H%M%S"


def main():
    total = 0
    invalid_timestamps = 0
    missing_block_ids = 0
    components = Counter()
    event_types = Counter()

    first_timestamp = None
    last_timestamp = None

    previous_line_number = None
    line_order_violations = 0

    previous_timestamp = None
    timestamp_order_violations = 0

    distinct_blocks = set()

    with SOURCE.open(newline="") as handle:
        reader = csv.DictReader(handle)

        required = {
            "line_number",
            "timestamp",
            "block_id",
            "component",
            "event_type",
            "classification_status",
        }

        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        for row in reader:
            total += 1

            block_id = row["block_id"]
            if not block_id:
                missing_block_ids += 1
            else:
                distinct_blocks.add(block_id)

            components[row["component"]] += 1
            event_types[row["event_type"]] += 1

            try:
                line_number = int(row["line_number"])
            except (ValueError, TypeError):
                line_number = None

            if line_number is not None:
                if (
                    previous_line_number is not None
                    and line_number < previous_line_number
                ):
                    line_order_violations += 1

                previous_line_number = line_number

            try:
                timestamp = datetime.strptime(
                    row["timestamp"], TIMESTAMP_FORMAT
                )
            except (ValueError, TypeError):
                invalid_timestamps += 1
                continue

            if first_timestamp is None or timestamp < first_timestamp:
                first_timestamp = timestamp

            if last_timestamp is None or timestamp > last_timestamp:
                last_timestamp = timestamp

            if (
                previous_timestamp is not None
                and timestamp < previous_timestamp
            ):
                timestamp_order_violations += 1

            previous_timestamp = timestamp

    lines = [
        "TEMPORAL DATA PROFILE",
        "=" * 55,
        f"Total records: {total:,}",
        f"Distinct blocks: {len(distinct_blocks):,}",
        f"Missing block IDs: {missing_block_ids:,}",
        f"Invalid timestamps: {invalid_timestamps:,}",
        f"Line-order violations: {line_order_violations:,}",
        f"Timestamp-order violations: {timestamp_order_violations:,}",
        f"First timestamp: {first_timestamp}",
        f"Last timestamp: {last_timestamp}",
        "",
        "TOP COMPONENTS",
    ]

    for name, count in components.most_common(15):
        lines.append(f"{count:>12,}  {name}")

    lines.extend(["", "TOP EVENT TYPES"])

    for name, count in event_types.most_common(25):
        lines.append(f"{count:>12,}  {name}")

    report = "\n".join(lines)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(report + "\n")

    print(report)
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
