
import csv
import re
from pathlib import Path
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_LOG = PROJECT_ROOT / "data" / "raw" / "HDFS.log"

LIFECYCLE_FILE = (
    PROJECT_ROOT / "data" / "intermediate" / "block_lifecycle.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "intermediate"
    / "allocation_only_cross_component_events.csv"
)

BLOCK_PATTERN = re.compile(r"blk_-?\d+")

COMPONENT_PATTERN = re.compile(
    r"\b(?:INFO|WARN|ERROR|DEBUG)\s+([\w.$]+):"
)

TIMESTAMP_PATTERN = re.compile(
    r"(?P<date>\d{6})\s+(?P<time>\d{6})"
)


def classify_message(message):

    message_lower = message.lower()

    if "receiving block" in message_lower:
        return "receiving_block"

    if "writeblock" in message_lower and "exception" in message_lower:
        return "writeblock_exception"

    if "packetresponder" in message_lower and "terminating" in message_lower:
        return "packetresponder_terminating"

    if "packetresponder" in message_lower and "exception" in message_lower:
        return "packetresponder_exception"

    if "blockreceiver" in message_lower:
        return "blockreceiver_event"

    if "blockmap updated" in message_lower:
        return "block_map_updated"

    if "allocateblock" in message_lower:
        return "allocate_block"

    return "other"


def main():

    target_blocks = set()

    with LIFECYCLE_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        for row in csv.DictReader(file):

            if (
                int(row["registration_count"]) == 0
                and int(row["replication_request_count"]) == 0
                and int(row["invalidation_count"]) == 0
            ):
                target_blocks.add(row["block_id"])

    print("Target blocks:", f"{len(target_blocks):,}")

    component_counts = Counter()
    event_counts = Counter()
    matched_blocks = set()
    total_records = 0

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with RAW_LOG.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as source, OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as destination:

        writer = csv.DictWriter(
            destination,
            fieldnames=[
                "line_number",
                "timestamp",
                "block_id",
                "component",
                "event_type",
                "message",
            ]
        )

        writer.writeheader()

        for line_number, line in enumerate(source, start=1):

            block_ids = set(BLOCK_PATTERN.findall(line))
            matching_ids = block_ids & target_blocks

            if not matching_ids:
                continue

            component_match = COMPONENT_PATTERN.search(line)
            timestamp_match = TIMESTAMP_PATTERN.match(line)

            component = (
                component_match.group(1)
                if component_match else "UNKNOWN"
            )

            timestamp = (
                timestamp_match.group("date")
                + timestamp_match.group("time")
                if timestamp_match else ""
            )

            try:
                message = line.split(component + ":", 1)[1].strip()
            except IndexError:
                message = line.strip()

            event_type = classify_message(message)

            for block_id in matching_ids:

                writer.writerow({
                    "line_number": line_number,
                    "timestamp": timestamp,
                    "block_id": block_id,
                    "component": component,
                    "event_type": event_type,
                    "message": message,
                })

                total_records += 1
                matched_blocks.add(block_id)
                component_counts[component] += 1
                event_counts[event_type] += 1

    print("\nCOMPONENT COUNTS")
    print("=" * 65)

    for component, count in component_counts.most_common():
        print(f"{component:<45} {count:>10,}")

    print("\nEVENT CATEGORY COUNTS")
    print("=" * 65)

    for event_type, count in event_counts.most_common():
        print(f"{event_type:<45} {count:>10,}")

    print("\nVALIDATION")
    print("=" * 65)
    print("Target blocks:", f"{len(target_blocks):,}")
    print("Matched blocks:", f"{len(matched_blocks):,}")
    print("Exported records:", f"{total_records:,}")
    print(
        "All target blocks represented:",
        matched_blocks == target_blocks
    )

    print("\nExport:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
