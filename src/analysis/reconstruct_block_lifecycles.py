
import csv
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from investigate_block_relationships import (
    RAW_LOG,
    EXPECTED_COUNTS,
    classify_event,
    extract_timestamp,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_FILE = PROJECT_ROOT / "data" / "intermediate" / "block_lifecycle.csv"

EVENT_FIELDS = [
    "allocateBlock",
    "block_map_updated",
    "redundant_registration_request",
    "unowned_block_registration_request",
    "replication_request",
    "delete",
    "remove_from_needed_replications",
]


def parse_timestamp(value):
    """Convert HDFS timestamp YYMMDDHHMMSS into datetime."""
    if not value:
        return None

    try:
        return datetime.strptime(value, "%y%m%d%H%M%S")
    except ValueError:
        return None


def create_block_record():
    return {
        "allocation_time": "",
        "allocation_count": 0,
        "registration_count": 0,
        "replication_request_count": 0,
        "redundant_request_count": 0,
        "unowned_request_count": 0,
        "invalidation_count": 0,
        "needed_replication_removal_count": 0,
        "first_event_time": None,
        "last_event_time": None,
        "first_event_line": None,
        "last_event_line": None,
        "valid_timestamp_count": 0,
        "missing_timestamp_count": 0,
    }


def main():

    print("Starting block lifecycle reconstruction...")

    blocks = defaultdict(create_block_record)
    event_counts = Counter()

    total_fs_events = 0
    missing_block_ids = 0
    invalid_timestamps = 0

    with RAW_LOG.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if "dfs.FSNamesystem" not in line:
                continue

            total_fs_events += 1

            try:
                message = line.split(
                    "dfs.FSNamesystem:", 1
                )[1].strip()
            except IndexError:
                continue

            event_type, block_id, details = classify_event(message)

            if event_type is None:
                continue

            if not block_id:
                missing_block_ids += 1
                continue

            event_counts[event_type] += 1

            record = blocks[block_id]

            timestamp_string = extract_timestamp(line)
            timestamp = parse_timestamp(timestamp_string)

            if timestamp is None:
                invalid_timestamps += 1
                record["missing_timestamp_count"] += 1
            else:
                record["valid_timestamp_count"] += 1

                if record["first_event_time"] is None:
                    record["first_event_time"] = timestamp
                    record["first_event_line"] = line_number

                record["last_event_time"] = timestamp
                record["last_event_line"] = line_number

            if event_type == "allocateBlock":
                record["allocation_count"] += 1

                if timestamp and not record["allocation_time"]:
                    record["allocation_time"] = timestamp.isoformat(
                        sep=" "
                    )

            elif event_type == "block_map_updated":
                record["registration_count"] += 1

            elif event_type == "replication_request":
                record["replication_request_count"] += 1

            elif event_type == "redundant_registration_request":
                record["redundant_request_count"] += 1

            elif event_type == "unowned_block_registration_request":
                record["unowned_request_count"] += 1

            elif event_type == "delete":
                record["invalidation_count"] += 1

            elif event_type == "remove_from_needed_replications":
                record["needed_replication_removal_count"] += 1

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print("\nEVENT COUNT VALIDATION")
    print("=" * 65)

    all_counts_match = True

    for event_type in EVENT_FIELDS:
        actual = event_counts[event_type]
        expected = EXPECTED_COUNTS[event_type]
        passed = actual == expected

        if not passed:
            all_counts_match = False

        print(
            f"{event_type:<42} "
            f"{actual:>12,} "
            f"{'PASS' if passed else 'FAIL'}"
        )

    total_classified = sum(event_counts.values())

    all_records_classified = total_classified == total_fs_events

    print("\nTOTAL FSNamesystem records:", f"{total_fs_events:,}")
    print("Total classified events:", f"{total_classified:,}")
    print("Unique block IDs:", f"{len(blocks):,}")
    print("Missing block IDs:", f"{missing_block_ids:,}")
    print("Invalid or missing timestamps:", f"{invalid_timestamps:,}")
    print("All expected event counts match:", all_counts_match)
    print("All records classified:", all_records_classified)

    # --------------------------------------------------------
    # EXPORT LIFECYCLE TABLE
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "block_id",
        "allocation_time",
        "allocation_count",
        "registration_count",
        "replication_request_count",
        "redundant_request_count",
        "unowned_request_count",
        "invalidation_count",
        "needed_replication_removal_count",
        "first_event_time",
        "last_event_time",
        "lifecycle_duration_seconds",
        "first_event_line",
        "last_event_line",
        "valid_timestamp_count",
        "missing_timestamp_count",
    ]

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as output:

        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()

        for block_id, record in blocks.items():

            first_time = record["first_event_time"]
            last_time = record["last_event_time"]

            if first_time and last_time:
                duration = (last_time - first_time).total_seconds()
            else:
                duration = ""

            writer.writerow({
                "block_id": block_id,
                "allocation_time": record["allocation_time"],
                "allocation_count": record["allocation_count"],
                "registration_count": record["registration_count"],
                "replication_request_count": record["replication_request_count"],
                "redundant_request_count": record["redundant_request_count"],
                "unowned_request_count": record["unowned_request_count"],
                "invalidation_count": record["invalidation_count"],
                "needed_replication_removal_count":
                    record["needed_replication_removal_count"],
                "first_event_time":
                    first_time.isoformat(sep=" ") if first_time else "",
                "last_event_time":
                    last_time.isoformat(sep=" ") if last_time else "",
                "lifecycle_duration_seconds": duration,
                "first_event_line": record["first_event_line"],
                "last_event_line": record["last_event_line"],
                "valid_timestamp_count": record["valid_timestamp_count"],
                "missing_timestamp_count": record["missing_timestamp_count"],
            })

    print("\nEXPORT")
    print("=" * 65)
    print("Output:", OUTPUT_FILE)
    print("Rows exported:", f"{len(blocks):,}")
    print("Export completed.")


if __name__ == "__main__":
    main()
