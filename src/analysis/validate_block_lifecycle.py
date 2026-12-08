
import csv
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "intermediate"
    / "block_lifecycle.csv"
)

EXPECTED_TOTALS = {
    "allocation_count": 575_061,
    "registration_count": 1_719_741,
    "replication_request_count": 7_002,
    "redundant_request_count": 975,
    "unowned_request_count": 1_288,
    "invalidation_count": 1_396_174,
    "needed_replication_removal_count": 4,
}


def main():

    print("VALIDATING BLOCK LIFECYCLE CSV")
    print("=" * 65)

    rows = []
    seen_ids = set()
    duplicate_ids = 0

    allocation_distribution = Counter()
    duration_distribution = Counter()

    event_sums = Counter()

    missing_allocations = 0
    negative_durations = 0
    missing_durations = 0
    invalid_timestamp_records = 0

    with INPUT_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            rows.append(row)

            block_id = row["block_id"]

            if block_id in seen_ids:
                duplicate_ids += 1

            seen_ids.add(block_id)

            for field in EXPECTED_TOTALS:
                event_sums[field] += int(row[field])

            allocation_count = int(row["allocation_count"])
            allocation_distribution[allocation_count] += 1

            if not row["allocation_time"]:
                missing_allocations += 1

            duration = row["lifecycle_duration_seconds"]

            if duration == "":
                missing_durations += 1
            else:
                duration = float(duration)

                if duration < 0:
                    negative_durations += 1
                elif duration == 0:
                    duration_distribution["zero"] += 1
                else:
                    duration_distribution["positive"] += 1

            invalid_timestamp_records += int(
                row["missing_timestamp_count"]
            )

    # --------------------------------------------------------
    # ROW AND ID VALIDATION
    # --------------------------------------------------------

    print("\nSTRUCTURAL VALIDATION")
    print("Rows:", f"{len(rows):,}")
    print("Unique block IDs:", f"{len(seen_ids):,}")
    print("Duplicate block IDs:", f"{duplicate_ids:,}")

    # --------------------------------------------------------
    # EVENT TOTAL VALIDATION
    # --------------------------------------------------------

    print("\nEVENT TOTAL VALIDATION")

    all_event_totals_match = True

    for field, expected in EXPECTED_TOTALS.items():

        actual = event_sums[field]
        passed = actual == expected

        if not passed:
            all_event_totals_match = False

        print(
            f"{field:<42} "
            f"{actual:>12,} "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # --------------------------------------------------------
    # ALLOCATION DISTRIBUTION
    # --------------------------------------------------------

    print("\nALLOCATIONS PER BLOCK")
    print("-" * 65)

    for count, frequency in sorted(allocation_distribution.items()):
        print(f"{count} allocation(s): {frequency:,} blocks")

    # --------------------------------------------------------
    # TIMESTAMP AND DURATION VALIDATION
    # --------------------------------------------------------

    print("\nTIMESTAMP VALIDATION")
    print("Blocks without allocation time:", f"{missing_allocations:,}")
    print("Missing event timestamps:", f"{invalid_timestamp_records:,}")
    print("Missing lifecycle durations:", f"{missing_durations:,}")
    print("Negative lifecycle durations:", f"{negative_durations:,}")

    print("\nDURATION DISTRIBUTION")
    print("Zero-duration blocks:", f"{duration_distribution['zero']:,}")
    print("Positive-duration blocks:", f"{duration_distribution['positive']:,}")

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    structural_pass = (
        len(rows) == 575_061
        and len(seen_ids) == len(rows)
        and duplicate_ids == 0
    )

    timestamp_pass = (
        invalid_timestamp_records == 0
        and negative_durations == 0
    )

    print("\nFINAL RESULT")
    print("=" * 65)
    print("Structural validation:", structural_pass)
    print("Event totals match:", all_event_totals_match)
    print("Timestamp validation:", timestamp_pass)

    print(
        "Overall validation:",
        structural_pass
        and all_event_totals_match
        and timestamp_pass
    )


if __name__ == "__main__":
    main()
