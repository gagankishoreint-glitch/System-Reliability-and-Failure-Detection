
import csv
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "intermediate"
    / "block_lifecycle.csv"
)


def main():

    registration_invalidation = Counter()
    registration_replication = Counter()

    zero_registration = []
    high_registration = []
    zero_duration = []

    total_blocks = 0

    with INPUT_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            total_blocks += 1

            registrations = int(row["registration_count"])
            invalidations = int(row["invalidation_count"])
            replications = int(row["replication_request_count"])
            duration = float(row["lifecycle_duration_seconds"])
            timestamp_count = int(row["valid_timestamp_count"])

            registration_invalidation[
                (registrations, invalidations)
            ] += 1

            registration_replication[
                (registrations, replications)
            ] += 1

            if registrations == 0:
                zero_registration.append(row)

            if registrations > 3:
                high_registration.append(row)

            if duration == 0:
                zero_duration.append(row)

    # --------------------------------------------------------
    # REGISTRATION VS INVALIDATION
    # --------------------------------------------------------

    print("\nREGISTRATION VS INVALIDATION")
    print("=" * 70)

    for (registrations, invalidations), count in (
        registration_invalidation.most_common(20)
    ):
        print(
            f"Registrations: {registrations:>2} | "
            f"Invalidations: {invalidations:>2} | "
            f"Blocks: {count:>10,}"
        )

    # --------------------------------------------------------
    # REGISTRATION VS REPLICATION
    # --------------------------------------------------------

    print("\nREGISTRATION VS REPLICATION REQUESTS")
    print("=" * 70)

    for (registrations, replications), count in (
        registration_replication.most_common(20)
    ):
        print(
            f"Registrations: {registrations:>2} | "
            f"Replication requests: {replications:>2} | "
            f"Blocks: {count:>10,}"
        )

    # --------------------------------------------------------
    # ZERO REGISTRATION BLOCKS
    # --------------------------------------------------------

    print("\nZERO REGISTRATION BLOCKS")
    print("=" * 70)

    print("Total:", f"{len(zero_registration):,}")

    timestamp_distribution = Counter(
        int(row["valid_timestamp_count"])
        for row in zero_registration
    )

    print("Observed event-count distribution:", dict(timestamp_distribution))

    for row in zero_registration[:10]:
        print(
            row["block_id"],
            "| invalidations:", row["invalidation_count"],
            "| replication:", row["replication_request_count"],
            "| duration:", row["lifecycle_duration_seconds"],
        )

    # --------------------------------------------------------
    # HIGH REGISTRATION BLOCKS
    # --------------------------------------------------------

    print("\nHIGH REGISTRATION BLOCKS (>3)")
    print("=" * 70)

    print("Total:", f"{len(high_registration):,}")

    for row in high_registration[:15]:
        print(
            row["block_id"],
            "| registrations:", row["registration_count"],
            "| invalidations:", row["invalidation_count"],
            "| replication:", row["replication_request_count"],
            "| duration:", row["lifecycle_duration_seconds"],
        )

    # --------------------------------------------------------
    # ZERO DURATION BLOCKS
    # --------------------------------------------------------

    print("\nZERO DURATION BLOCKS")
    print("=" * 70)

    print("Total:", f"{len(zero_duration):,}")

    for row in zero_duration[:10]:
        print(
            row["block_id"],
            "| registrations:", row["registration_count"],
            "| invalidations:", row["invalidation_count"],
            "| timestamp count:", row["valid_timestamp_count"],
        )

    print("\nTOTAL BLOCKS:", f"{total_blocks:,}")


if __name__ == "__main__":
    main()
