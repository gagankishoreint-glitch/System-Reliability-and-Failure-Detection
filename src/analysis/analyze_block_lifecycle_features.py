
import csv
import statistics
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "intermediate"
    / "block_lifecycle.csv"
)

REPORT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "block_lifecycle_feature_profile.txt"
)


FEATURES = [
    "registration_count",
    "replication_request_count",
    "redundant_request_count",
    "unowned_request_count",
    "invalidation_count",
    "needed_replication_removal_count",
    "lifecycle_duration_seconds",
    "valid_timestamp_count",
]


def percentile(values, percentage):

    ordered = sorted(values)

    if not ordered:
        return 0

    index = (len(ordered) - 1) * percentage
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)

    fraction = index - lower

    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def main():

    with INPUT_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        rows = list(csv.DictReader(file))

    lines = []

    def report(message=""):
        print(message)
        lines.append(str(message))

    report("BLOCK LIFECYCLE FEATURE INVESTIGATION")
    report("=" * 75)

    report(f"Total blocks: {len(rows):,}")

    for feature in FEATURES:

        values = [
            float(row[feature])
            for row in rows
            if row[feature] != ""
        ]

        if not values:
            report(f"\nNo valid values for {feature}")
            continue

        frequencies = Counter(values)

        report("\n" + "=" * 75)
        report(f"FEATURE: {feature}")
        report("-" * 75)

        report(f"Valid values: {len(values):,}")
        report(f"Missing values: {len(rows) - len(values):,}")
        report(f"Minimum: {min(values)}")
        report(f"Maximum: {max(values)}")
        report(f"Mean: {statistics.mean(values):.4f}")
        report(f"Median: {statistics.median(values):.4f}")

        report(
            f"Standard deviation: "
            f"{statistics.stdev(values) if len(values) > 1 else 0:.4f}"
        )

        report(f"Variance: {statistics.variance(values) if len(values) > 1 else 0:.4f}")
        report(f"25th percentile: {percentile(values, 0.25):.4f}")
        report(f"75th percentile: {percentile(values, 0.75):.4f}")
        report(f"95th percentile: {percentile(values, 0.95):.4f}")
        report(f"99th percentile: {percentile(values, 0.99):.4f}")

        report("\nMost frequent values:")

        for value, count in frequencies.most_common(15):
            report(f"  {value:g}: {count:,}")

    # ZERO-DURATION INVESTIGATION

    zero_duration = [
        row for row in rows
        if float(row["lifecycle_duration_seconds"]) == 0
    ]

    report("\n" + "=" * 75)
    report("ZERO-DURATION BLOCK INVESTIGATION")
    report("=" * 75)

    report(f"Zero-duration blocks: {len(zero_duration):,}")

    report(
        "With multiple registrations: "
        f"{sum(int(r['registration_count']) > 1 for r in zero_duration):,}"
    )

    report(
        "With replication requests: "
        f"{sum(int(r['replication_request_count']) > 0 for r in zero_duration):,}"
    )

    report(
        "With invalidations: "
        f"{sum(int(r['invalidation_count']) > 0 for r in zero_duration):,}"
    )

    # REGISTRATION DISTRIBUTION

    registration_counts = Counter(
        int(row["registration_count"])
        for row in rows
    )

    report("\n" + "=" * 75)
    report("REGISTRATION COUNT DISTRIBUTION")
    report("=" * 75)

    for count, frequency in sorted(registration_counts.items()):
        report(f"{count} registrations: {frequency:,} blocks")

    # SAVE REPORT

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
