
import csv
from collections import Counter
from pathlib import Path
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_LOG = PROJECT_ROOT / "data" / "raw" / "HDFS.log"

LIFECYCLE_FILE = (
    PROJECT_ROOT / "data" / "intermediate" / "block_lifecycle.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "reports" / "allocation_only_block_investigation.txt"
)


def main():

    allocation_only_ids = set()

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
                allocation_only_ids.add(row["block_id"])

    print("Allocation-only blocks:", f"{len(allocation_only_ids):,}")

    workload_counts = Counter()
    date_counts = Counter()
    matched_events = Counter()

    samples = []
    block_workloads = {}

    with RAW_LOG.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if "dfs.FSNamesystem" not in line:
                continue

            if "NameSystem.allocateBlock:" not in line:
                continue

            block_id = None

            import re

            match = re.search(r"blk_-?\d+", line)

            if match:
                block_id = match.group(0)

            if block_id not in allocation_only_ids:
                continue

            matched_events["allocation"] += 1

            timestamp_match = re.match(
                r"(\d{6})\s+(\d{6})",
                line
            )

            if timestamp_match:
                date_counts[timestamp_match.group(1)] += 1

            path_match = re.search(
                r"(/[^ ]+)",
                line.split("NameSystem.allocateBlock:", 1)[1]
            )

            if path_match:
                path = path_match.group(1)

                parts = path.split("/")
                workload = parts[2] if len(parts) > 2 else "unknown"

                workload_counts[workload] += 1
                block_workloads[block_id] = workload

            if len(samples) < 20:
                samples.append((line_number, line.strip()))

    print("\nWORKLOAD DISTRIBUTION")
    print("=" * 65)

    for workload, count in workload_counts.most_common(20):
        print(f"{workload:<35} {count:>10,}")

    print("\nDATE DISTRIBUTION")
    print("=" * 65)

    for date, count in sorted(date_counts.items()):
        print(f"{date}: {count:,}")

    print("\nSAMPLE RAW ALLOCATION RECORDS")
    print("=" * 65)

    for line_number, line in samples:
        print(f"Line {line_number}: {line}")

    print("\nVALIDATION")
    print("=" * 65)
    print("Expected allocation-only blocks:", f"{len(allocation_only_ids):,}")
    print("Matched allocation records:", f"{matched_events['allocation']:,}")
    print(
        "All allocation-only blocks found:",
        matched_events["allocation"] == len(allocation_only_ids)
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:
        output.write("ALLOCATION-ONLY BLOCK INVESTIGATION\n")
        output.write(f"Blocks: {len(allocation_only_ids):,}\n\n")

        output.write("WORKLOAD DISTRIBUTION\n")

        for workload, count in workload_counts.most_common():
            output.write(f"{workload}: {count:,}\n")

        output.write("\nDATE DISTRIBUTION\n")

        for date, count in sorted(date_counts.items()):
            output.write(f"{date}: {count:,}\n")

        output.write("\nSAMPLE RECORDS\n")

        for line_number, line in samples:
            output.write(f"Line {line_number}: {line}\n")

    print("\nReport saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
