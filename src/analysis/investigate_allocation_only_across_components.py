
import csv
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_LOG = PROJECT_ROOT / "data" / "raw" / "HDFS.log"

LIFECYCLE_FILE = (
    PROJECT_ROOT / "data" / "intermediate" / "block_lifecycle.csv"
)

BLOCK_PATTERN = re.compile(r"blk_-?\d+")

COMPONENT_PATTERN = re.compile(
    r"\b(?:INFO|WARN|ERROR|DEBUG)\s+"
    r"([\w.$]+):"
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

    print("Target blocks:", f"{len(allocation_only_ids):,}")

    component_counts = Counter()
    blocks_with_other_components = set()
    matched_records = 0
    samples = []

    with RAW_LOG.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            block_ids = set(BLOCK_PATTERN.findall(line))

            matched_ids = block_ids & allocation_only_ids

            if not matched_ids:
                continue

            matched_records += 1

            component_match = COMPONENT_PATTERN.search(line)

            component = (
                component_match.group(1)
                if component_match
                else "UNKNOWN"
            )

            component_counts[component] += 1

            if component != "dfs.FSNamesystem":
                blocks_with_other_components.update(matched_ids)

                if len(samples) < 20:
                    samples.append(
                        (line_number, component, line.strip())
                    )

    print("\nCOMPONENT DISTRIBUTION")
    print("=" * 65)

    for component, count in component_counts.most_common():
        print(f"{component:<45} {count:>10,}")

    print("\nCROSS-COMPONENT COVERAGE")
    print("=" * 65)

    print("Total matching records:", f"{matched_records:,}")
    print(
        "Target blocks appearing in other components:",
        f"{len(blocks_with_other_components):,}"
    )
    print(
        "Target blocks without other-component records:",
        f"{len(allocation_only_ids - blocks_with_other_components):,}"
    )

    print("\nSAMPLE MATCHING RECORDS")
    print("=" * 65)

    for line_number, component, line in samples:
        print(f"\nLine {line_number} | {component}")
        print(line)


if __name__ == "__main__":
    main()
