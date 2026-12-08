
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "intermediate"
    / "allocation_only_cross_component_events.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "refined_exception_profile.txt"
)


def classify_exception(message):

    match = re.search(
        r"exception\s+([\w.$]+)(?::\s*(.*))?",
        message,
        re.IGNORECASE
    )

    if not match:
        return "unclassified", "unclassified"

    exception_class = match.group(1)
    reason = (match.group(2) or "").strip()

    if exception_class == "java.io.IOException":

        if "Could not read from stream" in reason:
            category = "IOException: Could not read from stream"

        elif reason:
            category = "IOException: Other reason"

        else:
            category = "IOException: No reason recorded"

    else:
        category = exception_class

    return exception_class, category


def main():

    category_records = Counter()
    category_blocks = defaultdict(set)
    block_exception_counts = Counter()
    block_categories = defaultdict(Counter)

    total_exception_records = 0

    with INPUT_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        for row in csv.DictReader(file):

            if row["event_type"] != "writeblock_exception":
                continue

            total_exception_records += 1

            block_id = row["block_id"]
            message = row["message"]

            exception_class, category = classify_exception(message)

            category_records[category] += 1
            category_blocks[category].add(block_id)

            block_exception_counts[block_id] += 1
            block_categories[block_id][category] += 1

    print("REFINED EXCEPTION CLASSIFICATION")
    print("=" * 70)

    print("Total exception records:", f"{total_exception_records:,}")
    print("Unique blocks with exceptions:", f"{len(block_exception_counts):,}")

    print("\nEXCEPTION CATEGORY DISTRIBUTION")
    print("=" * 70)

    for category, count in category_records.most_common():

        print(
            f"{category:<48} "
            f"records={count:>6,} "
            f"blocks={len(category_blocks[category]):>6,}"
        )

    print("\nBLOCKS WITH MULTIPLE EXCEPTION CATEGORIES")
    print("=" * 70)

    mixed_blocks = 0

    for block_id, categories in block_categories.items():

        if len(categories) > 1:

            mixed_blocks += 1

            if mixed_blocks <= 20:
                print(block_id, dict(categories))

    print("Total blocks with multiple categories:", f"{mixed_blocks:,}")

    print("\nEXCEPTION COUNT PER BLOCK")
    print("=" * 70)

    for count, blocks in sorted(
        Counter(block_exception_counts.values()).items()
    ):
        print(f"{count} exception(s): {blocks:,} blocks")

    print("\nVALIDATION")
    print("=" * 70)

    print(
        "Category record totals match:",
        sum(category_records.values()) == total_exception_records
    )

    print(
        "Unique exception blocks:",
        f"{len(block_exception_counts):,}"
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:

        output.write("REFINED EXCEPTION CLASSIFICATION\n\n")

        for category, count in category_records.most_common():

            output.write(
                f"{category}: {count} records, "
                f"{len(category_blocks[category])} blocks\n"
            )

        output.write(
            f"\nBlocks with multiple exception categories: {mixed_blocks}\n"
        )

    print("\nReport saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
