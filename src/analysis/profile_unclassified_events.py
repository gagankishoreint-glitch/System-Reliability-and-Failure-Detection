
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "intermediate"
    / "unified_block_events.csv"
)

TOP_PATTERNS = 15
SAMPLES_PER_PATTERN = 2


def normalize_message(message):
    message = re.sub(r"blk_-?\d+", "<BLOCK_ID>", message)
    message = re.sub(r"\d{6}\s+\d{6}", "<TIMESTAMP>", message)
    message = re.sub(r"\d+\.\d+\.\d+\.\d+:\d+", "<IP:PORT>", message)
    message = re.sub(r"\b\d+\b", "<NUM>", message)
    return message.strip()


def main():

    component_counts = Counter()
    patterns = defaultdict(Counter)
    samples = defaultdict(lambda: defaultdict(list))

    total = 0

    with INPUT_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:

        for row in csv.DictReader(file):

            if row["classification_status"] != "unclassified":
                continue

            total += 1

            component = row["component"]
            pattern = normalize_message(row["message"])

            component_counts[component] += 1
            patterns[component][pattern] += 1

            if len(samples[component][pattern]) < SAMPLES_PER_PATTERN:
                samples[component][pattern].append(
                    row["message"]
                )

    print("\nUNCLASSIFIED EVENT PROFILE")
    print("=" * 75)
    print("Total unclassified records:", f"{total:,}")

    print("\nCOUNTS BY COMPONENT")
    print("-" * 75)

    for component, count in component_counts.most_common():
        print(f"{component:<50} {count:>12,}")

    for component, count in component_counts.most_common():

        print("\n" + "=" * 75)
        print("COMPONENT:", component)
        print("Unclassified records:", f"{count:,}")
        print("=" * 75)

        for pattern, frequency in patterns[component].most_common(
            TOP_PATTERNS
        ):

            print(f"\nCount: {frequency:,}")
            print("Pattern:", pattern)

            for sample in samples[component][pattern]:
                print("  Example:", sample)

    print("\nTotal unclassified records verified:", f"{total:,}")


if __name__ == "__main__":
    main()
