
import csv
from collections import defaultdict
from pathlib import Path

DATA = Path("data/processed/hdfs_block_dataset.csv")

EXCLUDED = {"event_unclassified", "event_other_event"}

def main():
    binary_signatures = set()
    count_signatures = set()
    binary_to_count = defaultdict(set)

    with DATA.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        features = [
            name for name in reader.fieldnames
            if name.startswith("event_") and name not in EXCLUDED
        ]

        for row in reader:
            counts = tuple(int(row[name]) for name in features)
            binary = tuple(int(value > 0) for value in counts)

            binary_signatures.add(binary)
            count_signatures.add(counts)
            binary_to_count[binary].add(counts)

    print("Rows analysed: 575,061")
    print("Features:", len(features))
    print("Unique binary signatures:", len(binary_signatures))
    print("Unique count signatures:", len(count_signatures))

    print(
        "Average count signatures per binary signature:",
        sum(map(len, binary_to_count.values()))
        / len(binary_to_count)
    )

    print(
        "Maximum count signatures under one binary signature:",
        max(map(len, binary_to_count.values()))
    )

    print("\nTop 10 binary signatures by count-pattern diversity:")

    for signature, variants in sorted(
        binary_to_count.items(),
        key=lambda item: len(item[1]),
        reverse=True
    )[:10]:
        print(
            f"Count patterns={len(variants):>6,} | "
            f"Present features={sum(signature):>2}"
        )


if __name__ == "__main__":
    main()
