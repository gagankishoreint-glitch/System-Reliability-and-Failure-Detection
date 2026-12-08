
import csv
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "intermediate"
    / "allocation_only_cross_component_events.csv"
)


def main():

    block_events = defaultdict(Counter)

    with INPUT_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        for row in csv.DictReader(file):

            block_events[row["block_id"]][row["event_type"]] += 1

    groups = {
        "with_exception": [],
        "without_exception": [],
    }

    for block_id, counts in block_events.items():

        group = (
            "with_exception"
            if counts["writeblock_exception"] > 0
            else "without_exception"
        )

        groups[group].append((block_id, counts))

    features = [
        "receiving_block",
        "writeblock_exception",
        "packetresponder_terminating",
        "packetresponder_exception",
        "blockreceiver_event",
        "other",
    ]

    print("TRANSFER HISTORY COMPARISON")
    print("=" * 75)

    for group_name, records in groups.items():

        print(f"\n{group_name.upper()}")
        print("-" * 75)
        print("Blocks:", f"{len(records):,}")

        for feature in features:

            values = [counts[feature] for _, counts in records]

            total = sum(values)
            blocks_with_event = sum(value > 0 for value in values)

            mean = total / len(records) if records else 0

            print(
                f"{feature:<35} "
                f"total={total:>7,} "
                f"blocks={blocks_with_event:>7,} "
                f"mean={mean:.4f}"
            )

    # --------------------------------------------------------
    # EVENT COMBINATION ANALYSIS
    # --------------------------------------------------------

    print("\nEVENT COMBINATIONS")
    print("=" * 75)

    combinations = Counter()

    for block_id, counts in block_events.items():

        signature = (
            counts["receiving_block"] > 0,
            counts["writeblock_exception"] > 0,
            counts["packetresponder_terminating"] > 0,
            counts["packetresponder_exception"] > 0,
        )

        combinations[signature] += 1

    for signature, count in combinations.most_common():

        print(
            f"Receiving={signature[0]}, "
            f"WriteBlock exception={signature[1]}, "
            f"Responder termination={signature[2]}, "
            f"Responder exception={signature[3]} "
            f"| Blocks={count:,}"
        )


if __name__ == "__main__":
    main()
