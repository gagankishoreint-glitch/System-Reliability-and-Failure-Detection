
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
    / "allocation_only_exception_profile.txt"
)


def main():

    exception_types = Counter()
    exception_messages = Counter()
    block_exception_counts = Counter()
    block_event_counts = defaultdict(Counter)

    total_records = 0

    with INPUT_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        for row in csv.DictReader(file):

            total_records += 1

            block_id = row["block_id"]
            event_type = row["event_type"]
            message = row["message"]

            block_event_counts[block_id][event_type] += 1

            if event_type != "writeblock_exception":
                continue

            block_exception_counts[block_id] += 1

            match = re.search(
                r"exception\s+([\w.$]+)",
                message,
                re.IGNORECASE
            )

            exception_name = (
                match.group(1)
                if match else "UNCLASSIFIED"
            )

            exception_types[exception_name] += 1
            exception_messages[message] += 1

    lines = []

    def report(message=""):
        print(message)
        lines.append(str(message))

    report("ALLOCATION-ONLY EXCEPTION INVESTIGATION")
    report("=" * 70)

    report(f"Total records: {total_records:,}")
    report(f"Blocks with writeBlock exceptions: {len(block_exception_counts):,}")
    report(
        "Blocks without writeBlock exceptions: "
        f"{6207 - len(block_exception_counts):,}"
    )

    report("\nEXCEPTION TYPE DISTRIBUTION")
    report("=" * 70)

    for exception, count in exception_types.most_common():
        report(f"{exception:<45} {count:>10,}")

    report("\nMOST FREQUENT EXACT EXCEPTION MESSAGES")
    report("=" * 70)

    for message, count in exception_messages.most_common(20):
        report(f"\nOccurrences: {count:,}")
        report(message)

    report("\nEXCEPTION COUNTS PER BLOCK")
    report("=" * 70)

    block_distribution = Counter(
        block_exception_counts.values()
    )

    for count, blocks in sorted(block_distribution.items()):
        report(f"{count} exception(s): {blocks:,} blocks")

    report("\nSAMPLE BLOCK EVENT COUNTS")
    report("=" * 70)

    shown = 0

    for block_id, counts in block_event_counts.items():

        if block_exception_counts[block_id] == 0:
            continue

        report(
            f"{block_id}: "
            f"receiving={counts['receiving_block']}, "
            f"writeBlock exceptions={counts['writeblock_exception']}, "
            f"responder termination={counts['packetresponder_terminating']}, "
            f"responder exceptions={counts['packetresponder_exception']}"
        )

        shown += 1

        if shown == 15:
            break

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\nReport saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
