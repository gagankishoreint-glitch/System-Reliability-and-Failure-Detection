import re
from collections import Counter, defaultdict
from pathlib import Path


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_LOG = PROJECT_ROOT / "data" / "raw" / "HDFS.log"

EXPECTED_COUNTS = {
    "allocateBlock": 575_061,
    "block_map_updated": 1_719_741,
    "redundant_registration_request": 975,
    "unowned_block_registration_request": 1_288,
    "replication_request": 7_002,
    "delete": 1_396_174,
    "remove_from_needed_replications": 4,
}

SAMPLE_BLOCK_ID = "blk_-1608999687919862906"


# ------------------------------------------------------------
# REGEX PATTERNS
# ------------------------------------------------------------

BLOCK_ID = r"blk_-?\d+"

BLOCK_ID_PATTERN = re.compile(BLOCK_ID)

IP_PORT = r"\d{1,3}(?:\.\d{1,3}){3}:\d+"

ALLOCATE_PATTERN = re.compile(
    rf"NameSystem\.allocateBlock:.*?(?P<block_id>{BLOCK_ID})"
)

BLOCK_MAP_PATTERN = re.compile(
    rf"NameSystem\.addStoredBlock:\s*"
    rf"blockMap updated:\s*"
    rf"(?P<datanode>{IP_PORT})"
    rf"\s+is added to "
    rf"(?P<block_id>{BLOCK_ID})"
)

REDUNDANT_PATTERN = re.compile(
    rf"NameSystem\.addStoredBlock:\s*"
    rf"Redundant addStoredBlock request received for "
    rf"(?P<block_id>{BLOCK_ID})"
    rf"\s+on "
    rf"(?P<datanode>{IP_PORT})"
)

UNOWNED_PATTERN = re.compile(
    rf"NameSystem\.addStoredBlock:\s*"
    rf"addStoredBlock request received for "
    rf"(?P<block_id>{BLOCK_ID})"
    rf"\s+on "
    rf"(?P<datanode>{IP_PORT})"
    rf"\s+size\s+"
    rf"(?P<size>\d+)"
    rf"\s+But it does not belong to any file\."
)

REPLICATION_PATTERN = re.compile(
    rf"ask\s+"
    rf"(?P<source>{IP_PORT})"
    rf"\s+to replicate "
    rf"(?P<block_id>{BLOCK_ID})"
    rf"\s+to datanode\(s\)\s+"
    rf"(?P<destinations>.+)"
)

DELETE_PATTERN = re.compile(
    rf"NameSystem\.delete:\s*"
    rf"(?P<block_id>{BLOCK_ID})"
    rf"\s+is added to invalidSet of "
    rf"(?P<datanode>{IP_PORT})"
)

REMOVE_NEEDED_PATTERN = re.compile(
    rf"Removing block\s+"
    rf"(?P<block_id>{BLOCK_ID})"
    rf"\s+from neededReplications"
)


# ------------------------------------------------------------
# EVENT CLASSIFICATION
# ------------------------------------------------------------

def classify_event(message):

    match = ALLOCATE_PATTERN.search(message)

    if match:
        return (
            "allocateBlock",
            match.group("block_id"),
            {"path": message.split(
                "NameSystem.allocateBlock:", 1
            )[-1].strip()}
        )

    match = BLOCK_MAP_PATTERN.search(message)

    if match:
        return (
            "block_map_updated",
            match.group("block_id"),
            {"datanode": match.group("datanode")}
        )

    match = REDUNDANT_PATTERN.search(message)

    if match:
        return (
            "redundant_registration_request",
            match.group("block_id"),
            {"datanode": match.group("datanode")}
        )

    match = UNOWNED_PATTERN.search(message)

    if match:
        return (
            "unowned_block_registration_request",
            match.group("block_id"),
            {
                "datanode": match.group("datanode"),
                "size": int(match.group("size"))
            }
        )

    match = REPLICATION_PATTERN.search(message)

    if match:
        return (
            "replication_request",
            match.group("block_id"),
            {
                "source": match.group("source"),
                "destinations": match.group("destinations").strip()
            }
        )

    match = DELETE_PATTERN.search(message)

    if match:
        return (
            "delete",
            match.group("block_id"),
            {"datanode": match.group("datanode")}
        )

    match = REMOVE_NEEDED_PATTERN.search(message)

    if match:
        return (
            "remove_from_needed_replications",
            match.group("block_id"),
            {}
        )

    return None, None, {}


# ------------------------------------------------------------
# TIMESTAMP EXTRACTION
# ------------------------------------------------------------

def extract_timestamp(line):

    match = re.match(
        r"(?P<date>\d{6})\s+(?P<time>\d{6})",
        line
    )

    if match:
        return match.group("date") + match.group("time")

    return None


# ------------------------------------------------------------
# MAIN INVESTIGATION
# ------------------------------------------------------------

def main():

    event_counts = Counter()
    unique_blocks = defaultdict(set)
    block_events = defaultdict(list)

    unclassified_addstored = 0
    unrecognized_block_events = 0

    total_fs_events = 0

    print("Reading HDFS log and investigating block relationships...")

    with RAW_LOG.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if "dfs.FSNamesystem" not in line:
                continue

            total_fs_events += 1

            try:
                message = line.split(
                    "dfs.FSNamesystem:", 1
                )[1].strip()
            except IndexError:
                continue

            event_type, block_id, details = classify_event(message)

            if event_type is None:

                if "NameSystem.addStoredBlock" in message:
                    unclassified_addstored += 1

                if BLOCK_ID_PATTERN.search(message):
                    unrecognized_block_events += 1

                continue

            event_counts[event_type] += 1
            unique_blocks[event_type].add(block_id)

            block_events[block_id].append({
                "line": line_number,
                "timestamp": extract_timestamp(line),
                "event": event_type,
                "details": details,
                "message": message
            })

    # --------------------------------------------------------
    # EVENT INVENTORY
    # --------------------------------------------------------

    print("\nBLOCK EVENT INVENTORY")
    print("=" * 70)

    for event_type, count in event_counts.most_common():
        print(f"{event_type:<46} {count:>12,}")

    print(
        f"\n{'TOTAL CLASSIFIED EVENTS':<46} "
        f"{sum(event_counts.values()):>12,}"
    )

    print(
        f"{'TOTAL FSNamesystem RECORDS':<46} "
        f"{total_fs_events:>12,}"
    )

    # --------------------------------------------------------
    # ADDSTORED BLOCK SUBTYPE ACCOUNTING
    # --------------------------------------------------------

    addstored_types = [
        "block_map_updated",
        "redundant_registration_request",
        "unowned_block_registration_request"
    ]

    addstored_total = sum(
        event_counts[event_type]
        for event_type in addstored_types
    )

    print("\nADDSTORED BLOCK SUBTYPE ACCOUNTING")
    print("-" * 70)

    for event_type in addstored_types:
        print(
            f"{event_type:<46} "
            f"{event_counts[event_type]:>12,}"
        )

    print(f"{'COMBINED ADDSTORED BLOCK':<46} {addstored_total:>12,}")
    print(f"{'EXPECTED ADDSTORED BLOCK':<46} {1_722_004:>12,}")

    # --------------------------------------------------------
    # EXPECTED COUNT VALIDATION
    # --------------------------------------------------------

    print("\nEXPECTED COUNT VALIDATION")
    print("-" * 70)

    for event_type, expected in EXPECTED_COUNTS.items():

        actual = event_counts[event_type]
        status = "PASS" if actual == expected else "FAIL"

        print(
            f"{event_type:<46} "
            f"expected={expected:>10,} "
            f"actual={actual:>10,} "
            f"{status}"
        )

    print(
        "\nUnclassified addStoredBlock:",
        f"{unclassified_addstored:,}"
    )

    print(
        "Unrecognized block-related messages:",
        f"{unrecognized_block_events:,}"
    )

    # --------------------------------------------------------
    # UNIQUE BLOCKS PER EVENT TYPE
    # --------------------------------------------------------

    print("\nUNIQUE BLOCKS PER EVENT TYPE")
    print("-" * 70)

    for event_type, blocks in unique_blocks.items():
        print(f"{event_type:<46} {len(blocks):>12,}")

    # --------------------------------------------------------
    # BLOCK ID OVERLAP
    # --------------------------------------------------------

    print("\nBLOCK ID OVERLAP")
    print("-" * 70)

    event_types = list(unique_blocks.keys())

    for i in range(len(event_types)):

        for j in range(i + 1, len(event_types)):

            first = event_types[i]
            second = event_types[j]

            shared = unique_blocks[first] & unique_blocks[second]

            print(
                f"{first} ∩ {second}: "
                f"{len(shared):,} shared blocks"
            )

    # --------------------------------------------------------
    # SAMPLE BLOCK TIMELINE
    # --------------------------------------------------------

    print("\nSAMPLE BLOCK TIMELINE")
    print("=" * 70)

    sample_events = block_events.get(SAMPLE_BLOCK_ID, [])

    sample_events.sort(key=lambda event: event["line"])

    print("Block ID:", SAMPLE_BLOCK_ID)
    print("Total events:", len(sample_events))

    for event in sample_events:

        print("\n" + "-" * 70)
        print("Line:", event["line"])
        print("Timestamp:", event["timestamp"])
        print("Event:", event["event"])
        print("Details:", event["details"])
        print("Message:", event["message"])

    chronological = all(
        sample_events[i]["line"] <= sample_events[i + 1]["line"]
        for i in range(len(sample_events) - 1)
    )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    all_counts_match = all(
        event_counts[event_type] == expected
        for event_type, expected in EXPECTED_COUNTS.items()
    )

    all_records_classified = (
        sum(event_counts.values()) == total_fs_events
    )

    print("\nFINAL INVESTIGATION")
    print("=" * 70)

    print("Unclassified addStoredBlock:", f"{unclassified_addstored:,}")
    print("Unrecognized block-related messages:", f"{unrecognized_block_events:,}")
    print("Sample timeline chronological by line:", chronological)
    print("All expected event counts match:", all_counts_match)
    print("All FSNamesystem records classified:", all_records_classified)


if __name__ == "__main__":
    main()
