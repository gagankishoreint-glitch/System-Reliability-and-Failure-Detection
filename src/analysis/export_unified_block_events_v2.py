
import csv
import re
import json
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_LOG = PROJECT_ROOT / "data" / "raw" / "HDFS.log"

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "intermediate"
    / "unified_block_events_v2.csv"
)


# ============================================================
# EXPECTED FSNAMESYSTEM COUNTS
# These were validated in the original investigation.
# ============================================================

EXPECTED_FS_COUNTS = {
    "allocateBlock": 575_061,
    "block_map_updated": 1_719_741,
    "redundant_registration_request": 975,
    "unowned_block_registration_request": 1_288,
    "replication_request": 7_002,
    "delete": 1_396_174,
    "remove_from_needed_replications": 4,
}


# ============================================================
# GENERAL PATTERNS
# ============================================================

BLOCK_PATTERN = re.compile(r"blk_-?\d+")

COMPONENT_PATTERN = re.compile(
    r"\b(?:INFO|WARN|ERROR|DEBUG)\s+([\w.$]+):"
)

TIMESTAMP_PATTERN = re.compile(
    r"^(\d{6})\s+(\d{6})"
)

IP_PORT = r"\d{1,3}(?:\.\d{1,3}){3}:\d+"

BLOCK_ID = r"blk_-?\d+"


# ============================================================
# FSNAMESYSTEM PATTERNS
# Preserve the original validated rules.
# ============================================================

ALLOCATE_PATTERN = re.compile(
    rf"NameSystem\.allocateBlock:.*?(?P<block_id>{BLOCK_ID})"
)

BLOCK_MAP_PATTERN = re.compile(
    rf"NameSystem\.addStoredBlock:\s*"
    rf"blockMap updated:\s*"
    rf"(?P<datanode>{IP_PORT})\s+is added to "
    rf"(?P<block_id>{BLOCK_ID})"
)

REDUNDANT_PATTERN = re.compile(
    rf"NameSystem\.addStoredBlock:\s*"
    rf"Redundant addStoredBlock request received for "
    rf"(?P<block_id>{BLOCK_ID})\s+on "
    rf"(?P<datanode>{IP_PORT})"
)

UNOWNED_PATTERN = re.compile(
    rf"NameSystem\.addStoredBlock:\s*"
    rf"addStoredBlock request received for "
    rf"(?P<block_id>{BLOCK_ID})\s+on "
    rf"(?P<datanode>{IP_PORT})\s+size\s+"
    rf"(?P<size>\d+)\s+But it does not belong to any file\."
)

REPLICATION_PATTERN = re.compile(
    rf"ask\s+(?P<source>{IP_PORT})\s+to replicate "
    rf"(?P<block_id>{BLOCK_ID})\s+to datanode\(s\)\s+"
    rf"(?P<destinations>.+)"
)

DELETE_PATTERN = re.compile(
    rf"NameSystem\.delete:\s*"
    rf"(?P<block_id>{BLOCK_ID})\s+"
    rf"is added to invalidSet of (?P<datanode>{IP_PORT})"
)

REMOVE_NEEDED_PATTERN = re.compile(
    rf"Removing block\s+(?P<block_id>{BLOCK_ID})"
    rf"\s+from neededReplications"
)


# ============================================================
# FSNAMESYSTEM CLASSIFICATION
# ============================================================

def classify_fsnamesystem(message):

    patterns = [
        (
            "allocateBlock",
            ALLOCATE_PATTERN,
            lambda m: {
                "path": message.split(
                    "NameSystem.allocateBlock:", 1
                )[-1].strip()
            }
        ),
        (
            "block_map_updated",
            BLOCK_MAP_PATTERN,
            lambda m: {
                "datanode": m.group("datanode")
            }
        ),
        (
            "redundant_registration_request",
            REDUNDANT_PATTERN,
            lambda m: {
                "datanode": m.group("datanode")
            }
        ),
        (
            "unowned_block_registration_request",
            UNOWNED_PATTERN,
            lambda m: {
                "datanode": m.group("datanode"),
                "size": int(m.group("size"))
            }
        ),
        (
            "replication_request",
            REPLICATION_PATTERN,
            lambda m: {
                "source": m.group("source"),
                "destinations": m.group("destinations").strip()
            }
        ),
        (
            "delete",
            DELETE_PATTERN,
            lambda m: {
                "datanode": m.group("datanode")
            }
        ),
        (
            "remove_from_needed_replications",
            REMOVE_NEEDED_PATTERN,
            lambda m: {}
        ),
    ]

    for event_type, pattern, details_function in patterns:

        match = pattern.search(message)

        if match:
            return (
                event_type,
                match.group("block_id"),
                details_function(match),
                "validated"
            )

    return None, None, {}, "unclassified"


# ============================================================
# OTHER COMPONENT CLASSIFICATION
# New categories remain provisional.
# ============================================================

def classify_other_component(component, message):

    lower = message.lower()

    # --------------------------------------------------------
    # PACKET RESPONDER
    # --------------------------------------------------------

    if component == "dfs.DataNode$PacketResponder":

        if "interrupted" in lower:
            return "packet_responder_interrupted", "provisional"

        if "terminating" in lower:
            return "packetresponder_terminating", "provisional"

        if "exception" in lower:
            return "packetresponder_exception", "provisional"

        if "received block" in lower:
            return "block_received", "provisional"

    # --------------------------------------------------------
    # DATA XCEIVER
    # --------------------------------------------------------

    if component == "dfs.DataNode$DataXceiver":

        if "got exception while serving" in lower:
            return "block_serving_exception", "provisional"

        if "writeblock" in lower and "exception" in lower:
            return "writeblock_exception", "provisional"

        if "receiving block" in lower:
            return "receiving_block", "provisional"

        if "served block" in lower:
            return "block_served", "provisional"

        if "received block" in lower:
            return "block_transfer_received", "provisional"

    # --------------------------------------------------------
    # FS DATASET
    # --------------------------------------------------------

    if component == "dfs.FSDataset":

        if "deleting block" in lower:
            return "block_file_deletion", "provisional"

    # --------------------------------------------------------
    # DATA BLOCK SCANNER
    # --------------------------------------------------------

    if component == "dfs.DataBlockScanner":

        if "verification succeeded for" in lower:
            return "block_verification_succeeded", "provisional"

        if "adding an already existing block" in lower:
            return "existing_block_detected", "provisional"

    # --------------------------------------------------------
    # DATANODE
    # --------------------------------------------------------

    if component == "dfs.DataNode":

        if "starting thread to transfer block" in lower:
            return "transfer_thread_started", "provisional"

    # --------------------------------------------------------
    # DATA TRANSFER
    # --------------------------------------------------------

    if component == "dfs.DataNode$DataTransfer":

        if "failed to transfer" in lower:
            return "block_transfer_failed", "provisional"

        if "transmitted block" in lower:
            return "block_transmitted", "provisional"

    # --------------------------------------------------------
    # BLOCK RECEIVER
    # --------------------------------------------------------

    if component == "dfs.DataNode$BlockReceiver":

        if "exception in receiveblock" in lower:
            return "block_receiver_exception", "provisional"

        if "receiving empty packet" in lower:
            return "empty_packet_received", "provisional"

        if "changing block file offset" in lower:
            return "block_file_offset_changed", "provisional"

    # --------------------------------------------------------
    # PENDING REPLICATION MONITOR
    # --------------------------------------------------------

    if component == (
        "dfs.PendingReplicationBlocks$PendingReplicationMonitor"
    ):

        if "timed out block" in lower:
            return "replication_timeout", "provisional"

    return "unclassified", "unclassified"


# ============================================================
# LOG RECORD EXTRACTION
# ============================================================

def extract_record(line):

    block_matches = BLOCK_PATTERN.findall(line)

    # Deduplicate identical block references within one record.
    block_ids = list(dict.fromkeys(block_matches))

    if not block_ids:
        return None

    component_match = COMPONENT_PATTERN.search(line)
    timestamp_match = TIMESTAMP_PATTERN.match(line)

    component = (
        component_match.group(1)
        if component_match else "UNKNOWN"
    )

    timestamp = (
        timestamp_match.group(1) + timestamp_match.group(2)
        if timestamp_match else ""
    )

    if component_match:
        message = line.split(
            component + ":", 1
        )[-1].strip()
    else:
        message = line.strip()

    return {
        "block_ids": block_ids,
        "raw_reference_count": len(block_matches),
        "component": component,
        "timestamp": timestamp,
        "message": message
    }


# ============================================================
# MAIN EXTRACTION
# ============================================================

def main():

    if not RAW_LOG.exists():
        raise FileNotFoundError(
            f"Raw log not found: {RAW_LOG}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    component_counts = Counter()
    event_counts = Counter()
    status_counts = Counter()

    fs_event_counts = Counter()

    unique_blocks = set()
    unique_blocks_by_event = defaultdict(set)

    total_lines = 0
    lines_with_blocks = 0
    total_event_rows = 0

    duplicate_references = 0
    missing_component = 0
    missing_timestamp = 0

    print("Starting expanded HDFS block-event extraction...")
    print("Input:", RAW_LOG)
    print("Output:", OUTPUT_FILE)

    fields = [
        "line_number",
        "timestamp",
        "block_id",
        "component",
        "event_type",
        "classification_status",
        "raw_reference_count",
        "details",
        "message"
    ]

    with RAW_LOG.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as source, OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as destination:

        writer = csv.DictWriter(
            destination,
            fieldnames=fields
        )

        writer.writeheader()

        for line_number, line in enumerate(
            source, start=1
        ):

            total_lines += 1

            record = extract_record(line)

            if record is None:
                continue

            lines_with_blocks += 1

            component = record["component"]
            message = record["message"]
            block_ids = record["block_ids"]

            if component == "UNKNOWN":
                missing_component += 1

            if not record["timestamp"]:
                missing_timestamp += 1

            duplicate_references += (
                record["raw_reference_count"] - len(block_ids)
            )

            # FSNamesystem has its own detailed parser.
            if component == "dfs.FSNamesystem":

                event_type, parsed_block_id, details, status = (
                    classify_fsnamesystem(message)
                )

                if parsed_block_id is not None:

                    event_blocks = [parsed_block_id]

                    fs_event_counts[event_type] += 1

                else:

                    event_type = "fsnamesystem_other"
                    event_blocks = block_ids
                    details = {}
                    status = "unclassified"

            else:

                event_type, status = classify_other_component(
                    component,
                    message
                )

                event_blocks = block_ids
                details = {}

            # One output row per unique block ID per raw record.
            for block_id in event_blocks:

                writer.writerow({
                    "line_number": line_number,
                    "timestamp": record["timestamp"],
                    "block_id": block_id,
                    "component": component,
                    "event_type": event_type,
                    "classification_status": status,
                    "raw_reference_count": (
                        record["raw_reference_count"]
                    ),
                    "details": json.dumps(
                        details,
                        ensure_ascii=False
                    ),
                    "message": message
                })

                total_event_rows += 1

                component_counts[component] += 1
                event_counts[event_type] += 1
                status_counts[status] += 1

                unique_blocks.add(block_id)
                unique_blocks_by_event[event_type].add(
                    block_id
                )

            if line_number % 1_000_000 == 0:
                print(
                    f"Processed {line_number:,} lines | "
                    f"{total_event_rows:,} event rows"
                )

    # ========================================================
    # REPORT
    # ========================================================

    print("\n" + "=" * 75)
    print("EXPANDED UNIFIED BLOCK EVENT EXTRACTION")
    print("=" * 75)

    print("Total raw lines:", f"{total_lines:,}")
    print("Lines containing block IDs:", f"{lines_with_blocks:,}")
    print("Unique blocks:", f"{len(unique_blocks):,}")
    print("Exported event rows:", f"{total_event_rows:,}")
    print("Repeated block references:", f"{duplicate_references:,}")

    print("\nCOMPONENT COUNTS")
    print("-" * 75)

    for component, count in component_counts.most_common():
        print(f"{component:<52} {count:>12,}")

    print("\nEVENT CATEGORY COUNTS")
    print("-" * 75)

    for event_type, count in event_counts.most_common():
        print(f"{event_type:<52} {count:>12,}")

    print("\nCLASSIFICATION STATUS")
    print("-" * 75)

    for status, count in status_counts.most_common():
        print(f"{status:<52} {count:>12,}")

    print("\nUNIQUE BLOCKS BY EVENT TYPE")
    print("-" * 75)

    for event_type, blocks in sorted(
        unique_blocks_by_event.items()
    ):
        print(f"{event_type:<52} {len(blocks):>12,}")

    # ========================================================
    # VALIDATION
    # ========================================================

    print("\nFSNAMESYSTEM COUNT VALIDATION")
    print("-" * 75)

    all_fs_counts_match = True

    for event_type, expected in EXPECTED_FS_COUNTS.items():

        actual = fs_event_counts[event_type]

        passed = actual == expected

        if not passed:
            all_fs_counts_match = False

        print(
            f"{event_type:<45} "
            f"expected={expected:>10,} "
            f"actual={actual:>10,} "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("\nDATA QUALITY")
    print("-" * 75)

    print("Missing component:", f"{missing_component:,}")
    print("Missing timestamp:", f"{missing_timestamp:,}")

    print("\nFINAL VALIDATION")
    print("-" * 75)

    print(
        "All raw lines processed:",
        total_lines == 11_175_629
    )

    print(
        "All blocks represented:",
        len(unique_blocks) == 575_061
    )

    print(
        "All FSNamesystem expected counts match:",
        all_fs_counts_match
    )

    print(
        "Unclassified event rows:",
        f"{status_counts['unclassified']:,}"
    )

    print("\nExport:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
