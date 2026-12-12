
from pathlib import Path
from typing import Iterator

from src.analysis.export_unified_block_events_v2 import (
    extract_record,
    classify_fsnamesystem,
    classify_other_component,
)


def parse_line(line: str) -> dict | None:
    """
    Parse one raw HDFS log record.

    Returns None if the record contains no block ID.
    """

    record = extract_record(line)

    if record is None:
        return None

    component = record["component"]
    message = record["message"]

    if component == "dfs.FSNamesystem":
        event_type, block_id, details, status = (
            classify_fsnamesystem(message)
        )

        if block_id is not None:
            event_blocks = [block_id]
        else:
            event_type = "fsnamesystem_other"
            event_blocks = record["block_ids"]
            details = {}
            status = "unclassified"

    else:
        event_type, status = classify_other_component(
            component,
            message,
        )

        event_blocks = record["block_ids"]
        details = {}

    return {
        "timestamp": record["timestamp"],
        "component": component,
        "event_type": event_type,
        "classification_status": status,
        "block_ids": event_blocks,
        "details": details,
        "message": message,
    }


def iter_log_events(path: Path) -> Iterator[dict]:
    """
    Stream a raw HDFS log file and yield normalized event records.

    Does not load the entire file into memory.
    """

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as source:

        for line_number, line in enumerate(source, start=1):
            record = parse_line(line)

            if record is None:
                continue

            for block_id in record["block_ids"]:
                yield {
                    "line_number": line_number,
                    "timestamp": record["timestamp"],
                    "block_id": block_id,
                    "component": record["component"],
                    "event_type": record["event_type"],
                    "classification_status": (
                        record["classification_status"]
                    ),
                    "details": record["details"],
                    "message": record["message"],
                }
