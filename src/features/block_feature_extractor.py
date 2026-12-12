
import sqlite3
import tempfile

from collections.abc import Iterable, Iterator
from pathlib import Path

from src.ingestion.hdfs_log_parser import iter_log_events


# This order must remain identical to the trained model's feature order.
FEATURES = (
    "event_receiving_block",
    "event_block_map_updated",
    "event_packetresponder_terminating",
    "event_block_received",
    "event_block_file_deletion",
    "event_delete",
    "event_allocateBlock",
    "event_block_served",
    "event_block_serving_exception",
    "event_block_verification_succeeded",
    "event_block_transfer_received",
    "event_transfer_thread_started",
    "event_replication_request",
    "event_block_transmitted",
    "event_writeblock_exception",
    "event_empty_packet_received",
    "event_unowned_block_registration_request",
    "event_redundant_registration_request",
    "event_block_receiver_exception",
    "event_packet_responder_interrupted",
    "event_packetresponder_exception",
    "event_block_file_offset_changed",
    "event_replication_timeout",
    "event_existing_block_detected",
    "event_block_transfer_failed",
    "event_remove_from_needed_replications",
)

EVENT_TO_FEATURE = {
    feature.removeprefix("event_"): feature
    for feature in FEATURES
}

BATCH_SIZE = 25_000


UPSERT_SQL = """
INSERT INTO event_counts (block_id, event_type, event_count)
VALUES (?, ?, 1)
ON CONFLICT(block_id, event_type)
DO UPDATE SET event_count = event_count + 1
"""


def iter_block_features(
    events: Iterable[dict],
) -> Iterator[tuple[str, dict[str, int]]]:
    """
    Aggregate normalized event records into per-block feature vectors.

    Uses temporary SQLite storage instead of retaining all block
    counters in Python memory.

    Each yielded item is:
        (block_id, {feature_name: integer_count, ...})

    Unclassified and unsupported event types are ignored.
    """

    with tempfile.TemporaryDirectory(
        prefix="hdfs_feature_extraction_"
    ) as temporary_directory:

        database_path = (
            Path(temporary_directory) / "block_features.sqlite"
        )

        connection = sqlite3.connect(database_path)

        try:
            connection.execute("""
                CREATE TABLE event_counts (
                    block_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_count INTEGER NOT NULL,
                    PRIMARY KEY (block_id, event_type)
                ) WITHOUT ROWID
            """)

            connection.execute("PRAGMA journal_mode = OFF")
            connection.execute("PRAGMA synchronous = OFF")
            connection.execute("PRAGMA cache_size = -50000")

            batch = []

            for event in events:
                block_id = event.get("block_id")
                event_type = event.get("event_type")

                if not block_id:
                    raise ValueError(
                        "Event contains an empty or missing block_id"
                    )

                if event_type not in EVENT_TO_FEATURE:
                    continue

                batch.append((block_id, event_type))

                if len(batch) >= BATCH_SIZE:
                    with connection:
                        connection.executemany(UPSERT_SQL, batch)

                    batch.clear()

            if batch:
                with connection:
                    connection.executemany(UPSERT_SQL, batch)

            cursor = connection.execute("""
                SELECT block_id, event_type, event_count
                FROM event_counts
                ORDER BY block_id, event_type
            """)

            current_block_id = None
            current_features = None

            for block_id, event_type, count in cursor:

                if block_id != current_block_id:

                    if current_block_id is not None:
                        yield current_block_id, current_features

                    current_block_id = block_id
                    current_features = {
                        feature: 0
                        for feature in FEATURES
                    }

                feature_name = EVENT_TO_FEATURE[event_type]
                current_features[feature_name] = count

            if current_block_id is not None:
                yield current_block_id, current_features

        finally:
            connection.close()


def iter_log_features(
    log_path: Path,
) -> Iterator[tuple[str, dict[str, int]]]:
    """
    Parse a raw HDFS log and yield one feature vector per block.
    """

    if not log_path.exists():
        raise FileNotFoundError(log_path)

    events = iter_log_events(log_path)

    yield from iter_block_features(events)
