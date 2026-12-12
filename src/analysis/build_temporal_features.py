
import csv
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "data/intermediate/unified_block_events_v2.csv"
OUTPUT = ROOT / "data/processed/hdfs_temporal_features.csv"
REPORT = ROOT / "reports/temporal_feature_build_report.txt"

TIMESTAMP_FORMAT = "%y%m%d%H%M%S"


def parse_timestamp(value):
    """Convert compact HDFS timestamp into integer seconds."""
    dt = datetime.strptime(value, TIMESTAMP_FORMAT)

    # Avoid machine-local timezone assumptions.
    return (
        dt.toordinal() * 86400
        + dt.hour * 3600
        + dt.minute * 60
        + dt.second
    )


def format_timestamp(value):
    """Convert integer seconds back to a readable timestamp."""
    day, seconds = divmod(value, 86400)
    dt = datetime.fromordinal(day)

    hour, seconds = divmod(seconds, 3600)
    minute, second = divmod(seconds, 60)

    dt = dt.replace(
        hour=hour,
        minute=minute,
        second=second,
    )
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def main():
    # Per-block aggregation state.
    #
    # first_timestamp
    # last_timestamp
    # previous_timestamp
    # event_count
    # zero_gap_count
    # positive_gap_count
    # positive_gap_sum
    # maximum_positive_gap

    blocks = {}

    total_records = 0
    invalid_timestamps = 0
    missing_block_ids = 0
    line_order_violations = 0
    timestamp_order_violations = 0

    previous_line_number = None
    previous_global_timestamp = None

    # Cache timestamp conversions because many records share timestamps.
    timestamp_cache = {}

    print("Reading event data and aggregating temporal features...")

    with SOURCE.open(newline="") as handle:
        reader = csv.DictReader(handle)

        required = {
            "line_number",
            "timestamp",
            "block_id",
            "component",
            "event_type",
        }

        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing source columns: {sorted(missing)}")

        for row in reader:
            total_records += 1

            block_id = row["block_id"]
            if not block_id:
                missing_block_ids += 1
                continue

            line_number = int(row["line_number"])

            if (
                previous_line_number is not None
                and line_number < previous_line_number
            ):
                line_order_violations += 1

            previous_line_number = line_number

            timestamp_text = row["timestamp"]

            try:
                timestamp = timestamp_cache.get(timestamp_text)

                if timestamp is None:
                    timestamp = parse_timestamp(timestamp_text)
                    timestamp_cache[timestamp_text] = timestamp

            except ValueError:
                invalid_timestamps += 1
                continue

            if (
                previous_global_timestamp is not None
                and timestamp < previous_global_timestamp
            ):
                timestamp_order_violations += 1

            previous_global_timestamp = timestamp

            state = blocks.get(block_id)

            if state is None:
                blocks[block_id] = [
                    timestamp,  # first timestamp
                    timestamp,  # last timestamp
                    timestamp,  # previous timestamp
                    1,           # event count
                    0,           # zero-gap count
                    0,           # positive-gap count
                    0,           # positive-gap sum
                    0,           # maximum positive gap
                ]
                continue

            gap = timestamp - state[2]

            if gap < 0:
                raise ValueError(
                    f"Negative gap for block {block_id}: {gap}"
                )

            if gap == 0:
                state[4] += 1
            else:
                state[5] += 1
                state[6] += gap
                state[7] = max(state[7], gap)

            state[1] = timestamp
            state[2] = timestamp
            state[3] += 1

            if total_records % 1_000_000 == 0:
                print(
                    f"Processed {total_records:,} records | "
                    f"{len(blocks):,} blocks"
                )

    if invalid_timestamps:
        raise ValueError(
            f"Invalid timestamps encountered: {invalid_timestamps}"
        )

    if missing_block_ids:
        raise ValueError(
            f"Missing block IDs encountered: {missing_block_ids}"
        )

    if line_order_violations:
        raise ValueError(
            f"Line-order violations: {line_order_violations}"
        )

    if timestamp_order_violations:
        raise ValueError(
            f"Timestamp-order violations: {timestamp_order_violations}"
        )

    print("\nWriting temporal feature dataset...")

    fieldnames = [
        "block_id",
        "event_count",
        "first_event_timestamp",
        "last_event_timestamp",
        "observed_duration_seconds",
        "consecutive_event_pairs",
        "zero_gap_count",
        "positive_gap_count",
        "zero_gap_fraction",
        "mean_positive_gap_seconds",
        "maximum_positive_gap_seconds",
    ]

    total_output_events = 0
    total_zero_gaps = 0
    total_positive_gaps = 0
    invalid_durations = 0

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for block_id, state in blocks.items():
            (
                first_timestamp,
                last_timestamp,
                previous_timestamp,
                event_count,
                zero_gap_count,
                positive_gap_count,
                positive_gap_sum,
                maximum_positive_gap,
            ) = state

            duration = last_timestamp - first_timestamp
            consecutive_pairs = event_count - 1

            if duration < 0:
                invalid_durations += 1

            if zero_gap_count + positive_gap_count != consecutive_pairs:
                raise ValueError(
                    f"Gap count mismatch for block {block_id}"
                )

            zero_gap_fraction = (
                zero_gap_count / consecutive_pairs
                if consecutive_pairs else 0.0
            )

            mean_positive_gap = (
                positive_gap_sum / positive_gap_count
                if positive_gap_count else 0.0
            )

            writer.writerow({
                "block_id": block_id,
                "event_count": event_count,
                "first_event_timestamp": format_timestamp(
                    first_timestamp
                ),
                "last_event_timestamp": format_timestamp(
                    last_timestamp
                ),
                "observed_duration_seconds": duration,
                "consecutive_event_pairs": consecutive_pairs,
                "zero_gap_count": zero_gap_count,
                "positive_gap_count": positive_gap_count,
                "zero_gap_fraction": zero_gap_fraction,
                "mean_positive_gap_seconds": mean_positive_gap,
                "maximum_positive_gap_seconds": maximum_positive_gap,
            })

            total_output_events += event_count
            total_zero_gaps += zero_gap_count
            total_positive_gaps += positive_gap_count

    if total_output_events != total_records:
        raise ValueError(
            f"Event reconciliation failed: "
            f"{total_output_events} != {total_records}"
        )

    if invalid_durations:
        raise ValueError(
            f"Invalid durations: {invalid_durations}"
        )

    report = [
        "TEMPORAL FEATURE BUILD REPORT",
        "=" * 55,
        f"Input records: {total_records:,}",
        f"Output blocks: {len(blocks):,}",
        f"Output events reconciled: {total_output_events:,}",
        f"Invalid timestamps: {invalid_timestamps:,}",
        f"Missing block IDs: {missing_block_ids:,}",
        f"Line-order violations: {line_order_violations:,}",
        f"Timestamp-order violations: {timestamp_order_violations:,}",
        f"Invalid durations: {invalid_durations:,}",
        f"Total consecutive event pairs: {total_records - len(blocks):,}",
        f"Zero-second gaps: {total_zero_gaps:,}",
        f"Positive-second gaps: {total_positive_gaps:,}",
        f"Gap reconciliation: "
        f"{total_zero_gaps + total_positive_gaps:,} / "
        f"{total_records - len(blocks):,}",
        f"Distinct timestamps cached: {len(timestamp_cache):,}",
        "",
        f"Output: {OUTPUT}",
    ]

    report_text = "\n".join(report)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report_text + "\n")

    print("\n" + report_text)


if __name__ == "__main__":
    main()
