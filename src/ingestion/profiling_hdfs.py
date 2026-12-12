
"""
This script will:
- Stream through the raw file.
- Identify the provisional HDFS record structure.
- Count severity levels and components.
- Count block ID references.
- Identify empty and malformed records.
- Collect examples of unrecognized structures.
- Check timestamp ordering.
- Preserve representative random samples.
"""

import re
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

raw_path = Path("data/raw/HDFS.log")
report_dir = Path("reports")
report_dir.mkdir(parents=True, exist_ok=True)

# My regex pattern for the  HDFS structure
Pattern = re.compile(
    r"^(\d{6})\s+(\d{6})\s+(\d+)\s+(\w+)\s+([^:]+):\s*(.*)$"
)

blockedpattern = re.compile(r"blk_-?\d+")

rng = random.Random(42)

counts = Counter()
severities = Counter()
components = Counter()
block_counts = Counter()

malformed_examples = []

SAMPLE_SIZE = 30
samples = []

total_lines = 0

previous_timestamp = None
first_timestamp = None
last_timestamp = None
out_of_order = 0


with raw_path.open("r", encoding="ascii", errors="replace") as f:

    for line_number, raw in enumerate(f, 1):

        total_lines += 1

        line = raw.rstrip("\r\n")

        # Reservoir sampling across all raw lines
        if len(samples) < SAMPLE_SIZE:
            samples.append((line_number, line))
        else:
            index = rng.randrange(total_lines)

            if index < SAMPLE_SIZE:
                samples[index] = (line_number, line)

        if not line.strip():
            counts["empty"] += 1
            continue

        match = Pattern.match(line)

        if not match:
            counts["unrecognized_or_malformed"] += 1

            if len(malformed_examples) < 10:
                malformed_examples.append(
                    (line_number, line)
                )

            continue

        date, time, pid, severity, component, message = (
            match.groups()
        )

        counts["recognized_hdfs_structure"] += 1

        severities[severity] += 1
        components[component.strip()] += 1

        ids = blockedpattern.findall(message)
        block_counts[len(ids)] += 1

        try:
            timestamp = datetime.strptime(
                date + time,
                "%y%m%d%H%M%S"
            )
        except ValueError:
            counts["invalid_timestamp"] += 1
            continue

        if first_timestamp is None:
            first_timestamp = timestamp

        if (
            previous_timestamp is not None
            and timestamp < previous_timestamp
        ):
            out_of_order += 1

        previous_timestamp = timestamp
        last_timestamp = timestamp


# Write the report
report_lines = [
    "HDFS RAW DATA PROFILE",
    "=" * 50,
    f"Total lines: {total_lines}",
    "",
    "RECORD CLASSIFICATION",
]

for category, count in counts.items():
    report_lines.append(f"{category}: {count}")

report_lines += [
    "",
    "SEVERITY COUNTS",
]

for key, value in severities.most_common():
    report_lines.append(f"{key}: {value}")

report_lines += [
    "",
    "TOP 20 COMPONENTS",
]

for key, value in components.most_common(20):
    report_lines.append(f"{key}: {value}")

report_lines += [
    "",
    "BLOCK REFERENCES PER RECORD",
]

for key, value in sorted(block_counts.items()):
    report_lines.append(f"{key} references: {value}")

report_lines += [
    "",
    f"Distinct components: {len(components)}",
    f"First timestamp: {first_timestamp}",
    f"Last timestamp: {last_timestamp}",
    f"Out-of-order transitions: {out_of_order}",
]

(report_dir / "hdfs_profile.txt").write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

sample_text = "\n".join(
    f"LINE {number}: {line}"
    for number, line in sorted(samples)
)

(report_dir / "hdfs_samples.txt").write_text(
    sample_text,
    encoding="utf-8"
)

exception_text = "\n".join(
    f"LINE {number}: {line}"
    for number, line in malformed_examples
)

(report_dir / "unrecognized_examples.txt").write_text(
    exception_text,
    encoding="utf-8"
)

print("\n".join(report_lines))
print("\nReports saved.")


#reading the 11 mill lines in my device took me about 1-2 mintues.
#ids = blockedpattern.findall(message)
#block_counts[len(ids)] += 1