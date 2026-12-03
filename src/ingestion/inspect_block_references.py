
import re
from pathlib import Path
from collections import Counter

raw_path = Path("data/raw/HDFS.log")
report_dir = Path("reports")

block_pattern = re.compile(r"blk_-?\d+")

# HDFS  parser
log_pattern = re.compile(
    r"^(\d{6})\s+(\d{6})\s+(\d+)\s+"
    r"(\w+)\s+([^:]+):\s*(.*)$"
)
SAMPLE_SIZE = 25
samples = []

two_reference_count = 0
same_id_count = 0
different_id_count = 0

# Additional  counters
two_ref_components = Counter()
two_ref_messages = Counter()
deletion_records = 0

with raw_path.open("r", encoding="ascii", errors="replace") as f:

    for line_number, raw in enumerate(f, 1):

        line = raw.rstrip("\r\n")

        # Parse the HDFS log structure
        match = log_pattern.match(line)

        if not match:
            continue

        date, time, pid, severity, component, message = (
            match.groups()
        )

        # Extract block IDs from the message
        ids = block_pattern.findall(message)

        if len(ids) != 2:
            continue

        two_reference_count += 1

        # Identify the component
        two_ref_components[component.strip()] += 1

        # Identify deletion records
        if "Deleting block" in message:
            deletion_records += 1

        # Group messages by their prefix
        message_prefix = message.split("blk_")[0].strip()
        two_ref_messages[message_prefix] += 1

        if ids[0] == ids[1]:
            same_id_count += 1
        else:
            different_id_count += 1

        if len(samples) < SAMPLE_SIZE:
            samples.append(
                (line_number, ids[0], ids[1], line)
            )
# Build report
report = [
    "TWO BLOCK REFERENCE INVESTIGATION",
    "=" * 50,
    f"Total records with two references: {two_reference_count}",
    f"Same block ID repeated: {same_id_count}",
    f"Different block IDs: {different_id_count}",
    "",
    "EXAMPLES",
]

for number, first_id, second_id, line in samples:
    report.append(f"\nLINE {number}")
    report.append(f"First ID: {first_id}")
    report.append(f"Second ID: {second_id}")
    report.append(line)
# Add component analysis
report += [
    "",
    "TWO-REFERENCE RECORDS BY COMPONENT",
]

for key, value in two_ref_components.most_common():
    report.append(f"{key}: {value}")

# Add message pattern analysis
report += [
    "",
    "TWO-REFERENCE MESSAGE PATTERNS",
]
for key, value in two_ref_messages.most_common():
    report.append(f"{key}: {value}")


report += [
    "",
    f"Two-reference deletion records: {deletion_records}",
]



# Save report
report_dir.mkdir(parents=True, exist_ok=True)
output_path = report_dir / "block_reference_analysis.txt"
output_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n".join(report))
print(f"\nReport saved at: {output_path.resolve()}")
