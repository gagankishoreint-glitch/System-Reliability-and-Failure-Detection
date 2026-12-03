
import re
from pathlib import Path
from collections import Counter

RAW_PATH = Path("data/raw/HDFS.log")

LOG_PATTERN = re.compile(
    r"^(\d{6})\s+(\d{6})\s+(\d+)\s+"
    r"(\w+)\s+([^:]+):\s*(.*)$"
)

target = "dfs.FSNamesystem"

operation_counts = Counter()
allocate_samples = []

with RAW_PATH.open("r", encoding="ascii", errors="replace") as file:
    for line_number, raw in enumerate(file, 1):
        line = raw.rstrip("\r\n")
        match = LOG_PATTERN.match(line)

        if not match:
            continue

        date, time, pid, severity, component, message = match.groups()

        if component.strip() != target:
            continue

        # Identify the operation family.
        operation_match = re.search(
            r"NameSystem\.([A-Za-z]+)",
            message
        )

        operation = (
            operation_match.group(1)
            if operation_match
            else "OTHER"
        )

        operation_counts[operation] += 1

        if operation == "allocateBlock" and len(allocate_samples) < 30:
            allocate_samples.append(
                (line_number, message)
            )

print("FSNAMESYSTEM OPERATION DISTRIBUTION")
print("=" * 60)

for operation, count in operation_counts.most_common():
    print(f"{operation:<25} {count:>12,}")

print("\nALLOCATEBLOCK EXAMPLES")
print("=" * 60)

for line_number, message in allocate_samples:
    print(f"\nLINE {line_number}")
    print(message)
