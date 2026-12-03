import re
from pathlib import Path
from collections import Counter

raw_path = Path("data/raw/HDFS.log")

log_pattern = re.compile(
    r"^(\d{6})\s+(\d{6})\s+(\d+)\s+"
    r"(\w+)\s+([^:]+):\s*(.*)$"
)

target_component = "dfs.PendingReplicationBlocks$PendingReplicationMonitor"

records = []

with raw_path.open("r", encoding="ascii", errors="replace") as file:
    for line_number, raw in enumerate(file, 1):
        line = raw.rstrip("\r\n")
        match = log_pattern.match(line)

        if not match:
            continue

        date, time, pid, severity, component, message = match.groups()

        if component.strip() == target_component:
            records.append({
                "line_number": line_number,
                "date": date,
                "time": time,
                "pid": pid,
                "severity": severity,
                "message": message
            })

print(f"Component: {target_component}")
print(f"Total records: {len(records)}")
print(f"Severity distribution: {Counter(r['severity'] for r in records)}")

for record in records:
    print(
        f"\nLINE {record['line_number']} | "
        f"{record['date']} {record['time']} | "
        f"PID {record['pid']} | {record['severity']}"
    )
    print(record["message"])