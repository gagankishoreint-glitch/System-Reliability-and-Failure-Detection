# This script will scan the raw log and group messages by their normalized structure
import re
import csv
from pathlib import Path
from collections import defaultdict, Counter

RAW_PATH = Path("data/raw/HDFS.log")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATTERN = re.compile(
    r"^(\d{6})\s+(\d{6})\s+(\d+)\s+"
    r"(\w+)\s+([^:]+):\s*(.*)$"
)

# Conservative normalization rules.
BLOCK_PATTERN = re.compile(r"\bblk_-?\d+\b")
IP_PORT_PATTERN = re.compile(
    r"\b(?:\d{1,3}\.){3}\d{1,3}:\d+\b"
)
IP_PATTERN = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
NUMBER_PATTERN = re.compile(r"\b\d+\b")


def normalize_message(message):
    message = BLOCK_PATTERN.sub("<BLOCK_ID>", message)

    message = IP_PORT_PATTERN.sub("<IP:PORT>", message)
    message = IP_PATTERN.sub("<IP>", message)

    # HDFS storage directory index
    message = re.sub(r"\bsubdir\d+\b", "<SUBDIR>", message)

    # EC2-style hostname embedded in file paths
    message = re.sub(
        r"\bip-\d+-\d+-\d+-\d+\.ec2\.internal\b",
        "<HOST>",
        message
    )

    return message


# Key: (component, normalized message)
event_inventory = defaultdict(
    lambda: {
        "count": 0,
        "severities": Counter(),
        "samples": []
    }
)

total_records = 0
unparsed_records = 0

with RAW_PATH.open("r", encoding="ascii", errors="replace") as file:
    for line_number, raw in enumerate(file, 1):
        line = raw.rstrip("\r\n")

        match = LOG_PATTERN.match(line)

        if not match:
            unparsed_records += 1
            continue

        date, time, pid, severity, component, message = match.groups()

        component = component.strip()
        total_records += 1

        template = normalize_message(message)
        key = (component, template)

        entry = event_inventory[key]
        entry["count"] += 1
        entry["severities"][severity] += 1

        # Keep at most three original examples per template.
        if len(entry["samples"]) < 3:
            entry["samples"].append({
                "line": line_number,
                "severity": severity,
                "message": message
            })


# Write structured CSV inventory.
csv_path = REPORT_DIR / "event_template_inventory.csv"

with csv_path.open("w", newline="", encoding="utf-8") as output:
    writer = csv.writer(output)

    writer.writerow([
        "component",
        "template",
        "count",
        "severity_distribution",
        "example_1",
        "example_2",
        "example_3"
    ])

    for (component, template), entry in sorted(
        event_inventory.items(),
        key=lambda item: (-item[1]["count"], item[0][0], item[0][1])
    ):
        severity_summary = dict(entry["severities"])
        examples = [
            sample["message"]
            for sample in entry["samples"]
        ]

        writer.writerow([
            component,
            template,
            entry["count"],
            severity_summary,
            *examples,
            *[""] * (3 - len(examples))
        ])


# Write a readable text report.
report_path = REPORT_DIR / "event_template_inventory.txt"

report = [
    "HDFS EVENT TEMPLATE INVENTORY",
    "=" * 70,
    f"Parsed records: {total_records}",
    f"Unparsed records: {unparsed_records}",
    f"Unique component-template pairs: {len(event_inventory)}",
    f"Distinct components: {len(set(k[0] for k in event_inventory))}",
]

for (component, template), entry in sorted(
    event_inventory.items(),
    key=lambda item: (-item[1]["count"], item[0][0], item[0][1])
):
    report.extend([
        "",
        "-" * 70,
        f"COMPONENT: {component}",
        f"COUNT: {entry['count']}",
        f"SEVERITIES: {dict(entry['severities'])}",
        f"TEMPLATE: {template}",
        "ORIGINAL EXAMPLES:"
    ])

    for sample in entry["samples"]:
        report.append(
            f"  Line {sample['line']} [{sample['severity']}]: "
            f"{sample['message']}"
        )

report_path.write_text("\n".join(report), encoding="utf-8")

print("\n".join(report[:12]))
print(f"\nUnique templates: {len(event_inventory)}")
print(f"CSV saved: {csv_path.resolve()}")
print(f"Report saved: {report_path.resolve()}")
