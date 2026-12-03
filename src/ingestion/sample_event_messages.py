
import re
import random
from pathlib import Path
from collections import defaultdict

raw_path = Path("data/raw/HDFS.log")
report_dir = Path("reports")

report_dir.mkdir(parents=True, exist_ok=True)

log_pattern = re.compile(
    r"^(\d{6})\s+(\d{6})\s+(\d+)\s+"
    r"(\w+)\s+([^:]+):\s*(.*)$"
)

SAMPLE_SIZE = 15
rng = random.Random(42)

# Number of records encountered per component
component_counts = defaultdict(int)

# Reservoir samples for each component
component_samples = defaultdict(list)

with raw_path.open(
    "r",
    encoding="ascii",
    errors="replace"
) as file:

    for line_number, raw in enumerate(file, 1):

        line = raw.rstrip("\r\n")

        match = log_pattern.match(line)

        if not match:
            continue

        date, time, pid, severity, component, message = (
            match.groups()
        )

        component = component.strip()

        # Update the component's total count
        component_counts[component] += 1

        # Get this component's sample
        samples = component_samples[component]

        if len(samples) < SAMPLE_SIZE:

            samples.append(
                (line_number, severity, message)
            )

        else:

            index = rng.randrange(
                component_counts[component]
            )

            if index < SAMPLE_SIZE:

                samples[index] = (
                    line_number,
                    severity,
                    message
                )


# Build report
report = [
    "HDFS EVENT DISCOVERY - COMPONENT SAMPLES",
    "=" * 60
]

for component in sorted(component_counts):

    report += [
        "",
        "=" * 60,
        f"COMPONENT: {component}",
        f"TOTAL RECORDS: {component_counts[component]}",
        f"SAMPLED RECORDS: {len(component_samples[component])}",
        "=" * 60
    ]

    for number, severity, message in component_samples[component]:

        report.append(
            f"\nLINE {number} | {severity}"
        )

        report.append(message)


output_path = report_dir / "event_discovery_samples.txt"

output_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n".join(report[:15]))
print(f"\nFull report saved at: {output_path.resolve()}")
