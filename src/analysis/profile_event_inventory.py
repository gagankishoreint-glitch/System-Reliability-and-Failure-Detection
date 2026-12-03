#how concentrated or fragmented those 34,388 templates are.
import csv
from pathlib import Path
from collections import Counter, defaultdict

inventory_path = Path("reports/event_template_inventory.csv")

counts = []
component_counts = Counter()
frequency_bands = Counter()

with inventory_path.open(
    "r", newline="", encoding="utf-8"
) as file:
    reader = csv.DictReader(file)

    for row in reader:
        count = int(row["count"])
        component = row["component"]

        counts.append(count)
        component_counts[component] += 1

        if count == 1:
            frequency_bands["1 occurrence"] += 1
        elif count <= 10:
            frequency_bands["2-10 occurrences"] += 1
        elif count <= 100:
            frequency_bands["11-100 occurrences"] += 1
        elif count <= 1000:
            frequency_bands["101-1000 occurrences"] += 1
        else:
            frequency_bands["Over 1000 occurrences"] += 1

total_templates = len(counts)
total_records = sum(counts)

print("EVENT INVENTORY PROFILE")
print("=" * 55)
print(f"Unique templates: {total_templates:,}")
print(f"Records represented: {total_records:,}")
print(f"Singleton templates: {frequency_bands['1 occurrence']:,}")

print("\nFREQUENCY DISTRIBUTION")
for band, count in frequency_bands.items():
    percentage = count / total_templates * 100
    print(f"{band}: {count:,} ({percentage:.2f}%)")

print("\nTEMPLATES PER COMPONENT")
for component, count in component_counts.most_common():
    print(f"{component}: {count:,}")

print("\nTOP 20 TEMPLATES BY OCCURRENCE")
with inventory_path.open(
    "r", newline="", encoding="utf-8"
) as file:
    reader = csv.DictReader(file)
    rows = sorted(
        reader,
        key=lambda row: int(row["count"]),
        reverse=True
    )

for row in rows[:20]:
    print(
        f"{int(row['count']):>10,} | "
        f"{row['component']} | {row['template']}"
    )
