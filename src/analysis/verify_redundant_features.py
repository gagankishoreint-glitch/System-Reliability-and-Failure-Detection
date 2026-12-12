
import csv
from pathlib import Path

REPORT = Path("reports/feature_dependence_training.csv")

PAIRS = [
    ("event_block_map_updated", "event_block_received"),
    ("event_block_transfer_received", "event_block_transmitted"),
    ("event_transfer_thread_started", "event_replication_request"),
    ("event_block_file_deletion", "event_delete"),
]

with REPORT.open(newline="") as f:
    rows = list(csv.DictReader(f))

for class_name in ("Normal", "Anomaly"):
    print(f"\n{'=' * 75}")
    print(class_name)
    print(f"{'=' * 75}")

    for a, b in PAIRS:
        row = next(
            r for r in rows
            if r["class"] == class_name
            and {r["feature_a"], r["feature_b"]} == {a, b}
        )

        n = int(row["class_samples"])
        n11 = int(row["joint_count"])
        n1 = round(float(row["p_feature_a"]) * n)
        n2 = round(float(row["p_feature_b"]) * n)

        n10 = n1 - n11
        n01 = n2 - n11
        disagreements = n10 + n01

        print(f"\n{a}")
        print(f"  {b}")
        print(f"  Both present:       {n11:,}")
        print(f"  Only feature A:     {n10:,}")
        print(f"  Only feature B:     {n01:,}")
        print(f"  Disagreements:      {disagreements:,}")
