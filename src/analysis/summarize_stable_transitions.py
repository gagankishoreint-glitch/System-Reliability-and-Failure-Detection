
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "reports/training_transition_prevalence.csv"

MIN_NORMAL = 20
MIN_ANOMALY = 20
MIN_TOTAL = 100

def main():
    shared = []
    exclusive = []

    with INPUT.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            normal = int(row["normal_blocks"])
            anomaly = int(row["anomaly_blocks"])
            total = int(row["total_blocks"])

            if normal == 0 and anomaly > 0:
                exclusive.append(row)

            if (
                normal >= MIN_NORMAL
                and anomaly >= MIN_ANOMALY
                and total >= MIN_TOTAL
            ):
                shared.append(row)

    shared.sort(
        key=lambda row: float(row["prevalence_ratio"]),
        reverse=True
    )

    exclusive.sort(
        key=lambda row: int(row["anomaly_blocks"]),
        reverse=True
    )

    print("========== TRANSITION SCREENING ==========")
    print(f"Anomaly-exclusive transitions: {len(exclusive)}")
    print(f"Stable shared transitions:     {len(shared)}")

    print("\nTOP ANOMALY-EXCLUSIVE TRANSITIONS")

    for row in exclusive[:10]:
        print(
            f"{row['source_event']} -> "
            f"{row['destination_event']} | "
            f"Anomaly blocks: {row['anomaly_blocks']}"
        )

    print("\nTOP SHARED TRANSITIONS")
    print(
        f"Minimum support: {MIN_NORMAL} normal and "
        f"{MIN_ANOMALY} anomalous blocks"
    )

    for row in shared[:20]:
        print(
            f"\n{row['source_event']} -> "
            f"{row['destination_event']}"
        )
        print(
            f"Normal: {row['normal_blocks']} | "
            f"Anomaly: {row['anomaly_blocks']} | "
            f"Total: {row['total_blocks']}"
        )
        print(
            f"Normal prevalence: "
            f"{float(row['normal_prevalence']):.4%}"
        )
        print(
            f"Anomaly prevalence: "
            f"{float(row['anomaly_prevalence']):.4%}"
        )
        print(
            f"Prevalence ratio: "
            f"{float(row['prevalence_ratio']):.3f}"
        )


if __name__ == "__main__":
    main()
