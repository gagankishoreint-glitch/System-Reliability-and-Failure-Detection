
import csv
import os

INPUT = "reports/logistic_regression_grouped_test_predictions.csv"
OUTPUT = "reports/logistic_regression_calibration.csv"

N_BINS = 10


def main():
    bins = [
        {
            "count": 0,
            "predicted_sum": 0.0,
            "anomaly_count": 0,
        }
        for _ in range(N_BINS)
    ]

    total = 0
    total_anomalies = 0
    brier_sum = 0.0

    with open(INPUT, newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            actual = 1 if row["actual_label"] == "Anomaly" else 0
            probability = float(
                row["predicted_probability_anomaly"]
            )

            if not 0.0 <= probability <= 1.0:
                raise ValueError(
                    f"Invalid probability: {probability}"
                )

            index = min(int(probability * N_BINS), N_BINS - 1)

            bins[index]["count"] += 1
            bins[index]["predicted_sum"] += probability
            bins[index]["anomaly_count"] += actual

            total += 1
            total_anomalies += actual
            brier_sum += (probability - actual) ** 2

    if total == 0:
        raise RuntimeError("No predictions found")

    rows = []
    weighted_calibration_error = 0.0

    print("\nLOGISTIC REGRESSION CALIBRATION")
    print("=" * 85)
    print(
        f"{'Bin':<12}"
        f"{'Count':>10}"
        f"{'Mean predicted':>20}"
        f"{'Observed anomaly rate':>25}"
        f"{'Absolute gap':>18}"
    )
    print("-" * 85)

    for i, bucket in enumerate(bins):
        count = bucket["count"]

        if count == 0:
            continue

        mean_predicted = bucket["predicted_sum"] / count
        observed_rate = bucket["anomaly_count"] / count
        gap = abs(mean_predicted - observed_rate)

        weighted_calibration_error += (
            count / total
        ) * gap

        lower = i / N_BINS
        upper = (i + 1) / N_BINS

        row = {
            "bin": f"{lower:.1f}-{upper:.1f}",
            "count": count,
            "mean_predicted_probability": mean_predicted,
            "observed_anomaly_rate": observed_rate,
            "absolute_gap": gap,
        }

        rows.append(row)

        print(
            f"{row['bin']:<12}"
            f"{count:>10,}"
            f"{mean_predicted:>20.6f}"
            f"{observed_rate:>25.6f}"
            f"{gap:>18.6f}"
        )

    brier_score = brier_sum / total
    prevalence = total_anomalies / total

    print("-" * 85)
    print(f"Total blocks: {total:,}")
    print(f"Actual anomalies: {total_anomalies:,}")
    print(f"Anomaly prevalence: {prevalence:.6f}")
    print(f"Brier score: {brier_score:.6f}")
    print(
        "Expected calibration error (ECE): "
        f"{weighted_calibration_error:.6f}"
    )

    os.makedirs("reports", exist_ok=True)

    with open(OUTPUT, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "bin",
                "count",
                "mean_predicted_probability",
                "observed_anomaly_rate",
                "absolute_gap",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
