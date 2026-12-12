
import csv
import math
import os

from src.experiments import run_logistic_regression_experiment as logistic


RESULT_OUTPUT = "reports/platt_calibration_results.csv"
BIN_OUTPUT = "reports/platt_calibration_test_bins.csv"

CALIBRATED_TEST_OUTPUT = (
    "reports/logistic_regression_platt_test_predictions.csv"
)

LAMBDA = 0.01
MAX_ITERATIONS = 200
TOLERANCE = 1e-8
N_BINS = 10


def sigmoid(z):
    if z >= 0:
        e = math.exp(-min(z, 700))
        return 1.0 / (1.0 + e)

    e = math.exp(max(z, -700))
    return e / (1.0 + e)


def logit(p):
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(p / (1.0 - p))


def softplus(z):
    if z > 0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


def objective(scores, labels, slope, intercept):
    total = 0.0

    for score, label in zip(scores, labels):
        z = slope * score + intercept
        total += softplus(z) - label * z

    total /= len(labels)
    total += 0.5 * LAMBDA * slope * slope

    return total


def fit_platt_scaling(probabilities, labels):
    raw_scores = [logit(p) for p in probabilities]

    mean = sum(raw_scores) / len(raw_scores)

    variance = sum(
        (score - mean) ** 2
        for score in raw_scores
    ) / len(raw_scores)

    scale = math.sqrt(variance)

    if scale < 1e-12:
        raise RuntimeError("Calibration scores have no variation")

    scores = [
        (score - mean) / scale
        for score in raw_scores
    ]

    prevalence = sum(labels) / len(labels)

    if prevalence <= 0 or prevalence >= 1:
        raise RuntimeError("Calibration data must contain both classes")

    slope = 1.0
    intercept = logit(prevalence)

    current_loss = objective(
        scores, labels, slope, intercept
    )

    converged = False

    for iteration in range(MAX_ITERATIONS):
        gradient_slope = 0.0
        gradient_intercept = 0.0

        hessian_ss = 0.0
        hessian_si = 0.0
        hessian_ii = 0.0

        n = len(labels)

        for score, label in zip(scores, labels):
            probability = sigmoid(
                slope * score + intercept
            )

            error = probability - label
            variance = probability * (1 - probability)

            gradient_slope += error * score
            gradient_intercept += error

            hessian_ss += variance * score * score
            hessian_si += variance * score
            hessian_ii += variance

        gradient_slope = gradient_slope / n + LAMBDA * slope
        gradient_intercept /= n

        hessian_ss = hessian_ss / n + LAMBDA
        hessian_si /= n
        hessian_ii /= n

        determinant = (
            hessian_ss * hessian_ii
            - hessian_si * hessian_si
        )

        if determinant <= 1e-15:
            raise RuntimeError("Calibration Hessian is unstable")

        delta_slope = (
            hessian_ii * gradient_slope
            - hessian_si * gradient_intercept
        ) / determinant

        delta_intercept = (
            hessian_ss * gradient_intercept
            - hessian_si * gradient_slope
        ) / determinant

        # Backtracking line search.
        step_size = 1.0
        accepted = False

        for _ in range(40):
            candidate_slope = max(
                0.0,
                slope - step_size * delta_slope,
            )

            candidate_intercept = (
                intercept - step_size * delta_intercept
            )

            candidate_loss = objective(
                scores,
                labels,
                candidate_slope,
                candidate_intercept,
            )

            if candidate_loss < current_loss:
                accepted = True
                break

            step_size *= 0.5

        if not accepted:
            converged = True
            break

        change = max(
            abs(candidate_slope - slope),
            abs(candidate_intercept - intercept),
        )

        slope = candidate_slope
        intercept = candidate_intercept
        current_loss = candidate_loss

        if change < TOLERANCE:
            converged = True
            break

    print("\nCALIBRATOR FIT")
    print("-" * 45)
    print(f"Standardized score mean: {mean:.8f}")
    print(f"Standardized score scale: {scale:.8f}")
    print(f"Fitted slope: {slope:.8f}")
    print(f"Fitted intercept: {intercept:.8f}")
    print(f"Iterations: {iteration + 1}")
    print(f"Converged: {converged}")
    print(f"Final objective: {current_loss:.8f}")

    return mean, scale, slope, intercept


def apply_calibrator(probabilities, parameters):
    mean, scale, slope, intercept = parameters

    calibrated = []

    for p in probabilities:
        score = (logit(p) - mean) / scale
        calibrated.append(
            sigmoid(slope * score + intercept)
        )

    return calibrated


def save_predictions(path, actual, probabilities):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "actual_label",
            "predicted_probability_anomaly",
            "predicted_label",
        ])

        for label, probability in zip(actual, probabilities):
            writer.writerow([
                "Anomaly" if label else "Normal",
                probability,
                "Anomaly" if probability >= 0.5 else "Normal",
            ])


def equal_frequency_bins(actual, probabilities):
    pairs = sorted(
        zip(probabilities, actual),
        key=lambda item: item[0],
    )

    bins = []

    for i in range(N_BINS):
        start = i * len(pairs) // N_BINS
        end = (i + 1) * len(pairs) // N_BINS

        group = pairs[start:end]

        if not group:
            continue

        count = len(group)

        mean_predicted = sum(
            p for p, _ in group
        ) / count

        observed = sum(
            y for _, y in group
        ) / count

        gap = abs(mean_predicted - observed)

        bins.append({
            "bin": i + 1,
            "count": count,
            "mean_predicted_probability": mean_predicted,
            "observed_anomaly_rate": observed,
            "absolute_gap": gap,
        })

    return bins


def report_calibration(name, actual, probabilities):
    bins = equal_frequency_bins(actual, probabilities)

    total = len(actual)

    ece = sum(
        row["count"] / total * row["absolute_gap"]
        for row in bins
    )

    print(f"\n{name} EQUAL-FREQUENCY CALIBRATION")
    print("-" * 85)
    print(
        f"{'Bin':<8}"
        f"{'Count':>10}"
        f"{'Predicted':>20}"
        f"{'Observed':>20}"
        f"{'Gap':>15}"
    )

    for row in bins:
        print(
            f"{row['bin']:<8}"
            f"{row['count']:>10,}"
            f"{row['mean_predicted_probability']:>20.6f}"
            f"{row['observed_anomaly_rate']:>20.6f}"
            f"{row['absolute_gap']:>15.6f}"
        )

    print(f"\nECE: {ece:.6f}")

    return bins, ece


def main():
    print("Rebuilding Logistic Regression predictions...")

    (
        features,
        X_train, y_train,
        X_validation, y_validation,
        X_test, y_test,
    ) = logistic.load_dataset()

    n_features = len(features)

    means, scales = logistic.standardize_training_data(
        X_train,
        len(y_train),
        n_features,
    )

    weights, bias = logistic.train_logistic_regression(
        X_train,
        y_train,
        len(y_train),
        n_features,
        means,
        scales,
    )

    validation_probabilities = logistic.predict(
        X_validation,
        len(y_validation),
        n_features,
        means,
        scales,
        weights,
        bias,
    )

    test_probabilities = logistic.predict(
        X_test,
        len(y_test),
        n_features,
        means,
        scales,
        weights,
        bias,
    )

    validation_actual = list(y_validation)
    test_actual = list(y_test)

    print("\nFitting calibrator on validation data only...")

    parameters = fit_platt_scaling(
        validation_probabilities,
        validation_actual,
    )

    calibrated_validation = apply_calibrator(
        validation_probabilities,
        parameters,
    )

    calibrated_test = apply_calibrator(
        test_probabilities,
        parameters,
    )

    print("\nVALIDATION METRICS")

    validation_original = logistic.calculate_metrics(
        validation_actual,
        validation_probabilities,
    )

    validation_calibrated = logistic.calculate_metrics(
        validation_actual,
        calibrated_validation,
    )

    print("Original:", validation_original)
    print("Calibrated:", validation_calibrated)

    print("\nTEST METRICS")

    test_original = logistic.calculate_metrics(
        test_actual,
        test_probabilities,
    )

    test_calibrated = logistic.calculate_metrics(
        test_actual,
        calibrated_test,
    )

    print("Original:", test_original)
    print("Calibrated:", test_calibrated)

    original_bins, original_ece = report_calibration(
        "ORIGINAL TEST",
        test_actual,
        test_probabilities,
    )

    calibrated_bins, calibrated_ece = report_calibration(
        "CALIBRATED TEST",
        test_actual,
        calibrated_test,
    )

    os.makedirs("reports", exist_ok=True)

    results = []

    for split, original, calibrated in [
        ("validation", validation_original, validation_calibrated),
        ("test", test_original, test_calibrated),
    ]:
        for method, metrics in [
            ("original", original),
            ("calibrated", calibrated),
        ]:
            results.append({
                "split": split,
                "method": method,
                **metrics,
            })

    with open(RESULT_OUTPUT, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    with open(BIN_OUTPUT, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "bin",
                "count",
                "mean_predicted_probability",
                "observed_anomaly_rate",
                "absolute_gap",
            ],
        )

        writer.writeheader()

        for method, rows in [
            ("original", original_bins),
            ("calibrated", calibrated_bins),
        ]:
            for row in rows:
                writer.writerow({
                    "method": method,
                    **row,
                })

    save_predictions(
        CALIBRATED_TEST_OUTPUT,
        test_actual,
        calibrated_test,
    )

    print("\nFINAL ECE COMPARISON")
    print(f"Original:   {original_ece:.6f}")
    print(f"Calibrated: {calibrated_ece:.6f}")

    print("\nSaved:")
    print(RESULT_OUTPUT)
    print(BIN_OUTPUT)
    print(CALIBRATED_TEST_OUTPUT)


if __name__ == "__main__":
    main()
