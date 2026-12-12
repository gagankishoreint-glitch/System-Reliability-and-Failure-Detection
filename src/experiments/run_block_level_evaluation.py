
import csv
import math
import random
import hashlib
from pathlib import Path

import numpy as np


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

DATASET = Path("data/processed/hdfs_block_dataset.csv")
MANIFEST = Path("reports/block_level_holdout_manifest.csv")

PREDICTIONS_OUTPUT = Path(
    "reports/block_level_evaluation_predictions.csv"
)
METRICS_OUTPUT = Path(
    "reports/block_level_evaluation_metrics.csv"
)
CALIBRATION_OUTPUT = Path(
    "reports/block_level_calibration_parameters.csv"
)

SEED = 42

LEARNING_RATE = 0.01
EPOCHS = 12
BATCH_SIZE = 4096
L2 = 0.001

PLATT_L2 = 0.01
PLATT_MAX_ITERATIONS = 100
CALIBRATION_BINS = 10

EXCLUDED_FEATURES = {
    "event_unclassified",
    "event_other_event",
}

LABEL_TO_INT = {
    "Normal": 0,
    "Anomaly": 1,
}


# ---------------------------------------------------------
# NUMERICAL UTILITIES
# ---------------------------------------------------------

def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    result = np.empty_like(z)

    positive = z >= 0

    result[positive] = (
        1.0 / (1.0 + np.exp(-z[positive]))
    )

    exp_z = np.exp(z[~positive])
    result[~positive] = exp_z / (1.0 + exp_z)

    return result


def logit(probabilities):
    probabilities = np.clip(
        probabilities,
        1e-12,
        1.0 - 1e-12,
    )

    return np.log(
        probabilities / (1.0 - probabilities)
    )


def stable_signature_hash(row, feature_columns):
    signature = tuple(
        1 if float(row[column]) > 0 else 0
        for column in feature_columns
    )

    return hashlib.blake2b(
        repr(signature).encode("utf-8"),
        digest_size=16,
    ).hexdigest()


# ---------------------------------------------------------
# DATA LOADING AND VALIDATION
# ---------------------------------------------------------

def load_manifest():
    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    manifest = {}

    with MANIFEST.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "block_id",
            "actual_label",
            "signature_hash",
            "partition",
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "Manifest does not have the expected columns."
            )

        for row in reader:
            block_id = row["block_id"]

            if block_id in manifest:
                raise ValueError(
                    f"Duplicate manifest ID: {block_id}"
                )

            partition = row["partition"]

            if partition not in {
                "train",
                "calibration",
                "evaluation",
            }:
                raise ValueError(
                    f"Invalid partition: {partition}"
                )

            label = row["actual_label"]

            if label not in LABEL_TO_INT:
                raise ValueError(
                    f"Invalid manifest label: {label}"
                )

            manifest[block_id] = (
                partition,
                label,
                row["signature_hash"],
            )

    return manifest


def load_dataset(manifest):
    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    with DATASET.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Dataset has no header.")

        required = {"block_id", "label"}

        if not required.issubset(reader.fieldnames):
            raise ValueError(
                "Dataset is missing block_id or label."
            )

        feature_columns = [
            column
            for column in reader.fieldnames
            if column.startswith("event_")
            and column not in EXCLUDED_FEATURES
        ]

        if len(feature_columns) != 26:
            raise ValueError(
                f"Expected 26 features, found {len(feature_columns)}"
            )

        partition_sizes = {
            name: sum(
                1
                for partition, _, _ in manifest.values()
                if partition == name
            )
            for name in (
                "train",
                "calibration",
                "evaluation",
            )
        }

        arrays = {}

        for partition, size in partition_sizes.items():
            arrays[partition] = {
                "X": np.empty(
                    (size, len(feature_columns)),
                    dtype=np.float64,
                ),
                "y": np.empty(size, dtype=np.int8),
            }

        ids = {
            "evaluation": [],
        }

        signatures = {
            "evaluation": [],
        }

        positions = {
            name: 0
            for name in partition_sizes
        }

        seen_ids = set()

        for row in reader:
            block_id = row["block_id"]

            if block_id in seen_ids:
                raise ValueError(
                    f"Duplicate dataset ID: {block_id}"
                )

            seen_ids.add(block_id)

            if block_id not in manifest:
                raise ValueError(
                    f"Dataset ID missing from manifest: {block_id}"
                )

            partition, expected_label, expected_hash = (
                manifest[block_id]
            )

            label = row["label"]

            if label != expected_label:
                raise ValueError(
                    f"Label mismatch for block {block_id}"
                )

            actual_hash = stable_signature_hash(
                row,
                feature_columns,
            )

            if actual_hash != expected_hash:
                raise ValueError(
                    f"Signature mismatch for block {block_id}"
                )

            try:
                features = [
                    float(row[column])
                    for column in feature_columns
                ]
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid feature value for {block_id}"
                ) from error

            if not all(math.isfinite(x) for x in features):
                raise ValueError(
                    f"Non-finite feature value for {block_id}"
                )

            if any(x < 0 for x in features):
                raise ValueError(
                    f"Negative event count for {block_id}"
                )

            index = positions[partition]

            arrays[partition]["X"][index] = features
            arrays[partition]["y"][index] = (
                LABEL_TO_INT[label]
            )

            positions[partition] += 1

            if partition == "evaluation":
                ids["evaluation"].append(block_id)
                signatures["evaluation"].append(actual_hash)

        if seen_ids != set(manifest):
            missing = len(set(manifest) - seen_ids)

            raise ValueError(
                f"{missing} manifest IDs were absent from dataset."
            )

    print("--- DATA VALIDATION ---")
    print(f"Dataset rows: {len(seen_ids):,}")
    print(f"Features: {len(feature_columns)}")

    for partition in (
        "train",
        "calibration",
        "evaluation",
    ):
        X = arrays[partition]["X"]
        y = arrays[partition]["y"]

        print(
            f"{partition}: {len(y):,} rows, "
            f"{int(np.sum(y)):,} anomalies"
        )

    print("Manifest ID match: PASS")
    print("Label consistency: PASS")
    print("Signature consistency: PASS")
    print("Feature validation: PASS")

    return arrays, ids, signatures, feature_columns


# ---------------------------------------------------------
# LOGISTIC REGRESSION
# ---------------------------------------------------------

def train_logistic_regression(X, y):
    """
    Logistic regression trained with mini-batch Adam.

    Standardization parameters are estimated exclusively
    from the training partition.
    """

    means = X.mean(axis=0)
    scales = X.std(axis=0)

    scales[scales == 0] = 1.0

    X_scaled = (X - means) / scales

    positive_count = int(np.sum(y))
    negative_count = len(y) - positive_count

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "Training requires both classes."
        )

    weights = np.zeros(
        X.shape[1],
        dtype=np.float64,
    )

    bias = math.log(
        positive_count / negative_count
    )

    m_weights = np.zeros_like(weights)
    v_weights = np.zeros_like(weights)

    m_bias = 0.0
    v_bias = 0.0

    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    rng = random.Random(SEED)
    indices = list(range(len(y)))

    step = 0

    for epoch in range(EPOCHS):
        rng.shuffle(indices)

        for start in range(0, len(indices), BATCH_SIZE):
            batch_indices = indices[
                start:start + BATCH_SIZE
            ]

            xb = X_scaled[batch_indices]
            yb = y[batch_indices].astype(np.float64)

            probabilities = sigmoid(
                xb @ weights + bias
            )

            error = probabilities - yb

            grad_weights = (
                xb.T @ error / len(batch_indices)
            ) + L2 * weights

            grad_bias = np.mean(error)

            step += 1

            m_weights = (
                beta1 * m_weights
                + (1.0 - beta1) * grad_weights
            )

            v_weights = (
                beta2 * v_weights
                + (1.0 - beta2) * grad_weights ** 2
            )

            m_bias = (
                beta1 * m_bias
                + (1.0 - beta1) * grad_bias
            )

            v_bias = (
                beta2 * v_bias
                + (1.0 - beta2) * grad_bias ** 2
            )

            corrected_m = (
                m_weights / (1.0 - beta1 ** step)
            )

            corrected_v = (
                v_weights / (1.0 - beta2 ** step)
            )

            corrected_m_bias = (
                m_bias / (1.0 - beta1 ** step)
            )

            corrected_v_bias = (
                v_bias / (1.0 - beta2 ** step)
            )

            weights -= (
                LEARNING_RATE
                * corrected_m
                / (np.sqrt(corrected_v) + epsilon)
            )

            bias -= (
                LEARNING_RATE
                * corrected_m_bias
                / (np.sqrt(corrected_v_bias) + epsilon)
            )

        train_probabilities = sigmoid(
            X_scaled @ weights + bias
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"completed"
        )

    return {
        "weights": weights,
        "bias": bias,
        "means": means,
        "scales": scales,
    }


def predict_logistic(model, X):
    X_scaled = (
        X - model["means"]
    ) / model["scales"]

    return sigmoid(
        X_scaled @ model["weights"] + model["bias"]
    )


# ---------------------------------------------------------
# PLATT CALIBRATION
# ---------------------------------------------------------

def platt_objective(a, b, z, y):
    probabilities = sigmoid(a * z + b)

    probabilities = np.clip(
        probabilities,
        1e-12,
        1.0 - 1e-12,
    )

    loss = -np.mean(
        y * np.log(probabilities)
        + (1.0 - y) * np.log(1.0 - probabilities)
    )

    return loss + 0.5 * PLATT_L2 * a ** 2


def fit_platt_scaling(raw_probabilities, y):
    """
    Fit a non-negative Platt slope using calibration data only.

    The raw logits are standardized using calibration-set
    statistics. L2 regularization applies to the slope.
    """

    raw_logits = logit(raw_probabilities)

    mean = float(np.mean(raw_logits))
    scale = float(np.std(raw_logits))

    if not math.isfinite(scale) or scale < 1e-12:
        raise ValueError(
            "Calibration logits have insufficient variation."
        )

    z = (raw_logits - mean) / scale
    y = y.astype(np.float64)

    prevalence = float(np.mean(y))

    a = 1.0
    b = math.log(
        prevalence / (1.0 - prevalence)
    )

    converged = False
    iterations = 0

    for iteration in range(PLATT_MAX_ITERATIONS):
        iterations = iteration + 1

        p = sigmoid(a * z + b)
        error = p - y
        variance = p * (1.0 - p)

        grad_a = (
            np.mean(error * z)
            + PLATT_L2 * a
        )

        grad_b = np.mean(error)

        h_aa = (
            np.mean(variance * z * z)
            + PLATT_L2
        )

        h_ab = np.mean(variance * z)
        h_bb = np.mean(variance)

        hessian = np.array([
            [h_aa, h_ab],
            [h_ab, h_bb + 1e-10],
        ])

        gradient = np.array([
            grad_a,
            grad_b,
        ])

        try:
            direction = np.linalg.solve(
                hessian,
                gradient,
            )
        except np.linalg.LinAlgError:
            raise RuntimeError(
                "Platt calibration Hessian is singular."
            )

        current_loss = platt_objective(
            a,
            b,
            z,
            y,
        )

        step_size = 1.0
        accepted = False

        for _ in range(40):
            candidate_a = max(
                0.0,
                a - step_size * direction[0],
            )

            candidate_b = (
                b - step_size * direction[1]
            )

            candidate_loss = platt_objective(
                candidate_a,
                candidate_b,
                z,
                y,
            )

            if (
                math.isfinite(candidate_loss)
                and candidate_loss <= current_loss
            ):
                accepted = True
                break

            step_size *= 0.5

        if not accepted:
            if np.linalg.norm(gradient) < 1e-7:
                converged = True
                break

            raise RuntimeError(
                "Platt calibration line search failed."
            )

        change = max(
            abs(candidate_a - a),
            abs(candidate_b - b),
        )

        a = candidate_a
        b = candidate_b

        if change < 1e-9:
            converged = True
            break

    if not converged:
        final_p = sigmoid(a * z + b)

        final_gradient = np.array([
            np.mean((final_p - y) * z) + PLATT_L2 * a,
            np.mean(final_p - y),
        ])

        converged = (
            np.linalg.norm(final_gradient) < 1e-6
        )

    if not converged:
        raise RuntimeError(
            "Platt calibration did not converge."
        )

    return {
        "slope": float(a),
        "intercept": float(b),
        "logit_mean": mean,
        "logit_scale": scale,
        "iterations": iterations,
        "converged": converged,
    }


def apply_platt_scaling(raw_probabilities, parameters):
    raw_logits = logit(raw_probabilities)

    z = (
        raw_logits - parameters["logit_mean"]
    ) / parameters["logit_scale"]

    return sigmoid(
        parameters["slope"] * z
        + parameters["intercept"]
    )


# ---------------------------------------------------------
# EVALUATION METRICS
# ---------------------------------------------------------

def classification_metrics(y, probabilities, threshold=0.5):
    predictions = (
        probabilities >= threshold
    ).astype(np.int8)

    tp = int(np.sum((y == 1) & (predictions == 1)))
    fp = int(np.sum((y == 0) & (predictions == 1)))
    tn = int(np.sum((y == 0) & (predictions == 0)))
    fn = int(np.sum((y == 1) & (predictions == 0)))

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    clipped = np.clip(
        probabilities,
        1e-15,
        1.0 - 1e-15,
    )

    brier = float(
        np.mean((probabilities - y) ** 2)
    )

    log_loss = float(
        -np.mean(
            y * np.log(clipped)
            + (1 - y) * np.log(1 - clipped)
        )
    )

    return {
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier_score": brier,
        "log_loss": log_loss,
    }


def tie_corrected_average_precision(y, scores):
    """
    Average precision with expected contribution within tied
    score groups, rather than arbitrary row ordering.
    """

    order = np.argsort(-scores, kind="mergesort")

    sorted_scores = scores[order]
    sorted_y = y[order]

    total_positive = int(np.sum(y))

    if total_positive == 0:
        return 0.0

    cumulative_tp = 0
    cumulative_count = 0
    average_precision = 0.0

    start = 0

    while start < len(sorted_scores):
        end = start + 1

        while (
            end < len(sorted_scores)
            and sorted_scores[end] == sorted_scores[start]
        ):
            end += 1

        group_size = end - start
        group_positive = int(
            np.sum(sorted_y[start:end])
        )

        if group_positive:
            # Expected precision for a positive item at
            # each position within this tied group.
            ranks = np.arange(
                1,
                group_size + 1,
                dtype=np.float64,
            )

            expected_previous_positives = (
                (ranks - 1)
                * max(group_positive - 1, 0)
                / max(group_size - 1, 1)
            )

            expected_precision = (
                cumulative_tp
                + 1
                + expected_previous_positives
            ) / (
                cumulative_count + ranks
            )

            group_contribution = (
                group_positive
                / group_size
                * np.sum(expected_precision)
            )

            average_precision += (
                group_contribution / total_positive
            )

        cumulative_tp += group_positive
        cumulative_count += group_size
        start = end

    return float(average_precision)


def calibration_bins(y, probabilities, number_of_bins=10):
    order = np.argsort(
        probabilities,
        kind="mergesort",
    )

    groups = np.array_split(
        order,
        number_of_bins,
    )

    rows = []

    for index, group in enumerate(groups):
        if len(group) == 0:
            continue

        mean_probability = float(
            np.mean(probabilities[group])
        )

        observed_rate = float(
            np.mean(y[group])
        )

        rows.append({
            "bin": index + 1,
            "count": len(group),
            "mean_predicted_probability": mean_probability,
            "observed_anomaly_rate": observed_rate,
            "absolute_gap": abs(
                mean_probability - observed_rate
            ),
        })

    ece = sum(
        row["count"] / len(y) * row["absolute_gap"]
        for row in rows
    )

    return rows, float(ece)


# ---------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------

def write_predictions(
    ids,
    signatures,
    y,
    raw_probabilities,
    calibrated_probabilities,
):
    PREDICTIONS_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with PREDICTIONS_OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "block_id",
            "actual_label",
            "signature_hash",
            "raw_probability",
            "calibrated_probability",
        ])

        for index in range(len(y)):
            writer.writerow([
                ids[index],
                "Anomaly" if y[index] == 1 else "Normal",
                signatures[index],
                f"{raw_probabilities[index]:.12f}",
                f"{calibrated_probabilities[index]:.12f}",
            ])


def write_metrics(
    y,
    raw_probabilities,
    calibrated_probabilities,
):
    rows = []

    for model_name, probabilities in (
        ("logistic_raw", raw_probabilities),
        ("logistic_platt_calibrated", calibrated_probabilities),
    ):
        metrics = classification_metrics(
            y,
            probabilities,
        )

        metrics["average_precision"] = (
            tie_corrected_average_precision(
                y,
                probabilities,
            )
        )

        bins, ece = calibration_bins(
            y,
            probabilities,
            CALIBRATION_BINS,
        )

        metrics["equal_frequency_ECE"] = ece

        for metric, value in metrics.items():
            rows.append({
                "section": "overall",
                "model": model_name,
                "metric": metric,
                "value": value,
                "count": "",
                "mean_predicted_probability": "",
                "observed_anomaly_rate": "",
            })

        for bin_row in bins:
            rows.append({
                "section": "calibration_bin",
                "model": model_name,
                "metric": f"bin_{bin_row['bin']}",
                "value": bin_row["absolute_gap"],
                "count": bin_row["count"],
                "mean_predicted_probability": (
                    bin_row["mean_predicted_probability"]
                ),
                "observed_anomaly_rate": (
                    bin_row["observed_anomaly_rate"]
                ),
            })

    METRICS_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with METRICS_OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        fieldnames = [
            "section",
            "model",
            "metric",
            "value",
            "count",
            "mean_predicted_probability",
            "observed_anomaly_rate",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def write_calibration_parameters(parameters):
    CALIBRATION_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with CALIBRATION_OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(parameters.keys()),
        )

        writer.writeheader()
        writer.writerow(parameters)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("Loading and validating data...")

    manifest = load_manifest()

    arrays, ids, signatures, feature_columns = (
        load_dataset(manifest)
    )

    train = arrays["train"]
    calibration = arrays["calibration"]
    evaluation = arrays["evaluation"]

    if (
        np.sum(train["y"]) == 0
        or np.sum(train["y"]) == len(train["y"])
    ):
        raise ValueError(
            "Training partition does not contain both classes."
        )

    if (
        np.sum(calibration["y"]) == 0
        or np.sum(calibration["y"]) == len(calibration["y"])
    ):
        raise ValueError(
            "Calibration partition does not contain both classes."
        )

    if (
        np.sum(evaluation["y"]) == 0
        or np.sum(evaluation["y"]) == len(evaluation["y"])
    ):
        raise ValueError(
            "Evaluation partition does not contain both classes."
        )

    print("\n--- TRAINING LOGISTIC REGRESSION ---")

    model = train_logistic_regression(
        train["X"],
        train["y"],
    )

    print("\n--- CALIBRATION ---")

    calibration_raw = predict_logistic(
        model,
        calibration["X"],
    )

    parameters = fit_platt_scaling(
        calibration_raw,
        calibration["y"],
    )

    print("Platt calibration converged:", parameters["converged"])
    print("Iterations:", parameters["iterations"])
    print("Slope:", parameters["slope"])
    print("Intercept:", parameters["intercept"])
    print("Logit mean:", parameters["logit_mean"])
    print("Logit scale:", parameters["logit_scale"])

    print("\n--- FINAL EVALUATION ---")

    evaluation_raw = predict_logistic(
        model,
        evaluation["X"],
    )

    evaluation_calibrated = apply_platt_scaling(
        evaluation_raw,
        parameters,
    )

    raw_metrics = classification_metrics(
        evaluation["y"],
        evaluation_raw,
    )

    calibrated_metrics = classification_metrics(
        evaluation["y"],
        evaluation_calibrated,
    )

    raw_metrics["average_precision"] = (
        tie_corrected_average_precision(
            evaluation["y"],
            evaluation_raw,
        )
    )

    calibrated_metrics["average_precision"] = (
        tie_corrected_average_precision(
            evaluation["y"],
            evaluation_calibrated,
        )
    )

    _, raw_ece = calibration_bins(
        evaluation["y"],
        evaluation_raw,
    )

    _, calibrated_ece = calibration_bins(
        evaluation["y"],
        evaluation_calibrated,
    )

    raw_metrics["equal_frequency_ECE"] = raw_ece
    calibrated_metrics["equal_frequency_ECE"] = calibrated_ece

    print("\nRAW LOGISTIC REGRESSION")

    for metric, value in raw_metrics.items():
        print(f"{metric}: {value}")

    print("\nPLATT-CALIBRATED LOGISTIC REGRESSION")

    for metric, value in calibrated_metrics.items():
        print(f"{metric}: {value}")

    write_predictions(
        ids["evaluation"],
        signatures["evaluation"],
        evaluation["y"],
        evaluation_raw,
        evaluation_calibrated,
    )

    write_metrics(
        evaluation["y"],
        evaluation_raw,
        evaluation_calibrated,
    )

    write_calibration_parameters(parameters)

    print("\n--- OUTPUT FILES ---")
    print(PREDICTIONS_OUTPUT)
    print(METRICS_OUTPUT)
    print(CALIBRATION_OUTPUT)

    print("\nBLOCK-LEVEL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
