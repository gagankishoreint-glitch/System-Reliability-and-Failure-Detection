
import csv
import math
import os
import random
from array import array

DATASET = "data/processed/hdfs_block_dataset.csv"
VALIDATION = "reports/multinomial_grouped_validation_predictions.csv"
TEST = "reports/multinomial_grouped_test_predictions.csv"
OUTPUT = "reports/logistic_regression_grouped_results.csv"
PREDICTIONS = "reports/logistic_regression_grouped_test_predictions.csv"

ALPHA = 0.01
EPOCHS = 12
BATCH_SIZE = 4096
L2 = 0.001
SEED = 42
THRESHOLD = 0.5

EXCLUDED = {"event_unclassified"}


def load_ids(path):
    with open(path, newline="") as file:
        return {
            row["block_id"]
            for row in csv.DictReader(file)
        }


def sigmoid(value):
    if value >= 0:
        z = math.exp(-min(value, 700))
        return 1.0 / (1.0 + z)

    z = math.exp(max(value, -700))
    return z / (1.0 + z)


def average_precision(actual, probabilities):
    pairs = sorted(
        zip(probabilities, actual),
        reverse=True,
    )

    positives = sum(actual)
    if positives == 0:
        return 0.0

    tp = 0
    fp = 0
    previous_score = None
    previous_recall = 0.0
    result = 0.0

    for score, label in pairs:
        if previous_score is not None and score != previous_score:
            recall = tp / positives
            precision = tp / (tp + fp)
            result += (recall - previous_recall) * precision
            previous_recall = recall

        if label == 1:
            tp += 1
        else:
            fp += 1

        previous_score = score

    recall = tp / positives
    precision = tp / (tp + fp)
    result += (recall - previous_recall) * precision

    return result


def calculate_metrics(actual, probabilities):
    predictions = [
        1 if p >= THRESHOLD else 0
        for p in probabilities
    ]

    tp = sum(y == 1 and p == 1 for y, p in zip(actual, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(actual, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(actual, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(actual, predictions))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    brier = sum(
        (p - y) ** 2
        for y, p in zip(actual, probabilities)
    ) / len(actual)

    eps = 1e-15
    log_loss = -sum(
        y * math.log(max(p, eps))
        + (1 - y) * math.log(max(1 - p, eps))
        for y, p in zip(actual, probabilities)
    ) / len(actual)

    return {
        "blocks": len(actual),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier,
        "log_loss": log_loss,
        "average_precision": average_precision(actual, probabilities),
    }


def load_dataset():
    validation_ids = load_ids(VALIDATION)
    test_ids = load_ids(TEST)
    held_out_ids = validation_ids | test_ids

    X_train = array("d")
    y_train = bytearray()

    X_validation = array("d")
    y_validation = bytearray()

    X_test = array("d")
    y_test = bytearray()

    validation_ids_found = set()
    test_ids_found = set()

    with open(DATASET, newline="") as file:
        reader = csv.DictReader(file)

        features = [
            name for name in reader.fieldnames
            if name.startswith("event_")
            and name not in EXCLUDED
        ]

        for row in reader:
            block_id = row["block_id"]
            values = [float(row[name]) for name in features]
            label = 1 if row["label"] == "Anomaly" else 0

            if block_id in validation_ids:
                X_validation.extend(values)
                y_validation.append(label)
                validation_ids_found.add(block_id)

            elif block_id in test_ids:
                X_test.extend(values)
                y_test.append(label)
                test_ids_found.add(block_id)

            else:
                X_train.extend(values)
                y_train.append(label)

    if validation_ids_found != validation_ids:
        raise RuntimeError("Validation IDs do not match dataset")

    if test_ids_found != test_ids:
        raise RuntimeError("Test IDs do not match dataset")

    if len(y_train) != 434075:
        raise RuntimeError("Unexpected training size")

    if len(y_validation) != 76779:
        raise RuntimeError("Unexpected validation size")

    if len(y_test) != 64207:
        raise RuntimeError("Unexpected test size")

    return (
        features,
        X_train, y_train,
        X_validation, y_validation,
        X_test, y_test,
    )


def standardize_training_data(X, n_rows, n_features):
    means = []
    scales = []

    for j in range(n_features):
        total = sum(
            X[i * n_features + j]
            for i in range(n_rows)
        )
        mean = total / n_rows

        variance = sum(
            (X[i * n_features + j] - mean) ** 2
            for i in range(n_rows)
        ) / n_rows

        scale = math.sqrt(variance)
        if scale < 1e-12:
            scale = 1.0

        means.append(mean)
        scales.append(scale)

    return means, scales


def train_logistic_regression(X, y, n_rows, n_features, means, scales):
    # Initialize the intercept from the training class prevalence.
    positives = sum(y)
    negatives = n_rows - positives
    bias = math.log(positives / negatives)

    weights = [0.0] * n_features

    # Adam optimizer state.
    first_moment = [0.0] * (n_features + 1)
    second_moment = [0.0] * (n_features + 1)

    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8
    step = 0

    rng = random.Random(SEED)
    indices = list(range(n_rows))

    print("\nTraining logistic regression...")

    for epoch in range(EPOCHS):
        rng.shuffle(indices)

        for start in range(0, n_rows, BATCH_SIZE):
            batch = indices[start:start + BATCH_SIZE]
            batch_size = len(batch)

            grad_w = [0.0] * n_features
            grad_b = 0.0

            for i in batch:
                offset = i * n_features

                score = bias
                for j in range(n_features):
                    value = (
                        X[offset + j] - means[j]
                    ) / scales[j]
                    score += weights[j] * value

                probability = sigmoid(score)
                error = probability - y[i]

                grad_b += error

                for j in range(n_features):
                    value = (
                        X[offset + j] - means[j]
                    ) / scales[j]
                    grad_w[j] += error * value

            grad_b /= batch_size

            for j in range(n_features):
                grad_w[j] = (
                    grad_w[j] / batch_size
                    + L2 * weights[j]
                )

            step += 1

            gradients = grad_w + [grad_b]

            for j, gradient in enumerate(gradients):
                first_moment[j] = (
                    beta1 * first_moment[j]
                    + (1 - beta1) * gradient
                )

                second_moment[j] = (
                    beta2 * second_moment[j]
                    + (1 - beta2) * gradient * gradient
                )

                m_hat = first_moment[j] / (1 - beta1 ** step)
                v_hat = second_moment[j] / (1 - beta2 ** step)

                update = ALPHA * m_hat / (math.sqrt(v_hat) + epsilon)

                if j == n_features:
                    bias -= update
                else:
                    weights[j] -= update

        print(f"Epoch {epoch + 1}/{EPOCHS} complete")

    return weights, bias


def predict(X, n_rows, n_features, means, scales, weights, bias):
    probabilities = []

    for i in range(n_rows):
        offset = i * n_features
        score = bias

        for j in range(n_features):
            value = (X[offset + j] - means[j]) / scales[j]
            score += weights[j] * value

        probabilities.append(sigmoid(score))

    return probabilities


def report(name, actual, probabilities):
    metrics = calculate_metrics(actual, probabilities)

    print(f"\n{name}")
    print("-" * 55)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:20s}: {value:.6f}")
        else:
            print(f"{key:20s}: {value}")

    return metrics


def main():
    (
        features,
        X_train, y_train,
        X_validation, y_validation,
        X_test, y_test,
    ) = load_dataset()

    n_features = len(features)

    print(f"Training blocks: {len(y_train):,}")
    print(f"Validation blocks: {len(y_validation):,}")
    print(f"Test blocks: {len(y_test):,}")
    print(f"Features: {n_features}")

    means, scales = standardize_training_data(
        X_train,
        len(y_train),
        n_features,
    )

    weights, bias = train_logistic_regression(
        X_train,
        y_train,
        len(y_train),
        n_features,
        means,
        scales,
    )

    validation_probabilities = predict(
        X_validation,
        len(y_validation),
        n_features,
        means,
        scales,
        weights,
        bias,
    )

    test_probabilities = predict(
        X_test,
        len(y_test),
        n_features,
        means,
        scales,
        weights,
        bias,
    )

    validation_metrics = report(
        "VALIDATION",
        y_validation,
        validation_probabilities,
    )

    test_metrics = report(
        "TEST",
        y_test,
        test_probabilities,
    )

    os.makedirs("reports", exist_ok=True)

    with open(OUTPUT, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["split", "features"] + list(test_metrics.keys()),
        )
        writer.writeheader()

        writer.writerow({
            "split": "validation",
            "features": n_features,
            **validation_metrics,
        })

        writer.writerow({
            "split": "test",
            "features": n_features,
            **test_metrics,
        })

    with open(PREDICTIONS, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "actual_label",
            "predicted_probability_anomaly",
            "predicted_label",
        ])

        for actual, probability in zip(y_test, test_probabilities):
            writer.writerow([
                "Anomaly" if actual else "Normal",
                probability,
                "Anomaly" if probability >= THRESHOLD else "Normal",
            ])

    print("\nSaved:", OUTPUT)
    print("Saved:", PREDICTIONS)


if __name__ == "__main__":
    main()
