
import math


class MultinomialNaiveBayes:
    """
    Multinomial Naive Bayes classifier for non-negative integer features.

    Uses additive (Laplace) smoothing.
    """

    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be greater than zero")

        self.alpha = alpha
        self.classes = []
        self.class_log_prior = {}
        self.feature_log_prob = {}
        self.n_features = 0
        self.is_fitted = False

    def fit(self, X, y):
        if len(X) != len(y):
            raise ValueError("X and y must have equal lengths")

        if not X:
            raise ValueError("Training data cannot be empty")

        self.n_features = len(X[0])

        if self.n_features == 0:
            raise ValueError("At least one feature is required")

        class_counts = {}
        feature_counts = {}

        for row, label in zip(X, y):
            if len(row) != self.n_features:
                raise ValueError("Inconsistent feature dimensions")

            if label not in class_counts:
                class_counts[label] = 0
                feature_counts[label] = [0] * self.n_features

            class_counts[label] += 1

            for j, value in enumerate(row):
                if not isinstance(value, (int, float)):
                    raise ValueError("Features must be numeric")

                if value < 0 or not float(value).is_integer():
                    raise ValueError(
                        "Multinomial features must be "
                        "non-negative integers"
                    )

                feature_counts[label][j] += int(value)

        self.classes = sorted(class_counts)
        total_samples = len(y)

        for label in self.classes:
            self.class_log_prior[label] = math.log(
                class_counts[label] / total_samples
            )

            total_events = sum(feature_counts[label])

            denominator = (
                total_events + self.alpha * self.n_features
            )

            self.feature_log_prob[label] = [
                math.log(
                    (count + self.alpha) / denominator
                )
                for count in feature_counts[label]
            ]

        self.is_fitted = True
        return self

    def _joint_log_likelihood(self, row):
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        if len(row) != self.n_features:
            raise ValueError("Incorrect feature dimension")

        scores = {}

        for label in self.classes:
            score = self.class_log_prior[label]

            for value, log_probability in zip(
                row, self.feature_log_prob[label]
            ):
                if value < 0 or not float(value).is_integer():
                    raise ValueError(
                        "Multinomial features must be "
                        "non-negative integers"
                    )

                score += int(value) * log_probability

            scores[label] = score

        return scores

    def predict_proba(self, X):
        results = []

        for row in X:
            scores = self._joint_log_likelihood(row)

            max_score = max(scores.values())

            exponentials = {
                label: math.exp(score - max_score)
                for label, score in scores.items()
            }

            denominator = sum(exponentials.values())

            results.append({
                label: exponentials[label] / denominator
                for label in self.classes
            })

        return results

    def predict(self, X, threshold=0.5, positive_label="Anomaly"):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")

        probabilities = self.predict_proba(X)

        if positive_label not in self.classes:
            raise ValueError("Positive label is not present in model")

        return [
            positive_label
            if row[positive_label] >= threshold
            else next(
                label for label in self.classes
                if label != positive_label
            )
            for row in probabilities
        ]
