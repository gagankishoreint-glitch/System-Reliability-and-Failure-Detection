
import math


class BernoulliNaiveBayes:
    """
    Bernoulli Naive Bayes classifier for binary features.

    Uses independent Beta(alpha, beta) smoothing
    for each feature's class-conditional probability.
    """

    def __init__(self, alpha=1.0, beta=1.0):
        if alpha <= 0 or beta <= 0:
            raise ValueError("alpha and beta must be greater than zero")

        self.alpha = alpha
        self.beta = beta

        self.classes = []
        self.class_log_prior = {}
        self.feature_prob = {}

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
                if value not in (0, 1, False, True):
                    raise ValueError("Bernoulli features must be binary")

                feature_counts[label][j] += int(value)

        self.classes = sorted(class_counts)
        total_samples = len(y)

        for label in self.classes:
            self.class_log_prior[label] = math.log(
                class_counts[label] / total_samples
            )

            self.feature_prob[label] = [
                (count + self.alpha)
                / (class_counts[label] + self.alpha + self.beta)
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

            for value, probability in zip(
                row, self.feature_prob[label]
            ):
                if value not in (0, 1, False, True):
                    raise ValueError("Bernoulli features must be binary")

                value = int(value)

                if value == 1:
                    score += math.log(probability)
                else:
                    score += math.log1p(-probability)

            scores[label] = score

        return scores

    def predict_proba(self, X):
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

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

    def predict(
        self,
        X,
        threshold=0.5,
        positive_label="Anomaly",
    ):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")

        if positive_label not in self.classes:
            raise ValueError("Positive label is not present in model")

        probabilities = self.predict_proba(X)

        negative_labels = [
            label for label in self.classes
            if label != positive_label
        ]

        if len(negative_labels) != 1:
            raise ValueError("Exactly two classes are required")

        negative_label = negative_labels[0]

        return [
            positive_label
            if row[positive_label] >= threshold
            else negative_label
            for row in probabilities
        ]
