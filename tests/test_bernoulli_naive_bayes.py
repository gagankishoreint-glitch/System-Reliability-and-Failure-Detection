
from src.models.bernoulli_naive_bayes import BernoulliNaiveBayes


def main():
    X = [
        [0, 1],
        [0, 1],
        [0, 1],
        [1, 0],
        [1, 0],
        [1, 0],
    ]

    y = [
        "Normal", "Normal", "Normal",
        "Anomaly", "Anomaly", "Anomaly",
    ]

    model = BernoulliNaiveBayes(alpha=1, beta=1)
    model.fit(X, y)

    samples = [
        [0, 1],
        [1, 0],
        [1, 1],
        [0, 0],
    ]

    probabilities = model.predict_proba(samples)

    for sample, result in zip(samples, probabilities):
        print(f"\nFeatures: {sample}")
        print(f"Normal probability: {result['Normal']:.4f}")
        print(f"Anomaly probability: {result['Anomaly']:.4f}")

    print("\nPredictions:")
    print(model.predict(samples))


if __name__ == "__main__":
    main()
