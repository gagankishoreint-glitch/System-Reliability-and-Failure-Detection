
# Experimental Results and Model Selection

## 1. Purpose

This document records the experiments conducted during the investigation of probabilistic anomaly classification using HDFS block-level traces.

It distinguishes between:

- Exploratory experiments conducted during model development.
- The final block-level holdout evaluation.
- Experiments that informed the final model configuration.

The primary research question is:

Can we estimate the probability of a system trace being anomalous from its observed event patterns, and how reliably can those probabilities be interpreted?

The final task is block-level classification, not prediction of future failures.

---

## 2. Experimental Overview

The project investigated several modelling and feature representation approaches.

| Experiment | Objective | Outcome |
|---|---|---|
| Logistic regression | Establish a probabilistic classification baseline | Selected for final inference |
| Bernoulli Naive Bayes | Investigate binary event-presence modelling | Exploratory comparison |
| Multinomial Naive Bayes | Investigate event-count modelling | Exploratory comparison |
| Binary vs count representation | Examine information loss from binarization | Count representation retained |
| Temporal feature ablation | Test whether aggregate timing features improve classification | No reliable improvement |
| Platt calibration | Evaluate probability calibration | Not retained |
| Threshold selection | Select an operating threshold using calibration data | 0.224421241838 |
| Block-level holdout evaluation | Evaluate generalization to new blocks | Primary reported evaluation |

The final selected inference model is logistic regression using 26 event-count features.

---

## 3. Logistic Regression Baseline

The logistic regression experiments investigated the relationship between block-level event counts and the probability of an anomalous label.

The model uses standardized event-count features.

The recorded training configuration is:

| Parameter | Value |
|---|---:|
| Algorithm | Logistic regression |
| Features | 26 |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Epochs | 12 |
| Batch size | 4,096 |
| L2 regularization | 0.001 |
| Random seed | 42 |

Feature means and scales are calculated using training data only.

### 3.1 Earlier grouped-split experiment

An earlier exploratory experiment used a grouped split based on binary event-presence signatures.

The original grouped test results were:

| Metric | Raw logistic regression |
|---|---:|
| Precision | 0.447217 |
| Recall | 0.553444 |
| F1 | 0.494692 |
| Brier score | 0.040745 |
| Log loss | 0.260995 |
| Average Precision | 0.475031 |

These results are historical exploratory results.

They must not be substituted for the final block-level holdout results.

The grouped test partition was examined during development and is not treated as an untouched final benchmark.

---

## 4. Feature Representation: Binary vs Count

An experiment compared two representations of the same event information:

- Binary representation: whether an event occurred.
- Count representation: how many times an event occurred.

The earlier grouped-split results were:

### Validation

| Representation | F1 | Brier score | Log loss | AP |
|---|---:|---:|---:|---:|
| Binary | 0.709256 | 0.040699 | 0.222481 | 0.558989 |
| Count | 0.709677 | 0.014902 | 0.096396 | 0.602861 |

### Earlier grouped test

| Representation | F1 | Brier score | Log loss | AP |
|---|---:|---:|---:|---:|
| Binary | 0.496912 | 0.060435 | 0.313003 | 0.418984 |
| Count | 0.494692 | 0.040745 | 0.260995 | 0.475031 |

The count representation produced better Brier score, log loss and Average Precision in these experiments.

Although the F1 values were similar, binary conversion discarded event-frequency information.

**Decision:** retain event counts for the final logistic regression model.

These representation results belong to the earlier grouped-split experiments, not the final block-level holdout.

---

## 5. Temporal Feature Ablation

An experiment evaluated whether adding aggregate timing features improved the count-based model.

The comparison was:

- Count baseline: 26 event-count features.
- Count plus temporal: count features with four additional aggregate timing features.

Earlier grouped-split results:

### Validation

| Model | F1 | Brier score | Log loss | AP |
|---|---:|---:|---:|---:|
| Count baseline | 0.709677 | 0.014902 | 0.096396 | 0.602861 |
| Count + temporal | 0.712766 | 0.014699 | 0.094612 | 0.587554 |

### Earlier grouped test

| Model | F1 | Brier score | Log loss | AP |
|---|---:|---:|---:|---:|
| Count baseline | 0.494692 | 0.040745 | 0.260995 | 0.475031 |
| Count + temporal | 0.494780 | 0.041872 | 0.282298 | 0.360838 |

The temporal features produced only a marginal F1 difference in the earlier test experiment, while Brier score, log loss and Average Precision worsened.

**Decision:** retain the count-only feature representation.

The experiment did not establish reliable incremental value from the temporal features.

---

## 6. Bernoulli Feature Grouping

A Bernoulli Naive Bayes experiment investigated whether reducing redundant binary event features would improve modelling.

The recorded configurations were:

- Baseline: 26 binary features.
- Reduced: 23 binary features.

Earlier grouped-split test results:

| Metric | Baseline 26 | Reduced 23 |
|---|---:|---:|
| Precision | 0.387403 | 0.038140 |
| Recall | 0.435866 | 0.840459 |
| F1 | 0.410209 | 0.072969 |
| Brier score | 0.148068 | 0.362202 |
| Log loss | 1.226293 | 1.199007 |
| Average Precision | 0.329346 | 0.328696 |

The reduced configuration produced a substantial increase in false positives and a very low precision.

Feature reduction did not provide a useful improvement in this experiment.

**Decision:** do not use the reduced Bernoulli representation for the final inference model.

These results are exploratory and use the earlier grouped-split protocol.

---

## 7. Probability Calibration

Platt scaling was investigated to determine whether transforming the logistic regression scores improved probability quality.

The calibration parameters were fitted using the calibration partition.

The final evaluation comparison was:

| Metric | Raw logistic | Platt calibrated |
|---|---:|---:|
| Precision at 0.5 | 0.958678 | 0.998028 |
| Recall at 0.5 | 0.688836 | 0.600950 |
| F1 at 0.5 | 0.801659 | 0.750185 |
| Brier score | 0.009392 | 0.010976 |
| Log loss | 0.050066 | 0.055885 |
| Average Precision | 0.741354 | 0.741354 |
| Equal-frequency ECE | 0.008198 | 0.015488 |

Platt calibration did not improve Brier score, log loss or equal-frequency expected calibration error on the final evaluation partition.

Average Precision remained unchanged because the monotonic calibration transformation preserved the ranking of the scores.

The calibrated model also had lower recall and F1 at the default 0.5 threshold.

**Decision:** retain raw logistic regression probabilities without Platt calibration.

The exported inference artifact therefore specifies no probability calibration.

---

## 8. Classification Threshold Selection

The default classification threshold of 0.5 was compared with a threshold selected on the calibration partition.

The selection objective was to maximize F1.

The selected threshold was:

`0.2244212418383229`

The threshold was selected using calibration data and frozen before final evaluation.

### 8.1 Calibration partition

At the selected threshold:

| Metric | Result |
|---|---:|
| Precision | 0.965843 |
| Recall | 0.727633 |
| F1 | 0.829984 |
| TP | 1,838 |
| FP | 65 |
| FN | 688 |

### 8.2 Final evaluation partition

| Metric | Threshold 0.5 | Selected threshold |
|---|---:|---:|
| Precision | 0.958678 | 0.960212 |
| Recall | 0.688836 | 0.716548 |
| F1 | 0.801659 | 0.820676 |
| TP | 1,740 | 1,810 |
| FP | 75 | 75 |
| FN | 786 | 716 |

The selected threshold increased recall and F1 without increasing the observed false-positive count on the evaluation partition.

Brier score and log loss are unaffected by the classification threshold because they evaluate probabilities rather than thresholded class predictions.

**Decision:** use the calibration-selected threshold of 0.2244212418383229.

This threshold is an operating point chosen for the F1 objective. A different operational cost structure could justify another threshold.

---

## 9. Final Block-Level Holdout Evaluation

The final evaluation uses the deterministic block-level split documented in:

`reports/block_level_holdout_manifest.csv`

The evaluation partition contains 86,260 blocks:

- 83,734 Normal
- 2,526 Anomaly

The selected raw logistic regression model was evaluated using the frozen calibration-selected threshold.

### 9.1 Confusion matrix

| | Predicted anomaly | Predicted normal |
|---|---:|---:|
| Actual anomaly | 1,810 | 716 |
| Actual normal | 75 | 83,659 |

### 9.2 Final metrics

| Metric | Result |
|---|---:|
| Precision | 0.960212 |
| Recall | 0.716548 |
| F1 | 0.820676 |
| Brier score | 0.00939181 |
| Log loss | 0.05006569 |
| Average Precision | 0.74135432 |

The model achieves high precision but does not identify every anomalous block.

The false-negative count remains important when interpreting the model's operational usefulness.

---

## 10. API Inference Validation

The exported inference artifact was used by the FastAPI application to process the raw HDFS log.

The API produced predictions for 575,061 blocks.

The independent validation script:

`scripts/evaluate_api_predictions.py`

compared API predictions against the reference research predictions on the 86,260-block evaluation partition.

Results:

| Validation check | Result |
|---|---:|
| Evaluation blocks | 86,260 |
| Probability mismatches | 0 |
| Classification mismatches | 0 |
| Maximum absolute probability difference | 4.9672 × 10⁻¹³ |
| Average Precision | 0.7413543185 |

The API validation uses the same tie-corrected Average Precision implementation as the research evaluation.

**Validation status: PASS**

This establishes prediction parity between the exported inference implementation and the research reference predictions for the evaluation partition.

It does not establish production reliability or generalization to independent clusters.

---

## 11. Selected Model Configuration

The final selected configuration is:

| Component | Selected configuration |
|---|---|
| Dataset | LogHub HDFS_v1 |
| Modelling unit | HDFS block |
| Feature representation | Event counts |
| Feature count | 26 |
| Model | Logistic regression |
| Probability calibration | None |
| Classification threshold | 0.2244212418383229 |
| Split protocol | Deterministic block-level holdout |
| Evaluation blocks | 86,260 |
| Inference artifact | `models/artifacts/hdfs_logistic_v1.json` |

---

## 12. Reproducibility and Interpretation Caveats

Several experiments were conducted during exploratory development, including experiments using an earlier grouped split.

The earlier grouped test results are not pristine final benchmark results because they were examined during model development.

The final block-level evaluation is the primary reported evaluation, but the full dataset and its event patterns were explored during development. It should therefore not be described as a completely untouched external benchmark.

The split permits event signatures to overlap between partitions. It evaluates new blocks with potentially familiar event patterns, not generalization to unseen signatures.

The labels are based on the dataset's manually assigned event-pattern labelling scheme.

The final results support claims about classification of observed HDFS block traces under this dataset and split protocol. They do not support claims about future failure prediction, causal diagnosis or universal system reliability.

