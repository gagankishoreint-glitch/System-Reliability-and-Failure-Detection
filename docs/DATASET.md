# Research Methodology

## 1. Research Question

Can we estimate the probability of a system trace being anomalous from its observed event patterns, and how reliably can those probabilities be interpreted?

The investigation uses HDFS block-level traces from the LogHub HDFS_v1 dataset.

The task is binary classification of observed block traces:

- Normal
- Anomaly

This project does not claim to predict future failures.

## 2. Research Pipeline

The methodology consists of the following stages:

1. Raw log ingestion.
2. Log parsing and block-reference extraction.
3. Event classification and aggregation.
4. Block-level feature construction.
5. Dataset validation.
6. Train, calibration and evaluation partition construction.
7. Logistic regression training.
8. Threshold selection.
9. Model artifact export.
10. Independent inference and API validation.

## 3. Log Parsing

Raw records are read from:

`data/raw/HDFS.log`

The parser extracts the common log envelope:

`DATE TIME PID SEVERITY COMPONENT: MESSAGE`

The message is then inspected for block identifiers and recognized event patterns.

The parser is implemented in:

`src/ingestion/hdfs_log_parser.py`

The parser is responsible for converting raw log records into structured event information.

Records without a recognized block identifier are not treated as block-level events.

Repeated references to the same block within a single record are deduplicated during event extraction.

## 4. Event Classification and Feature Construction

The next stage converts parsed records into block-level event representations.

The feature extraction implementation is:

`src/features/block_feature_extractor.py`

Each block is represented using event counts.

The final initial model uses 26 event-count features.

The unclassified event category is excluded from the initial model.

The resulting processed dataset is:

`data/processed/hdfs_block_dataset.csv`

It contains 575,061 block-level records.

The modelling unit is therefore one HDFS block, rather than one raw log line.

## 5. Dataset Partitioning

The final evaluation uses a deterministic block-level holdout strategy.

The split manifest is:

`reports/block_level_holdout_manifest.csv`

Block identifiers are assigned using a stable hash-based procedure with label stratification.

The partitions are:

| Partition | Total blocks | Normal | Anomaly |
|---|---:|---:|---:|
| Training | 402,542 | 390,756 | 11,786 |
| Calibration | 86,259 | 83,733 | 2,526 |
| Evaluation | 86,260 | 83,734 | 2,526 |
| **Total** | **575,061** | **558,223** | **16,838** |

The anomaly prevalence is approximately 2.93% in each partition.

The partitions contain different block identifiers.

Event signatures are allowed to overlap between partitions. In fact, 65 of the 92 observed signatures overlap across partitions.

This design evaluates generalization to new blocks whose event patterns may already occur in training.

It does not establish generalization to entirely unseen event signatures or independent HDFS clusters.

## 6. Model Selection

The final selected model is logistic regression using the 26 event-count features.

The implementation and experiment configuration are documented in:

- `src/experiments/run_block_level_evaluation.py`
- `src/experiments/export_inference_model.py`

The recorded training configuration is:

| Parameter | Value |
|---|---:|
| Algorithm | Logistic regression |
| Input features | 26 |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Epochs | 12 |
| Batch size | 4,096 |
| L2 regularization | 0.001 |
| Random seed | 42 |

Feature standardization uses means and scales calculated from the training partition only.

The model is trained on the training partition.

## 7. Calibration and Threshold Selection

Calibration and threshold selection are treated as separate concerns.

### Probability calibration

Platt scaling was investigated using the calibration partition.

The experiment showed that calibration did not improve the final evaluation Brier score, log loss or expected calibration error.

Consequently, the selected inference artifact uses the raw logistic regression probabilities without Platt calibration.

### Classification threshold

The classification threshold is selected using the calibration partition by maximizing F1.

The selected threshold is:

`0.2244212418383229`

The threshold is then frozen before evaluation.

A predicted probability greater than or equal to the threshold produces an Anomaly classification.

A lower probability produces a Normal classification.

The threshold is an operating decision, not an intrinsic property of the probability model. Different operational costs for false positives and false negatives may justify a different threshold.

## 8. Evaluation Metrics

The evaluation partition is used to calculate the following metrics:

- Precision
- Recall
- F1 score
- Brier score
- Log loss
- Average Precision

The confusion matrix is also reported.

Average Precision uses a tie-corrected calculation that groups equal prediction scores and computes their expected contribution rather than relying on arbitrary row ordering.

The implementation is:

`tie_corrected_average_precision()` in `src/experiments/run_block_level_evaluation.py`.

## 9. Final Evaluation Results

The selected raw logistic regression model produced the following results on the evaluation partition:

| Metric | Result |
|---|---:|
| True positives | 1,810 |
| False positives | 75 |
| True negatives | 83,659 |
| False negatives | 716 |
| Precision | 0.960212 |
| Recall | 0.716548 |
| F1 | 0.820676 |
| Brier score | 0.00939181 |
| Log loss | 0.05006569 |
| Average Precision | 0.74135432 |

The evaluation contains 86,260 blocks.

The results indicate strong precision with lower recall. This means that the model identifies a substantial proportion of predicted anomalies correctly, while still missing some blocks labelled anomalous.

## 10. Inference Artifact

The exported model is:

`models/artifacts/hdfs_logistic_v1.json`

The artifact contains:

- Model identity and version.
- Feature names and ordering.
- Training means and scales.
- Logistic regression weights.
- Intercept.
- Classification threshold.
- Probability calibration configuration.

The standalone inference implementation is:

`src/models/inference.py`

It validates input feature names, dimensions, numeric values and model artifact parameters before generating predictions.

The exported artifact is trained using the training partition only.

## 11. API Validation

The application exposes inference through FastAPI.

Implementation:

`src/api/main.py`

The API supports:

- Health checks.
- Model information.
- Single-block prediction.
- Batch prediction.
- Raw HDFS log upload and streaming block predictions.

The complete raw HDFS log was submitted through the API.

The resulting stream contained 575,061 block predictions and a completed processing summary.

The independent validation script is:

`scripts/evaluate_api_predictions.py`

It compares API predictions against the research evaluation predictions and verifies that the evaluation partition is fully represented.

Validation results:

- 86,260 evaluation blocks checked.
- Zero probability mismatches.
- Zero classification mismatches.
- Maximum absolute probability difference: approximately 4.97 × 10⁻¹³.
- Average Precision: 0.7413543185.

## 12. Interpretation

The model estimates the probability that an observed HDFS block trace belongs to the anomalous class under the dataset's labelling scheme.

The model does not establish:

- The probability of a future system failure.
- The causal reason for an anomalous event.
- Generalization to arbitrary HDFS clusters.
- Generalization to unseen event signatures.
- Production reliability under arbitrary traffic, concurrency or infrastructure conditions.

The results should be interpreted as an empirical evaluation of block-level anomaly classification on the specified dataset and split protocol.
