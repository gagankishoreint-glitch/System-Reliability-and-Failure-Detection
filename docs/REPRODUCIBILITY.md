# Reproducibility Guide

## 1. Purpose

This document describes how to reproduce the block-level HDFS anomaly classification experiments, regenerate the model artifact, run the inference API, and validate API predictions.

The research investigates:

> Can we estimate the probability of a system trace being anomalous from its observed event patterns, and how reliably can those probabilities be interpreted?

The experiments use the LogHub HDFS_v1 dataset.

**Scope:** The model classifies observed HDFS block traces. It does not predict future failures or establish generalization to unseen HDFS clusters or unseen event signatures.

---

## 2. Environment

The recorded development environment is:

| Component | Version |
|---|---|
| Operating system | macOS |
| Python | 3.14.8 |
| NumPy | 2.5.5 |
| FastAPI | 0.168.0 |
| Uvicorn | 0.56.0 |
| Pydantic | 2.14.4 |
| Starlette | 1.10.0 |
| Requests | 2.34.2 |
| HTTPX | 0.29.0 |

The project uses a local Python virtual environment named `.venv`.

Activate it:

```bash
source .venv/bin/activate
```

Verify the interpreter:

```bash
python --version
```

Record the installed dependencies:

```bash
python -m pip freeze > requirements-lock.txt
```

To recreate the recorded dependency environment:

```bash
python -m pip install -r requirements-lock.txt
```

The lock file should be generated from the validated project environment before publishing the repository.

---

## 3. Dataset

### Source

LogHub HDFS_v1:

- Zenodo: https://zenodo.org/records/8196385
- LogHub repository: https://github.com/logpai/loghub

The raw input is:

```text
data/raw/HDFS.log
```

The dataset contains:

- 11,175,629 raw log records.
- Approximately 1.47 GiB of data.
- 203 HDFS nodes.
- Approximately 38.7 hours of recorded activity.
- 9 distinct HDFS components.

### Raw file integrity

The SHA-256 checksum of the recorded raw dataset is:

```text
0783096174d7832c618337f9609e06e04abd86ddd7089b3c12b407e63bfebc52
```

Verify the local file:

```bash
shasum -a 256 data/raw/HDFS.log
```

The calculated checksum should match the value above.

### Labels

The block-level labels are stored in:

```text
data/preprocessed/anomaly_label.csv
```

The dataset contains:

| Label | Blocks |
|---|---:|
| Normal | 558,223 |
| Anomaly | 16,838 |
| Total | 575,061 |

The labels are manually assigned using event-pattern rules. Consequently, model performance measures agreement with these dataset labels, not independently verified real-world failure probabilities.

---

## 4. Processing and feature representation

The processing architecture separates:

1. Raw log ingestion.
2. Log record parsing.
3. Event identification and block association.
4. Block-level event aggregation.
5. Feature extraction.
6. Model training and evaluation.

Relevant implementation files:

```text
src/ingestion/hdfs_log_parser.py
src/features/block_feature_extractor.py
```

The processed block-level dataset is:

```text
data/processed/hdfs_block_dataset.csv
```

It contains 575,061 blocks and 44 columns.

The final model uses 26 event-count features.

The following features are excluded:

```text
event_unclassified
event_other_event
```

The model uses event counts rather than binary event-presence indicators. This preserves information about event frequency.

**Preprocessing reproducibility limitation:** The parser and feature extractor do not currently expose standalone command-line entry points. Their exact raw-to-processed invocation sequence must be documented from their function interfaces before claiming that the entire pipeline can be reproduced using the commands in this guide.

---

## 5. Generate the block-level split

The split implementation is:

```text
src/experiments/build_block_level_split.py
```

Run:

```bash
python -m src.experiments.build_block_level_split
```

The script reads:

```text
data/processed/hdfs_block_dataset.csv
```

It generates:

```text
reports/block_level_holdout_manifest.csv
```

### Split methodology

The split uses:

- Stable BLAKE2b hashing.
- Seed: `hdfs-block-level-split-v1`.
- Stratification by class label.
- 70% training.
- 15% calibration.
- 15% evaluation.

The split is deterministic and independent of the original CSV row order.

### Expected partition sizes

| Partition | Total | Normal | Anomaly |
|---|---:|---:|---:|
| Training | 402,542 | 390,756 | 11,786 |
| Calibration | 86,259 | 83,733 | 2,526 |
| Evaluation | 86,260 | 83,734 | 2,526 |
| Total | 575,061 | 558,223 | 16,838 |

The manifest assigns every block exactly once.

Event signatures are allowed to occur in multiple partitions. This evaluates block-level generalization where some event patterns may already have appeared in training.

It does not measure generalization to unseen signatures.

---

## 6. Run block-level model evaluation

Implementation:

```text
src/experiments/run_block_level_evaluation.py
```

Run:

```bash
python -m src.experiments.run_block_level_evaluation
```

The script:

1. Loads and validates the split manifest.
2. Loads the training, calibration, and evaluation partitions.
3. Trains logistic regression using training data.
4. Fits Platt scaling using calibration data.
5. Evaluates raw and calibrated probabilities on the evaluation partition.
6. Calculates classification and probability metrics.
7. Writes evaluation predictions, metrics, and calibration parameters.

### Model configuration

| Parameter | Value |
|---|---:|
| Algorithm | Logistic regression |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Epochs | 12 |
| Batch size | 4096 |
| L2 regularization | 0.001 |
| Random seed | 42 |
| Input features | 26 |

### Expected output files

```text
reports/block_level_evaluation_predictions.csv
reports/block_level_evaluation_metrics.csv
reports/block_level_calibration_parameters.csv
```

### Recorded evaluation results

Raw logistic regression:

| Metric | Result |
|---|---:|
| Precision | 0.958678 |
| Recall | 0.688836 |
| F1 | 0.801659 |
| Brier score | 0.009392 |
| Log loss | 0.050066 |
| Average precision | 0.741354 |
| Equal-frequency ECE | 0.008198 |

Platt calibration did not improve the final evaluation's probability metrics. The uncalibrated logistic regression model was therefore retained for inference.

---

## 7. Select the classification threshold

Implementation:

```text
src/experiments/select_anomaly_threshold.py
```

Run:

```bash
python -m src.experiments.select_anomaly_threshold
```

The script:

1. Trains logistic regression on the training partition.
2. Estimates probabilities for the calibration partition.
3. Selects the threshold maximizing calibration F1.
4. Resolves ties using higher precision, followed by higher threshold.
5. Evaluates the frozen threshold on the evaluation partition.
6. Saves threshold comparison results and evaluation predictions.

The selected threshold is:

```text
0.2244212418383229
```

### Expected output files

```text
reports/threshold_selection_results.csv
reports/threshold_evaluation_predictions.csv
```

### Recorded evaluation at the selected threshold

| Metric | Result |
|---|---:|
| Precision | 0.960212 |
| Recall | 0.716548 |
| F1 | 0.820676 |
| TP | 1,810 |
| FP | 75 |
| TN | 83,659 |
| FN | 716 |

The threshold is selected using calibration labels and frozen before evaluation.

---

## 8. Export the inference model

Implementation:

```text
src/experiments/export_inference_model.py
```

Run:

```bash
python -m src.experiments.export_inference_model
```

The exporter:

1. Loads the split manifest.
2. Loads the dataset partitions.
3. Retrains logistic regression using the training partition.
4. Exports the feature order, scaling parameters, model weights, intercept, and decision threshold.
5. Validates parameter dimensions and scaling values.

The exported artifact is:

```text
models/artifacts/hdfs_logistic_v1.json
```

The artifact includes:

- Model name and version.
- Research context.
- Training configuration.
- Feature names and order.
- Training means and scaling values.
- Model weights and intercept.
- Decision threshold.
- Probability interpretation metadata.

The exported model uses raw logistic regression probabilities without Platt calibration.

**Important:** The exporter contains the selected threshold as a fixed constant. If the split, training configuration, or threshold changes, update and validate the exporter before regenerating the artifact.

---

## 9. Run the inference API

The API implementation is:

```text
src/api/main.py
```

Start the server from the project root:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

Available endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/model/info` | Model metadata |
| POST | `/predict` | Single block prediction |
| POST | `/predict/batch` | Batch predictions |
| POST | `/predict/log` | Raw HDFS log upload and streaming predictions |

The raw log endpoint accepts a streamed request body and returns newline-delimited JSON (NDJSON).

A successful completed upload ends with a summary record containing:

```json
{
  "type": "summary",
  "status": "completed"
}
```

Clients must verify that the final summary has `status` equal to `completed`. A processing error may be returned as an NDJSON error record after the HTTP response has started.

---

## 10. Run automated tests

Run the full test suite:

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

The recorded test suite result was:

```text
33 tests passed
```

The tests cover:

- Log parsing.
- Feature extraction.
- Inference validation.
- Model artifact loading.
- Prediction consistency.
- API health and metadata.
- Single and batch inference.
- Invalid input handling.
- Raw log upload.
- Temporary file cleanup.

---

## 11. Reproduce full raw-log API inference

With the API running in one terminal, execute the upload client from another terminal:

```bash
python scripts/upload_hdfs_log.py
```

The client reads:

```text
data/raw/HDFS.log
```

It writes:

```text
reports/api_predictions.ndjson
```

The recorded successful upload processed:

| Measurement | Result |
|---|---:|
| Raw records | 11,175,629 |
| Blocks processed | 575,061 |
| Bytes received | 1,577,982,906 |
| Anomaly predictions | 12,782 |
| Normal predictions | 562,279 |

The prediction distribution is not an accuracy measure. It describes the model's output over the full dataset.

---

## 12. Validate API predictions against the evaluation partition

Run:

```bash
python scripts/evaluate_api_predictions.py
```

The validation checks:

- API processing completed successfully.
- No processing error records occurred.
- Every evaluation block is represented.
- Predicted probabilities match reference predictions.
- Predicted classifications match the frozen threshold policy.
- Evaluation metrics are reproduced.

Expected output:

```text
reports/api_evaluation_validation.json
```

Recorded validation:

| Check | Result |
|---|---|
| Evaluation blocks | 86,260 |
| Probability mismatches | 0 |
| Classification mismatches | 0 |
| Maximum absolute probability difference | 4.97 × 10⁻¹³ |
| Validation status | PASS |

The API predictions reproduce the research evaluation predictions within numerical tolerance.

---

## 13. Reproduction order

From the project root, the verified modelling and validation sequence is:

```bash
python -m src.experiments.build_block_level_split

python -m src.experiments.run_block_level_evaluation

python -m src.experiments.select_anomaly_threshold

python -m src.experiments.export_inference_model

PYTHONPATH=. python -m unittest discover -s tests -v
```

Then start the API:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

In a second terminal:

```bash
python scripts/upload_hdfs_log.py

python scripts/evaluate_api_predictions.py
```

This sequence assumes that the processed dataset, labels, and raw-log-derived intermediate data already exist at their documented paths.

---

## 14. Limitations and reproducibility boundaries

1. The dataset labels are manually assigned from event patterns and are not independent real-world failure observations.
2. The model estimates anomaly probabilities for observed HDFS block traces; it does not predict future failures.
3. The evaluation measures block-level generalization with intentional event-signature overlap.
4. The experiment does not establish generalization to unseen event signatures or other HDFS clusters.
5. The full raw-to-processed preprocessing invocation still needs to be documented from the parser and feature extractor interfaces.
6. The API is a research implementation. It does not yet provide production-grade background job management, concurrency control, or distributed processing.
7. A probability output is not a guarantee of real-world failure probability.

---

## 15. Key project artifacts

| Artifact | Path |
|---|---|
| Raw HDFS logs | `data/raw/HDFS.log` |
| Block-level dataset | `data/processed/hdfs_block_dataset.csv` |
| Labels | `data/preprocessed/anomaly_label.csv` |
| Holdout manifest | `reports/block_level_holdout_manifest.csv` |
| Evaluation predictions | `reports/block_level_evaluation_predictions.csv` |
| Evaluation metrics | `reports/block_level_evaluation_metrics.csv` |
| Threshold results | `reports/threshold_selection_results.csv` |
| Inference model | `models/artifacts/hdfs_logistic_v1.json` |
| Full API predictions | `reports/api_predictions.ndjson` |
| API validation | `reports/api_evaluation_validation.json` |

## 16. Verified raw-data preprocessing and feature parity

### 16.1 Raw log to unified block-event CSV

Run:

```bash
python -m src.analysis.export_unified_block_events_v2
```

Input:

```text
data/raw/HDFS.log
```

Output:

```text
data/intermediate/unified_block_events_v2.csv
```

Recorded execution results:

| Measurement | Result |
|---|---:|
| Raw log records | 11,175,629 |
| Records containing block IDs | 11,175,629 |
| Unique blocks | 575,061 |
| Exported event rows | 11,175,629 |
| Repeated block references | 1,402,056 |
| Missing components | 0 |
| Missing timestamps | 0 |
| Unclassified event rows | 5,584 |

The exporter deduplicates identical block references within each raw record and emits one event row per unique block ID per record.

Seven expected FSNamesystem event counts were checked and all matched their reference values.

### 16.2 Intermediate event CSV feature parity

Run:

```bash
python -m src.evaluation.validate_feature_parity
```

Inputs:

```text
data/intermediate/unified_block_events_v2.csv
data/processed/hdfs_block_dataset.csv
```

Outputs:

```text
reports/feature_parity_mismatches.csv
reports/feature_parity_summary.json
```

The validator aggregates recognized event types using temporary SQLite storage and compares all 26 model features against the existing processed dataset.

Recorded results:

| Measurement | Result |
|---|---:|
| Total event rows | 11,175,629 |
| Recognized event rows | 11,170,045 |
| Ignored event rows | 5,584 |
| Blocks with recognized events | 575,061 |
| Compared reference blocks | 575,061 |
| Mismatched blocks | 0 |
| Mismatched feature values | 0 |
| Aggregated blocks absent from reference | 0 |
| Reference blocks without recognized events | 0 |

**Result: PASS.**

### 16.3 Direct raw-log feature parity

Run:

```bash
python -m src.evaluation.validate_raw_pipeline_parity
```

Inputs:

```text
data/raw/HDFS.log
data/processed/hdfs_block_dataset.csv
```

Outputs:

```text
reports/raw_pipeline_parity_mismatches.csv
reports/raw_pipeline_parity_summary.json
```

Unlike the intermediate CSV validation, this validator directly calls `iter_log_features()` on the raw HDFS log.

It independently reconstructs block-level feature vectors and compares them against the existing processed dataset.

Recorded results:

| Measurement | Result |
|---|---:|
| Generated blocks | 575,061 |
| Nonzero feature values | 4,165,129 |
| Compared reference blocks | 575,061 |
| Mismatched blocks | 0 |
| Mismatched feature values | 0 |
| Extra generated blocks | 0 |
| Reference blocks without generated features | 0 |

**Result: PASS.**

### 16.4 Interpretation

Both feature-parity validators independently reproduced the 26 event-count features for all 575,061 reference blocks.

This provides evidence that the raw-log parsing, event classification and aggregation pipeline is consistent with the feature representation used by the model.

The intermediate event CSV is useful for inspection and auditing. The direct raw-log validator provides an independent check that does not depend on that intermediate CSV.

### 16.5 Remaining preprocessing limitation

The original construction procedure for:

```text
data/processed/hdfs_block_dataset.csv
```

has not been located in the current Python source tree.

The existing validators compare reconstructed features against this dataset; they do not create it.

Therefore, complete regeneration of the labelled dataset from the raw logs and label file is not yet established.

The original feature-label joining procedure must be recovered or reimplemented and validated before claiming full end-to-end dataset regeneration.


## 17. Complete Labelled Dataset Reconstruction

### Objective

Verify that the complete 44-column HDFS block dataset can be independently reconstructed from the intermediate event records and original anomaly labels.

### Inputs

- `data/intermediate/unified_block_events_v2.csv`
- `data/preprocessed/anomaly_label.csv`
- `data/processed/hdfs_block_dataset.csv` (reference only)

### Reconstruction command

```bash
python -m src.experiments.rebuild_hdfs_dataset
```

### Output

- `data/processed/hdfs_block_dataset_rebuilt.csv`
- `reports/dataset_reconstruction_validation.json`
- `reports/dataset_reconstruction_mismatches.csv`

The original reference dataset is not overwritten.

### Reconstruction procedure

1. Read normalized block-level event records.
2. Aggregate event counts by block.
3. Calculate total event counts.
4. Calculate distinct event types and components.
5. Calculate observed duration from minimum and maximum timestamps.
6. Aggregate component-level event counts.
7. Calculate unclassified, other-event and other-component counts.
8. Join original anomaly labels using block ID.
9. Export the reconstructed dataset.
10. Compare all columns against the reference dataset.

### Verified results

| Validation | Result |
|---|---:|
| Event rows processed | 11,175,629 |
| Original label records | 575,061 |
| Reconstructed blocks | 575,061 |
| Compared blocks | 575,061 |
| Missing blocks | 0 |
| Extra blocks | 0 |
| Mismatched rows | 0 |
| Mismatched cells | 0 |

**Dataset reconstruction status: PASS**

All 44 columns matched the existing reference dataset, including event features, aggregate metadata, component counts, duration and labels.

### Interpretation

The reconstruction demonstrates that the labelled block-level dataset can be regenerated from the intermediate event records and original label file with exact agreement against the reference dataset.

Combined with the previously validated raw-log export and direct raw-to-feature parity checks, this establishes reproducibility across the implemented data-processing stages.

The original dataset remains preserved as the reference.
