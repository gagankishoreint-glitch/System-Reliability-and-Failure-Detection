# System Reliability and Failure Prediction

**A raw-log analysis and probabilistic modelling project investigating whether system traces can be classified as anomalous from their observed event patterns.**

> **Research status:** Data ingestion and exploratory profiling are underway. Event-template discovery and trace reconstruction are under development. Probabilistic modelling and evaluation have not yet been completed.

---

## 1. Research Objective

This project investigates:

**Can we estimate the probability of a system trace being anomalous from its observed event patterns?**

The objective is to develop a reproducible pipeline that transforms raw system logs into structured event representations, reconstructs meaningful traces, extracts statistical features and evaluates probabilistic models against ground-truth anomaly labels.

The initial investigation uses the HDFS distributed file system log dataset.

The current scope is anomaly classification and probability estimation. It does not yet claim prospective prediction of future system failures.

## 2. Dataset

**Dataset:** HDFS_v1  
**Source:** [LogHub — HDFS](https://github.com/logpai/loghub)  
**Original dataset archive:** [Zenodo record 8196385](https://zenodo.org/records/8196385)

The primary input is the original raw `HDFS.log` file.

| Property | Value |
|---|---|
| Raw log records | 11,175,629 |
| Approximate file size | 1.47 GiB |
| Cluster | 203-node HDFS cluster |
| Log period | Approximately 38.7 hours |
| Raw format | Structured log envelope with free-form messages |

The raw dataset is maintained locally and is not included in this Git repository because of its size.

**Raw file SHA-256:**

```text
0783096174d7832c618337f9609e06e04abd86ddd7089b3c12b407e63bfebc52
```

The raw dataset is treated as immutable. All parsing, normalization and feature extraction operations produce separate derived artifacts.

## 3. Research Pipeline

The intended architecture consists of the following stages:

```text
Raw HDFS Logs
      |
      v
Data Ingestion & Integrity Checks
      |
      v
Structural Parsing
      |
      v
Event Template Discovery
      |
      v
Event Occurrence Representation
      |
      v
Entity Correlation & Trace Reconstruction
      |
      v
Temporal and Statistical Feature Extraction
      |
      v
Probabilistic Modelling
      |
      v
Independent Evaluation
```

Each stage is intended to be independently inspectable and testable.

## 4. Work Completed

### 4.1 Raw Data Inspection

- Inspected the original HDFS log structure.
- Established a provisional record format:

  ```text
  DATE TIME PID SEVERITY COMPONENT: MESSAGE
  ```

- Profiled all 11,175,629 records.
- Identified nine distinct HDFS components.
- Recorded severity distributions and component frequencies.
- Checked timestamp ordering across parsed records.

The initial parser recognized all records using the provisional structural pattern. This is a structural parsing result, not yet a complete semantic validation.

### 4.2 Component and Message Inspection

Inspected representative messages from all nine components, including:

- `dfs.FSNamesystem`
- `dfs.DataNode$PacketResponder`
- `dfs.DataNode$DataXceiver`
- `dfs.FSDataset`
- `dfs.DataBlockScanner`
- `dfs.DataNode$BlockReceiver`
- `dfs.DataNode$DataTransfer`
- `dfs.DataNode`
- `dfs.PendingReplicationBlocks$PendingReplicationMonitor`

The inspection identified multiple message families within individual components.

### 4.3 Block Reference Investigation

Investigated records containing two block ID references.

The initial inspection found that the two references in the examined records referred to the same block ID, particularly in `FSDataset` deletion messages.

The decision is to preserve all original references rather than destructively deduplicate them.

Block IDs will also be extracted as separate attributes to support entity correlation.

### 4.4 Initial Event Template Inventory

Created an initial rule-based message normalization and inventory pipeline.

Current inventory results:

| Measurement | Result |
|---|---:|
| Raw records represented | 11,175,629 |
| Unique component-template pairs | 34,388 |
| Singleton templates | 1,037 |
| Templates occurring 2–10 times | 3,902 |
| Templates occurring 11–100 times | 29,365 |
| Templates occurring 101–1,000 times | 3 |
| Templates occurring over 1,000 times | 81 |

The inventory exposed substantial template fragmentation in `dfs.FSNamesystem`, which accounts for 34,278 of the 34,388 component-template pairs.

This indicates that changing file paths, job identifiers and other embedded values are being interpreted as structural differences.

The current inventory is therefore a preliminary baseline, not a validated event taxonomy.

### 4.5 FSNamesystem Investigation

Identified the principal operation families:

- `addStoredBlock`
- `delete`
- `allocateBlock`

A separate inspection found additional records that do not match these three operation names.

The next normalization iteration will distinguish event operations from variable attributes such as file paths, block identifiers, hostnames and task identifiers.

## 5. Current Technical Stack

| Area | Technology |
|---|---|
| Primary language | Python |
| Log parsing | Python regular expressions |
| File processing | `pathlib` |
| Counting and aggregation | `collections` |
| Structured output | CSV |
| Testing | pytest (planned) |
| Event template mining | Drain3 (candidate) |
| Statistical analysis | NumPy, SciPy, pandas (planned) |
| Probabilistic modelling | scikit-learn and Bayesian approaches (under investigation) |
| Visualization | Matplotlib (planned) |

The project prioritizes transparent, reproducible processing over unnecessary distributed infrastructure.

## 6. Planned Work

### Phase I — Data Engineering and Event Discovery

- Refine structural parsing and validation.
- Design operation-aware normalization rules for all nine components.
- Separate event templates from variable fields.
- Generate stable event template identifiers.
- Compare rule-based normalization with Drain3.
- Validate template fragmentation and event coverage.
- Preserve a mapping from each raw record to its derived event representation.

### Phase II — Trace Reconstruction

- Investigate block ID relationships across components.
- Determine meaningful trace boundaries.
- Reconstruct block-related event sequences.
- Examine event ordering and temporal relationships.
- Establish how reconstructed traces map to supplied anomaly labels.

### Phase III — Statistical Feature Engineering

Investigate features including:

- Event counts per observation interval.
- Event occurrence rates.
- Inter-event time distributions.
- Event transitions and co-occurrence.
- Repeated events involving the same entity.
- Burst frequency and burst size.
- Component-level activity.

Count distributions will be examined empirically rather than assumed to be Poisson.

### Phase IV — Probabilistic Modelling

Candidate approaches include:

- Poisson count models.
- Negative-binomial models where overdispersion is present.
- Bayesian probabilistic inference.
- Logistic regression as a discriminative probabilistic baseline.
- Temporal models if event dependencies justify them.

Model selection will be based on empirical diagnostics and evaluation results.

### Phase V — Evaluation

Evaluate estimated anomaly probabilities against ground-truth labels.

Potential evaluation criteria:

- Precision and recall.
- F1 score.
- ROC-AUC and PR-AUC.
- Probability calibration.
- Brier score.
- Validation under appropriate data-splitting strategies.

The evaluation design must account for entity and temporal leakage.

## 7. Repository Structure

```text
System-Reliability-failure-and-failure-prediction/
│
├── data/
│   ├── raw/              # Local raw datasets; excluded from Git
│   ├── intermediate/     # Derived intermediate data
│   ├── processed/        # Processed representations
│   └── labels/           # Ground-truth labels
│
├── src/
│   ├── ingestion/        # Raw log ingestion and profiling
│   ├── adapters/         # Dataset-specific adapters
│   ├── common/           # Shared utilities
│   ├── analysis/         # Exploratory and statistical analysis
│   ├── models/           # Probabilistic models
│   └── evaluation/       # Model evaluation
│
├── tests/                # Automated tests
├── experiments/          # Reproducible experiment configurations
├── reports/              # Inspection reports and findings
│
├── .gitignore
└── README.md
```

Some directories are reserved for planned implementation and may currently be empty.

## 8. Reproducibility and Data Integrity

- Raw inputs remain immutable.
- Derived artifacts are stored separately.
- Data transformations should be deterministic where possible.
- Randomized sampling should use recorded seeds.
- Parsing and normalization should be independently validated.
- Model experiments should record configurations, data splits and evaluation results.
- Dataset checksums should be retained for provenance.

The raw dataset must be obtained from its original source and placed locally under `data/raw/` before running the analysis scripts.

## 9. Current Limitations

- The initial template inventory is over-fragmented, particularly for `FSNamesystem`.
- Event normalization rules are still being refined.
- Trace boundaries have not yet been validated.
- The relationship between reconstructed traces and supplied anomaly labels has not yet been established.
- Poisson-process assumptions have not yet been tested.
- No final probabilistic model or evaluation result is available.

These are active research tasks, not completed capabilities.

## 10. Research Direction

The project aims to establish a defensible relationship between raw system behaviour, event patterns and trace-level anomaly probability.

The emphasis is on preserving information, testing statistical assumptions and validating model outputs against independent ground truth.

**The objective is not simply to classify log messages. It is to investigate whether the observed behaviour of a system trace contains sufficient statistical evidence to estimate its anomaly probability.**
