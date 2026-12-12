# HDFS Reliability and Failure Analysis

A reproducible HDFS log analysis and probabilistic anomaly-classification project. The work parses raw HDFS logs, reconstructs block-level event counts, fits logistic regression, evaluates held-out blocks, and validates API inference against offline predictions.

**Research code and model:** this repository.  
**Interactive Stanford Probability for AI project:** [HDFS Reliability Lab](https://github.com/gagankishoreint-glitch/HDFS-Reliability-Lab).

## Research question

Can event patterns in an observed HDFS block trace estimate whether that trace carries the dataset's anomaly label?

This project classifies **observed traces**. It does not predict future failures or prove real-world system failures.

## Dataset and processing

The analysis uses LogHub HDFS_v1, a 203-node HDFS log dataset with 11,175,629 records and 575,061 block-level traces. Raw input is excluded from Git; see [LogHub](https://github.com/logpai/loghub) and the [Zenodo record](https://zenodo.org/records/8196385).

The pipeline parses log records, extracts block references, identifies recognized events, aggregates 26 event-count features per block, joins the supplied anomaly labels, and validates reconstruction and feature parity. Method details and provenance are in [docs/DATASET.md](docs/DATASET.md), [docs/METHODOLOGY.md](docs/METHODOLOGY.md), and [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Model and evaluation

The exported model is a logistic regression with training-only standardization and 26 event-count inputs. A separate calibration split selected the classification threshold by maximizing F1; the final threshold is **0.224421**. Probabilities are raw and uncalibrated.

On the held-out evaluation split of 86,260 blocks, the recorded API validation reports:

| Measure | Result |
|---|---:|
| Precision | 0.9602 |
| Recall | 0.7165 |
| F1 | 0.8207 |
| Brier score | 0.009392 |
| Log loss | 0.05007 |
| Average precision | 0.7414 |

Confusion matrix: 1,810 true positives, 75 false positives, 83,659 true negatives, and 716 false negatives. API/offline comparison found zero probability and classification mismatches across the evaluation blocks (maximum probability difference approximately 4.97 × 10⁻¹³).

These results measure agreement with the dataset's event-pattern labels. The labels are not independent real-world failure observations. The split holds out different block IDs, while event signatures may overlap; generalization to unseen signatures or other clusters is untested. See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for model-selection history and limitations.

## Reproduce

Use Python 3.14 or a compatible environment, install the dependencies used by the project, and obtain HDFS_v1 separately. The raw dataset and large processed files are intentionally not stored in this repository.

The documented experiment sequence and API validation steps are in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). The repository includes parser, feature, inference, and API tests under `tests/`.

## Project links

- [Interactive HDFS Reliability Lab](https://github.com/gagankishoreint-glitch/HDFS-Reliability-Lab)
- [Dataset: LogHub HDFS](https://github.com/logpai/loghub)
- [Dataset archive: Zenodo](https://zenodo.org/records/8196385)
