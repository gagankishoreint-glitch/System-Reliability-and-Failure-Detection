# HDFS Reliability and Failure Analysis

A reproducible study of probabilistic anomaly classification on HDFS block-level log traces. The project reconstructs event-count features from raw logs, trains a logistic-regression baseline, evaluates held-out blocks, and investigates the limits of the chosen representation.

**Author:** Gagan Kishore Bonthanagari, VIT Vellore  
**Course context:** Independent project completed alongside Stanford's Probability for AI course  
**Research code and model:** this repository  
**Interactive explainer:** [HDFS Reliability Lab](https://hdfs-reliability-lab.vercel.app/)

## Main findings

- On 86,260 held-out blocks, the model achieved **96.02% precision**, **71.65% recall**, and **F1 = 0.8207** at a threshold selected on the separate calibration partition.
- Of 716 anomalous evaluation blocks missed by the model, **713 (99.58%)** belonged to exact 26-feature count vectors also observed among Normal-labelled blocks. Within those mixed-vector anomalous blocks, the miss rate was **88.35%**.
- A raw-log audit found the `BlockInfo not found in volumeMap` warning on 5,345 distinct blocks. Of these, 5,126 carried the dataset's Anomaly label: **30.44% of all anomaly-labelled blocks**. The warning is currently counted as unclassified and excluded from the model's 26 inputs.
- These findings concern the LogHub HDFS_v1 labels and this feature representation. The model classifies observed traces; it does not forecast future failures or independently verify physical system failures.

## Submission artifact layout

The intended repository locations for the companion files are:

- Full written report (8 pages): `docs/papers/HDFS-Reliability-PAI-Full-Report.pdf`
- Two-page paper summary: `docs/papers/HDFS-Reliability-PAI-Two-Page-Summary.pdf`
- Recorded research presentation: `media/HDFS-Reliability-Research-Presentation.mp4`

The report contains the complete methodology, probability discussion, evaluation, representation audit, limitations, and follow-up plan. The two-page version condenses the same project. The presentation focuses on the motivation, why probability matters, the headline results, and the main audit finding.

## 1. Research question and scope

The methodology defines the research question as:

> Can we estimate the probability of a system trace being anomalous from its observed event patterns, and how reliably can those probabilities be interpreted?

The study uses **LogHub HDFS_v1**, with one HDFS block as the modelling unit.

The model estimates:

$$
P(\text{Anomaly} \mid \text{26 event counts})
$$

It does not estimate the probability of a future failure. It estimates whether an observed trace belongs to the anomalous class under the dataset's labelling scheme.

This distinction matters because the labels are manually assigned using event-pattern rules. The model is therefore learning to reproduce those labels, not independently verified real-world failure outcomes.

## 2. Dataset and processing pipeline

The repository documents the following dataset characteristics:

| Property            | Recorded value           |
| ------------------- | ------------------------ |
| Raw log records     | 11,175,629               |
| Raw dataset size    | Approximately 1.47 GiB   |
| HDFS nodes          | 203                      |
| Recorded activity   | Approximately 38.7 hours |
| HDFS components     | 9                        |
| Unique block traces | 575,061                  |
| Normal blocks       | 558,223                  |
| Anomalous blocks    | 16,838                   |
| Anomaly prevalence  | 2.928%                   |

The recorded SHA-256 checksum of the raw log is:

`0783096174d7832c618337f9609e06e04abd86ddd7089b3c12b407e63bfebc52`

The processing pipeline is:

1. **Raw log ingestion**

   `data/raw/HDFS.log`
2. **Log parsing**

   Parse the common envelope: `DATE TIME PID SEVERITY COMPONENT: MESSAGE`.
3. **Block-reference extraction**

   Identify block IDs and deduplicate repeated references to the same block within one record.
4. **Event classification**

   Map recognized log messages to event categories.
5. **Feature aggregation**

   Aggregate recognized event counts for each block.
6. **Label joining and validation**

   Join the manually assigned block labels and validate the resulting dataset.
7. **Model training and evaluation**

   Build the split, train the model, select the threshold, and evaluate.
8. **Inference and API validation**

   Export the model and compare API results against research predictions.

The original processed dataset has 44 columns. The model uses 26 event-count features, excluding `event_unclassified` and `event_other_event`.

There are 5,584 unclassified event rows in the raw-data export. These were excluded from the initial model feature set.

### Important reproducibility result

The repository's reproducibility guide records three separate checks:

| Check                                    | Result                                        |
| ---------------------------------------- | --------------------------------------------- |
| Raw log to unified block-event export    | 11,175,629 rows                               |
| Intermediate-event feature parity        | 575,061 blocks; zero feature mismatches       |
| Direct raw-log feature parity            | 575,061 blocks; zero feature mismatches       |
| Complete labelled dataset reconstruction | 575,061 blocks; zero mismatched rows or cells |

The final reconstruction compares all 44 columns against the existing reference dataset. It records zero missing blocks, extra blocks, mismatched rows, and mismatched cells.

This is strong evidence that the processing stages can reproduce the dataset. It is distinct from model performance: a perfectly reconstructed dataset does not prove that the model generalizes to other systems.

## 3. The exact 26 model features

The model artifact defines the following feature order. The order matters because each feature is paired with a particular mean, scale, and learned weight.

| #  | Feature                              | #  | Feature                                    |
| -- | ------------------------------------ | -- | ------------------------------------------ |
| 1  | `event_receiving_block`              | 14 | `event_block_transmitted`                  |
| 2  | `event_block_map_updated`            | 15 | `event_writeblock_exception`               |
| 3  | `event_packetresponder_terminating`  | 16 | `event_empty_packet_received`              |
| 4  | `event_block_received`               | 17 | `event_unowned_block_registration_request` |
| 5  | `event_block_file_deletion`          | 18 | `event_redundant_registration_request`     |
| 6  | `event_delete`                       | 19 | `event_block_receiver_exception`           |
| 7  | `event_allocateBlock`                | 20 | `event_packet_responder_interrupted`       |
| 8  | `event_block_served`                 | 21 | `event_packetresponder_exception`          |
| 9  | `event_block_serving_exception`      | 22 | `event_block_file_offset_changed`          |
| 10 | `event_block_verification_succeeded` | 23 | `event_replication_timeout`                |
| 11 | `event_block_transfer_received`      | 24 | `event_existing_block_detected`            |
| 12 | `event_transfer_thread_started`      | 25 | `event_block_transfer_failed`              |
| 13 | `event_replication_request`          | 26 | `event_remove_from_needed_replications`    |

The feature order in the website's `model.json` matches the research artifact. The website's React code also implements the same standardization and logistic equation.

## 4. Data partitioning

The final evaluation uses a deterministic, label-stratified split based on block IDs.

| Partition   | Total       | Normal      | Anomaly    |
| ----------- | ----------- | ----------- | ---------- |
| Training    | 402,542     | 390,756     | 11,786     |
| Calibration | 86,259      | 83,733      | 2,526      |
| Evaluation  | 86,260      | 83,734      | 2,526      |
| **Total**   | **575,061** | **558,223** | **16,838** |

The split implementation uses:

- BLAKE2b hashing.
- Split seed `hdfs-block-level-split-v1`.
- 70% training, 15% calibration, and 15% evaluation.
- Separate label strata.
- Stable assignment independent of CSV row order.

**Crucial qualification:** 65 of 92 event signatures appear in multiple partitions. The partitions contain different block IDs, but not necessarily different event patterns.

This tests whether the model handles new blocks with potentially familiar patterns. It does not test unseen-signature generalization or independent-cluster generalization.

The earlier grouped-signature experiment is not a pristine final benchmark: the experiments document says its test results were examined during development.

## 5. Model architecture and training

The selected model is logistic regression.

The artifact and training implementation record:

| Parameter         | Value               |
| ----------------- | ------------------- |
| Algorithm         | Logistic regression |
| Features          | 26                  |
| Optimizer         | Adam                |
| Learning rate     | 0.01                |
| Epochs            | 12                  |
| Batch size        | 4,096               |
| L2 regularization | 0.001               |
| Random seed       | 42                  |

The model standardizes each input feature using statistics from the training partition:

$$
z_i = \frac{x_i - \mu_i}{s_i}
$$

It then computes the probability that a block carries the dataset's anomaly label:

$$
P(y = 1 \mid x) = \sigma\left(b + \sum_{i=1}^{26} w_i z_i\right)
$$

where the sigmoid function is:

$$
\sigma(t) = \frac{1}{1 + e^{-t}}
$$

Here $x_i$ is the count of event type $i$ in a block, $\mu_i$ and $s_i$ are the training-partition mean and scale for that feature, $w_i$ is its learned weight, and $b$ is the intercept. All of these parameters are stored in `models/artifacts/hdfs_logistic_v1.json`.

A block is labeled `Anomaly` when $P(y = 1 \mid x) \ge 0.224421$, the threshold frozen on the calibration partition.

The model's training means and scales are stored in the JSON artifact. The inference implementation validates feature names, dimensions, finite numerical values, nonnegative event counts, and artifact parameters.

The feature means and scales are learned only from training data. The calibration partition is not used to fit the logistic model itself.

## 6. Experiments and model-selection history

This is one of the most important parts of the repository. It shows that logistic regression was selected after comparing alternative representations and modelling approaches.

### Experiments recorded

| Experiment                 | What was tested                                    | Recorded decision        |
| -------------------------- | -------------------------------------------------- | ------------------------ |
| Logistic regression        | Probabilistic classification baseline              | Selected                 |
| Bernoulli Naive Bayes      | Binary event-presence features                     | Not selected             |
| Multinomial Naive Bayes    | Event-count modelling                              | Exploratory comparison   |
| Binary vs count features   | Whether event frequency carries useful information | Retain counts            |
| Temporal feature ablation  | Four aggregate timing features added to counts     | No reliable improvement  |
| Bernoulli feature grouping | 26 binary features vs reduced 23                   | Reduced version rejected |
| Platt scaling              | Post-hoc probability calibration                   | Not retained             |
| Threshold selection        | Maximize calibration F1                            | 0.224421 selected        |

### A. Binary versus count representation

Two feature representations were compared:

- Binary: whether an event occurred.
- Count: how many times an event occurred.

Earlier grouped-split results:

| Partition    | Representation | F1       | Brier    | Log loss | AP       |
| ------------ | -------------- | -------- | -------- | -------- | -------- |
| Validation   | Binary         | 0.709256 | 0.040699 | 0.222481 | 0.558989 |
| Validation   | Count          | 0.709677 | 0.014902 | 0.096396 | 0.602861 |
| Grouped test | Binary         | 0.496912 | 0.060435 | 0.313003 | 0.418984 |
| Grouped test | Count          | 0.494692 | 0.040745 | 0.260995 | 0.475031 |

Count representation improved Brier score, log loss, and Average Precision in these recorded experiments, although F1 was very similar.

**Decision:** keep event counts, because binarization discards event-frequency information.

These are exploratory grouped-split results, not final block-level evaluation results.

### B. Temporal feature ablation

The experiment compared 26 event counts against the same features plus four aggregate timing features.

| Partition    | Model            | F1       | Brier    | Log loss | AP       |
| ------------ | ---------------- | -------- | -------- | -------- | -------- |
| Validation   | Count            | 0.709677 | 0.014902 | 0.096396 | 0.602861 |
| Validation   | Count + temporal | 0.712766 | 0.014699 | 0.094612 | 0.587554 |
| Grouped test | Count            | 0.494692 | 0.040745 | 0.260995 | 0.475031 |
| Grouped test | Count + temporal | 0.494780 | 0.041872 | 0.282298 | 0.360838 |

The small F1 difference on the grouped test did not translate into better probability metrics. Brier, log loss, and AP worsened.

**Decision:** retain the 26 count-only features. The experiment did not establish reliable incremental value from the temporal features.

### C. Bernoulli feature grouping

The repository records an experiment comparing 26 binary features with a reduced 23-feature representation.

| Metric    | Baseline 26 | Reduced 23 |
| --------- | ----------- | ---------- |
| Precision | 0.387403    | 0.038140   |
| Recall    | 0.435866    | 0.840459   |
| F1        | 0.410209    | 0.072969   |
| Brier     | 0.148068    | 0.362202   |
| Log loss  | 1.226293    | 1.199007   |
| AP        | 0.329346    | 0.328696   |

The reduced representation had very low precision and a substantial false-positive problem.

**Decision:** do not use the reduced Bernoulli representation for final inference.

### D. Platt calibration

The project investigated Platt scaling using the calibration partition.

The final evaluation comparison was:

| Metric              | Raw logistic | Platt calibrated |
| ------------------- | ------------ | ---------------- |
| Precision at 0.5    | 0.958678     | 0.998028         |
| Recall at 0.5       | 0.688836     | 0.600950         |
| F1 at 0.5           | 0.801659     | 0.750185         |
| Brier score         | 0.009392     | 0.010976         |
| Log loss            | 0.050066     | 0.055885         |
| Average precision   | 0.741354     | 0.741354         |
| Equal-frequency ECE | 0.008198     | 0.015488         |

Platt scaling did not improve Brier score, log loss, or equal-frequency expected calibration error. It also reduced recall and F1 at the default 0.5 threshold.

AP remained unchanged because the monotonic calibration transformation preserved ranking.

**Decision:** retain raw logistic probabilities without Platt calibration.

This means the final probability output is explicitly marked **uncalibrated**. A low Brier score or log loss does not, by itself, establish that probabilities are well calibrated in every operating region.

### E. Threshold selection

The default threshold is 0.5. The chosen threshold was selected on the calibration partition by maximizing F1, with ties resolved using higher precision and then a higher threshold.

Selected classification threshold: **0.2244212418**

The threshold is frozen before final evaluation. A probability greater than or equal to it produces `Anomaly`.

Calibration-partition results at this threshold:

| Metric    | Result   |
| --------- | -------- |
| Precision | 0.965843 |
| Recall    | 0.727633 |
| F1        | 0.829984 |
| TP        | 1,838    |
| FP        | 65       |
| FN        | 688      |

Final evaluation comparison:

| Metric    | Threshold 0.5 | Threshold 0.224421 |
| --------- | ------------- | ------------------ |
| Precision | 0.958678      | 0.960212           |
| Recall    | 0.688836      | 0.716548           |
| F1        | 0.801659      | 0.820676           |
| TP        | 1,740         | 1,810              |
| FP        | 75            | 75                 |
| FN        | 786           | 716                |

The selected threshold increased recall and F1 without increasing the observed false-positive count on this evaluation set. It is an operating decision optimized for F1, not a universal threshold.

## 7. Final evaluation results

| Metric | Result |
| --- | ---: |
| Precision | **96.02%** |
| Recall | **71.65%** |
| F1 | **0.8207** |
| Average precision (tie-corrected) | **0.74135** |
| Average precision (grouped-step) | **0.72368** |
| Brier score | **0.00939181** |
| Log loss | **0.05006569** |

Evaluation partition: 86,260 blocks, containing 2,526 anomalous labels and 83,734 normal labels.

Confusion matrix

| Actual class | Predicted anomaly | Predicted normal |
| ------------ | ----------------- | ---------------- |
| Anomaly      | 1,810             | 716              |
| Normal       | 75                | 83,659           |

The model has high precision and lower recall. Of the 2,526 anomalous blocks, 716 were missed at the selected threshold.

### Precision depends on the deployment base rate

Holding the observed true-positive rate (0.7165) and false-positive rate (0.000896) fixed, Bayes' rule gives these illustrative precision estimates as anomaly prevalence changes:

| Anomaly rate | Estimated precision among flagged blocks |
| ---: | ---: |
| 2.93% (evaluation dataset) | 96.0% |
| 1.00% | 89.0% |
| 0.30% | 70.7% |
| 0.10% | 44.5% |
| 0.03% | 19.4% |

These are conditional calculations, not measured deployment results. They assume the model's true-positive and false-positive rates transfer unchanged to a new population, which has not been tested. Precision should be recalculated using the target environment's actual anomaly prevalence.


Both Average Precision calculations are reported because many blocks share identical prediction scores: the tie-corrected value is 0.74135 and the grouped-step value is 0.72368. The tie-corrected calculation accounts for expected ranking contribution within tied-score groups rather than depending on arbitrary row ordering. Keep the two values labelled; do not substitute one for the other.

### Interpreting the earlier pasted baseline comparisons

The earlier analysis calculated an always-prevalence baseline of approximately 0.132 log loss and compared it to 0.05007. That arithmetic is plausible for a constant predictor using the dataset prevalence, but the repository's experiment documentation does not report that comparison as a formal benchmark. Treat it as an additional calculation, not a recorded experiment.

The follow-up exact-count-vector audit now provides direct evidence of representation collisions: 713 of 716 evaluation false negatives fall into vectors also observed among Normal blocks. This supports the conclusion that the 26-count representation hides some label distinctions. The F1 = 0.8446 in-sample lookup is an optimistic diagnostic, not a formal out-of-sample ceiling; the train-only lookup (F1 = 0.8302) is the fairer held-out comparison.

### Representation audit: count-vector collisions explain most evaluation misses

A follow-up audit grouped all 575,061 blocks by their exact 26-dimensional event-count vector. It found 478 distinct count vectors, including 69 mixed-label vectors (vectors observed with both Normal and Anomaly labels) and 156 singleton vectors. Across the full dataset, 5,149 of 16,838 anomaly-labelled blocks (30.6%) shared an exact count vector with at least one Normal-labelled block.

This is a limitation of the input representation, not simply of logistic regression: a deterministic model that receives only the 26 counts must assign the same score to two blocks with identical count vectors, even when their labels differ.

On the held-out evaluation partition, 807 of 2,526 anomalous blocks belonged to mixed-label count vectors. The model missed 713 of those 807 (88.35%). Only 3 of the remaining 1,719 anomalous blocks with pure-Anomaly count vectors were missed. Therefore, 713 of all 716 false negatives (99.58%) came from mixed-label count vectors.

The denominators matter: **88.35%** is the miss rate within the 807 anomalous blocks whose count vectors also occur among Normal blocks; **99.58%** is the share of all 716 false negatives that fall into those mixed-vector groups.

A lookup-table diagnostic provides a useful comparison:

| Predictor | Precision | Recall | F1 | Average precision | Evaluation vectors unseen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact count-vector lookup, train-only | 0.9983 | 0.7106 | 0.8302 | 0.7360 | 0.03% |
| Presence-signature lookup, train-only | 0.9896 | 0.7162 | 0.8310 | 0.7300 | 0.00% |
| Logistic regression | 0.9602 | 0.7165 | 0.8207 | 0.7414 | — |

An in-sample lookup diagnostic reached F1 = 0.8446 for exact count vectors (precision 0.9970, recall 0.7326). The corresponding presence-signature diagnostic reached F1 = 0.8408. These are optimistic, in-sample references—not held-out performance or formal universal upper bounds. The train-only lookup is the more meaningful comparison for generalization to held-out blocks. Its F1 is slightly above logistic regression, while its Average Precision is lower.

### An excluded warning is associated with approximately 30% of anomaly labels

A raw-log audit searched for this specific message:

`WARN dfs.FSDataset: Unexpected error trying to delete block <BLK>. BlockInfo not found in volumeMap.`

It found 5,545 matching log lines associated with 5,345 distinct block IDs. Joining those IDs to the processed dataset and split manifest gave:

| Partition | Blocks containing warning | Anomaly-labelled among those blocks | P(Anomaly label | warning) | P(warning | anomaly label) |
| --- | ---: | ---: | ---: | ---: |
| Training | 3,691 | 3,541 | 95.94% | 30.04% |
| Calibration | 814 | 778 | 95.58% | 30.80% |
| Evaluation | 840 | 807 | 96.07% | 31.95% |
| **All partitions** | **5,345** | **5,126** | **95.90%** | **30.44%** |

All 5,345 blocks associated with this warning had `event_unclassified > 0`. The parser's `dfs.FSDataset` rule recognises messages containing `deleting block`; this warning says `trying to delete block`, so it falls through to `unclassified`. The training code explicitly excludes `event_unclassified` from the model feature set. The message is therefore not represented as a dedicated input feature, despite its strong association with the dataset's anomaly label.

This is an association, not evidence that the warning caused a physical failure. Because the target labels are dataset-assigned, the association may also reflect the label-generation procedure. A future experiment should test a dedicated warning indicator under a clearly defined validation protocol and, ideally, against independently verified labels.

**Reproducibility note:** the count-vector and warning audits were run from local analysis scripts and generated files that were untracked in the working tree at the time of the recorded run. The source parser and feature-exclusion rules are in the repository, but the audit scripts and their generated tables still need to be committed before an external reader can reproduce every audit number from the repository alone.

## 8. Inference artifact and API

The exported artifact is:

`models/artifacts/hdfs_logistic_v1.json`

It contains:

- Model name and version.
- Dataset and split context.
- Training configuration.
- Exact 26 feature names and ordering.
- Training means and scales.
- Learned weights and intercept.
- Decision threshold.
- Probability calibration metadata.

The artifact specifies raw logistic probabilities with no calibration.

The inference engine in `src/models/inference.py`:

- Loads the JSON artifact.
- Checks the artifact version and required sections.
- Checks feature names and dimensions.
- Rejects non-finite and negative values.
- Rejects Boolean values as event counts.
- Standardizes inputs using stored training statistics.
- Calculates the logistic sigmoid.
- Applies the stored threshold.

The FastAPI application exposes:

- `GET /health`
- `GET /model/info`
- `POST /predict`
- `POST /predict/batch`
- `POST /predict/log`

The full raw HDFS log was processed through the API. The recorded output contains 575,061 block predictions.

| Full-log API result | Count   |
| ------------------- | ------- |
| Anomaly predictions | 12,782  |
| Normal predictions  | 562,279 |
| Total               | 575,061 |

These are predicted classes over the full dataset, not accuracy figures.

### API parity validation

The independent validation compared API predictions with the reference evaluation predictions:

| Validation                     | Result                     |
| ------------------------------ | -------------------------- |
| Evaluation blocks              | 86,260                     |
| Probability mismatches         | 0                          |
| Classification mismatches      | 0                          |
| Maximum probability difference | $4.9672\times10^{-13}$ |
| Validation status              | PASS                       |

This is an implementation-consistency result. It establishes that the exported inference implementation reproduces the reference predictions on the evaluation blocks. It does not establish independent predictive validity.

The API validation JSON is referenced in the documentation but was not present in the GitHub repository at `reports/api_evaluation_validation.json` when I checked. The README and methodology still report the recorded validation results.

## 9. Important research limitations and open questions

These are the qualifications most worth preserving in the paper and website.

| Limitation                             | Why it matters                                                                                       |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Manually assigned event-pattern labels | Model agreement is not independent confirmation of real-world failures.                              |
| Signature overlap                      | The final split does not test unseen event patterns.                                                 |
| Single HDFS dataset                    | Other clusters and environments are untested.                                                        |
| Lower recall                           | 716 anomalous evaluation blocks are missed.                                                          |
| Raw probabilities                      | Platt calibration worsened the reported probability metrics, so calibration remains an open concern. |
| No causal analysis                     | Learned weights and correlations do not establish why an anomaly occurred.                           |
| Research API                           | No production-grade concurrency control, background job management, or distributed processing.       |

### What the representation audit establishes

The evaluation false negatives are not distributed evenly across feature-vector groups. Of 807 anomalous evaluation blocks whose exact 26-count vector also occurs among Normal blocks, 713 were missed. In contrast, only 3 of 1,719 anomalous blocks in pure-Anomaly count-vector groups were missed. This makes mixed-label count-vector collisions the dominant observed pattern behind the current false negatives.

A separate join found the `BlockInfo not found in volumeMap` warning on 5,345 blocks, including 5,126 anomaly-labelled blocks (30.44% of all anomalies). The parser classifies this message as unclassified, and the model excludes `event_unclassified`. This is a concrete feature-coverage gap, but its high association with the target must be interpreted cautiously because the labels are dataset-assigned.

The next research question is no longer simply whether the 26-count representation has collisions; the audit shows that it does. The remaining questions are whether adding a dedicated warning indicator improves held-out performance without exploiting label-construction artifacts, whether the same relationship persists under independent labels, and whether the findings transfer to another HDFS cluster.

### Bootstrap confidence intervals

The written report includes two 95% bootstrap intervals for F1, based on 500 resamples:

| Resampling unit | 95% F1 interval |
| --- | ---: |
| Individual evaluation blocks | [0.810, 0.832] |
| Whole event-signature clusters | [0.520, 0.978] |

The block-level interval is narrow because it treats the 86,260 blocks as independent draws. The signature-clustered interval is much wider because only 92 distinct event-presence signatures occur in the dataset. Neither interval is a formal generalization bound; the contrast shows that uncertainty is sensitive to which event patterns are represented in a sample.

### Reliability diagram

The website now shows a ten-bin tie-preserving reliability diagram and the corresponding bin table. Its ECE is 0.0012578 (0.1258%, approximately 0.13%). A separate local analysis reported equal-frequency ECE of 0.00820 (0.82%). These values use different binning methods and are not expected to match; label the method whenever quoting either value.

Bin 6 is a useful local diagnostic: 379 observations, mean predicted probability 64.05%, observed anomaly rate 75.46%, and 95% Wilson interval 70.89%–79.52%. The predicted mean lies below that interval. The aggregate ECE therefore should not be described as evidence that the model is calibrated in every score region.

## 10. Repository and website review

I also inspected the Stanford website's code and documentation.

**Website repository checks**

| Check | Result |
| --- | --- |
| Feature order matches model artifact | Verified |
| Inference equation implemented locally | Verified |
| Runtime network dependency | None found in app code |
| CSS declarations below 16px | 76 of 114 |
| Local checker | Passed in your terminal |

### Website issues worth fixing

**1. Accessibility**

I counted 76 CSS `font-size` declarations below 16px, with values ranging from 8px to 15px. This is a direct conflict with the Stanford website instructions you pasted.

Some examples are `.eyebrow`, `.metric > span`, `.matrixHeaders`, `.cell small`, `.pipeline small`, `.groupTabs button`, `.inputNote`, and `.visualFoot`.

Do not blindly change every value to 16px without responsive layout adjustments. It could cause overflow, especially in the metrics, confusion matrix, and mobile navigation.

**2. README wording**

The website README currently says:

> An interactive Stanford Probability for AI final project...

A clearer description is:

> An interactive research explainer built for the Stanford Probability for AI course.

**3. Sources**

Your current `SOURCES.md` says to follow the license shown by the source record or repository. That is not a precise data-license statement. The Apache-2.0 `LICENSE` in the research repository applies to the repository's code; it should not be presented as automatically covering the LogHub dataset or third-party data.

I could not retrieve the Zenodo record through the GitHub connector, so I have not independently verified the dataset's exact license. Keep the data-license statement qualified until its source record is checked.

**4. AI notes**

The existing `AI-NOTES.md` transparently describes AI implementation work, but the student-contribution wording should reflect what you personally did. Do not claim that you independently wrote code or performed experiments unless you did.

**5.** `flips.json`

The website's visible `App.tsx` imports `model.json` and `App.css`, not `flips.json`. It appears to be unused starter material. It is safe to remove only after checking that no other app file references it.

## 11. Repository fixes and research improvements, prioritized

| Priority | Action                                                  | Why                                    |
| -------- | ------------------------------------------------------- | -------------------------------------- |
| High     | Fix minimum font sizes and accessibility                | Stanford requirement                   |
| High     | Verify dataset license and update `SOURCES.md`          | Attribution and redistribution clarity |
| High     | Ensure README, website, and paper use identical metrics | Research consistency                   |
| Medium   | Add a repository description and topics                 | Discoverability                        |
| Medium   | Record a version/tag for the course submission          | Preserve the submitted state           |
| Research | Signature-purity analysis                               | Investigate missed anomalies           |
| Research | Bootstrap confidence intervals                          | Quantify metric uncertainty            |
| Research | Reliability diagram                                     | Visualize probability calibration      |
| Research | Independent-cluster or unseen-signature testing         | Stronger generalization evidence       |

Suggested repository description:

> Reproducible HDFS log analysis and block-level probabilistic anomaly classification using event-count features and logistic regression.

Suggested topics:

`hdfs`, `log-anomaly-detection`, `loghub`, `log-analysis`, `logistic-regression`, `probability`, `model-calibration`, `system-reliability`.

A `v0.1-course-submission` tag is a sensible way to preserve the version submitted to Stanford. It should be created only after you finalize and verify that exact state.
