# Representation Audit: Why the HDFS Model Misses Anomalies

**Suggested runtime:** 4–5 minutes  
**Purpose:** Explain the research contribution beyond the baseline metrics.  
**Audience:** Course reviewer or technical audience familiar with classification, feature engineering, and evaluation metrics.

## Core message

The main finding is not simply that logistic regression misses 716 anomalous evaluation blocks. The representation audit shows that most of those misses occur where the same 26 event-count values are shared by both Normal- and Anomaly-labelled blocks. It also identifies a specific HDFS warning that is present in approximately 30% of all anomaly-labelled blocks but is excluded from the model's 26-feature input.

Keep the distinction clear throughout: this is evidence about the dataset's labels and feature representation, not proof of physical failure causation or a universal ceiling for all possible models.

---

## Scene 1 — The baseline looks strong, but recall is incomplete (0:00–0:40)

**On screen**
- Show the evaluation metrics.
- Highlight Precision 96.02%, Recall 71.65%, F1 0.8207.
- Show the confusion matrix: TP 1,810; FP 75; FN 716; TN 83,659.

**Narration**

"We began with a block-level anomaly-classification model using 26 HDFS event-count features and logistic regression.

On the held-out evaluation partition, it achieved 96.02% precision and 71.65% recall, with an F1 score of 0.8207.

That is a strong precision result, but it leaves 716 of the 2,526 anomaly-labelled blocks classified as Normal.

The next question was not just how to adjust the threshold. We wanted to understand whether the missed blocks contained information the model could use, or whether the information had already been lost when raw logs were converted into 26 event counts."

---

## Scene 2 — Audit the representation, not only the classifier (0:40–1:40)

**On screen**
- Show the pipeline: raw HDFS logs → parser → event classification → block-level counts → 26-feature vector → logistic regression.
- Animate two different blocks collapsing into the same 26-number vector.
- Show the counts: 575,061 blocks; 478 distinct exact count vectors; 69 mixed-label vectors.

**Narration**

"We grouped all 575,061 blocks by their exact 26-dimensional count vector.

This produced 478 distinct vectors. Sixty-nine of those vectors were mixed-label: the same exact count vector appeared on blocks labelled both Normal and Anomaly.

That creates a representation collision.

A classifier that receives only these 26 counts cannot distinguish two blocks with exactly the same vector. It receives the same input, so a deterministic inference function must return the same score, even when the dataset labels differ.

Across the full dataset, 5,149 of the 16,838 anomaly-labelled blocks — 30.6% — shared an exact count vector with at least one Normal-labelled block."

---

## Scene 3 — Connect collisions to the evaluation misses (1:40–2:25)

**On screen**
- Show a two-row table:
  - Mixed-label count vectors: 807 anomalous evaluation blocks; 713 missed; 88.35% miss rate.
  - Pure-Anomaly count vectors: 1,719 anomalous evaluation blocks; 3 missed; 0.17% miss rate.
- Then show 713 / 716 = 99.58%.

**Narration**

"We then connected this audit to the held-out evaluation false negatives.

Of the 2,526 anomalous evaluation blocks, 807 belonged to mixed-label count vectors. The model missed 713 of those 807 — an 88.35% miss rate within that group.

By comparison, among 1,719 anomalous evaluation blocks whose count vectors were pure-Anomaly in the full dataset, only three were missed.

So 713 of all 716 evaluation false negatives — 99.58% — fall into mixed-label count-vector groups.

This is the central result: the dominant pattern behind the current false negatives is not merely a threshold choice. The 26-count representation maps some Normal- and Anomaly-labelled blocks to identical inputs."

---

## Scene 4 — A second gap: the excluded BlockInfo warning (2:25–3:25)

**On screen**
- Display the log template:

  `WARN dfs.FSDataset: Unexpected error trying to delete block <BLK>. BlockInfo not found in volumeMap.`

- Show a partition table:
  - Training: 3,541 / 11,786 anomalies (30.04%)
  - Calibration: 778 / 2,526 (30.80%)
  - Evaluation: 807 / 2,526 (31.95%)
  - All: 5,126 / 16,838 (30.44%)

- Highlight that 5,345 distinct blocks have the message, and all 5,345 have `event_unclassified > 0`.

**Narration**

"We also traced a specific warning in the raw HDFS logs: 'BlockInfo not found in volumeMap.'

The search found 5,545 occurrences associated with 5,345 distinct blocks.

After joining those block IDs to the processed dataset and split manifest, we found that 5,126 of all 16,838 anomaly-labelled blocks — 30.44% — had this warning. The association appears in every partition, including the held-out evaluation partition.

The parser currently classifies this message as unclassified. Its FSDataset rule recognizes 'deleting block', but this warning says 'trying to delete block', so it does not match that rule. The resulting `event_unclassified` field is excluded from the model's 26 input features.

This exposes a concrete feature-coverage gap: a warning strongly associated with the dataset's anomaly label is not represented as a dedicated model input."

---

## Scene 5 — What the lookup comparison tells us (3:25–4:10)

**On screen**
- Show this table:

  | Predictor | Precision | Recall | F1 | Average precision |
  | --- | ---: | ---: | ---: | ---: |
  | Exact count-vector lookup, train-only | 0.9983 | 0.7106 | 0.8302 | 0.7360 |
  | Presence-signature lookup, train-only | 0.9896 | 0.7162 | 0.8310 | 0.7300 |
  | Logistic regression | 0.9602 | 0.7165 | 0.8207 | 0.7414 |

- Briefly label the separate in-sample exact-count lookup F1 = 0.8446 as optimistic and not held-out.

**Narration**

"To compare the learned classifier with the information in the representation, we also tested lookup-table baselines.

A lookup table assigns a label score based on count vectors observed in the training data. On the held-out evaluation partition, the exact count-vector lookup achieved F1 0.8302, compared with 0.8207 for logistic regression. Its Average Precision was lower: 0.7360 compared with 0.7414.

The in-sample lookup reached F1 0.8446, but that number is optimistic and must not be presented as a formal generalization ceiling.

These results are a diagnostic comparison, not proof that a lookup table is the best final model. They help separate what is available in the representation from what the chosen classifier learns from it."

---

## Scene 6 — Conclusion and next experiment (4:10–4:50)

**On screen**
- Show three statements:
  1. Exact count-vector collisions explain the dominant pattern among evaluation misses.
  2. The BlockInfo warning is excluded by the current event-classification path.
  3. Add the warning as a candidate feature and validate it under a leakage-aware protocol.

**Narration**

"The representation audit changed how we interpret the baseline.

First, most evaluation misses occur in count-vector groups that contain both Normal and Anomaly labels. Second, a specific warning associated with about 30% of all anomaly-labelled blocks is currently left unclassified and excluded from the model input.

The next experiment is to add a dedicated feature for this warning, verify that it is not leaking the target-label construction process, retrain using the same training and calibration discipline, and compare results on a held-out evaluation set. We also need independent labels or another HDFS cluster before making broader reliability claims.

The contribution is therefore not that we have solved HDFS failure prediction. It is that we traced a major limitation of the current baseline back to the representation pipeline and identified a concrete log signal for a controlled follow-up experiment."

---

## Important wording and metric safeguards

- Say **"anomaly-labelled blocks"**, not "confirmed failures", unless independent failure ground truth is available.
- Say **"713 of 807 mixed-vector anomalies were missed"** for the 88.35% group miss rate.
- Say **"713 of 716 false negatives"** for the 99.58% share of all misses attributable to mixed-vector groups.
- Do not say the in-sample lookup F1 of 0.8446 is a guaranteed or formal ceiling. It is optimistic.
- The train-only lookup F1 of 0.8302 is a held-out comparison; its AP of 0.7360 is below the logistic model's 0.7414.
- Say the warning is **associated with** anomaly labels. Do not say it causes physical failures.
- The website's tie-corrected AP is 0.74135 and grouped-step AP is 0.72368. Keep the method labels attached to both values.
- The website's tie-preserving-bin ECE is approximately 0.13%; the separate equal-frequency analysis ECE is approximately 0.82%. These use different binning methods and should never be presented as contradictory calculations of the same method.
- The website reliability bin 6 has mean predicted probability 64.05% and observed anomaly rate 75.46%; this local gap should not be hidden behind the aggregate ECE.
- The research repository README documents that the audit scripts and generated audit outputs were untracked in the recorded working tree. Commit the exact scripts, outputs, and commands needed for external reproduction before treating the audit as a fully reproducible repository result.
