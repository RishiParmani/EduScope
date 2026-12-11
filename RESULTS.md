# EduScope AI: measured results on the real data

Produced by `python backend/train_model.py` on `oulad_day30_features_audited.csv` (32,593 student-course records, 7 modules,
4 presentations) and `PS2_Dataset.csv` (6,901 students). Full machine-readable output: [`docs/results/metrics.json`](docs/results/metrics.json)
and [`docs/results/employability_metrics.json`](docs/results/employability_metrics.json).

Evaluation protocol for every model:
- **Test split:** stratified 80/20 (seed 42). The 20% test split is never used for training or model selection.
- **Model selection:** by 5-fold cross-validation on the 80% training split only.
- **Holdout:** a second check trains on 2013B, 2013J and 2014B and tests on the unseen **2014J** presentation (11,260 records). This shows whether results carry over to a new cohort.

## 1. Data audit and the fix that improved every model

`assessments_submitted_by_day30` was empty for 12,520 records. Two different situations share that empty value:

| Module group | Share empty | Meaning | Withdrawal rate |
|---|---|---|---|
| EEE, GGG | 100% | no assessment due by day 30 | n/a |
| AAA, BBB, CCC, DDD, FFF | 9–32% | student submitted nothing | **50%** (vs 19% for students who submitted) |

The original pipeline filled the gap with the median, which turned "submitted nothing" into "submitted 1". It also erased the strongest early warning signal. The fix: empty means **0 submissions**, while the score stays unknown. The module feature tells the model where nothing was due. The fix applies in training, the API and the browser loader.

| Metric (untouched test split) | Before fix | After fix |
|---|---|---|
| 4-class accuracy / macro F1 | 0.517 / 0.449 | **0.531 / 0.462** |
| Completion ROC-AUC | 0.814 | **0.824** |
| Dropout ROC-AUC | 0.810 | **0.821** |

Tested and rejected, using CV on the training split:
- **Engineered features** (clicks per active day, assessment-due flag, missed-due flag, late registration) added nothing measurable, so they were left out.
- **Depth-limited forests** shrink the model file but lose accuracy.

## 2. Completion prediction (Pass or Distinction vs Fail or Withdrawn)

Positive rate 47.2%. Threshold 0.5.

| Model | CV ROC-AUC (train) | Test ROC-AUC | PR-AUC | F1 | Precision | Recall | Brier |
|---|---|---|---|---|---|---|---|
| **Hist Gradient Boosting ✓** | **0.814 ± 0.004** | **0.824** | 0.775 | 0.748 | 0.683 | 0.826 | 0.169 |
| Random Forest | 0.811 ± 0.003 | 0.819 | 0.764 | 0.745 | 0.689 | 0.810 | 0.171 |
| Logistic Regression | 0.803 ± 0.003 | 0.818 | 0.760 | 0.740 | 0.699 | 0.786 | 0.172 |

**2014J holdout:** ROC-AUC 0.818, precision 0.703, recall 0.798, F1 0.747. This is no drop on a new cohort.

## 3. Dropout-risk classification (Withdrawn vs the rest)

Positive rate 31.2%. Threshold 0.5.

| Model | CV ROC-AUC (train) | Test ROC-AUC | PR-AUC | F1 | Precision | Recall | Brier |
|---|---|---|---|---|---|---|---|
| **Hist Gradient Boosting ✓** | **0.813 ± 0.006** | **0.821** | 0.739 | 0.653 | 0.668 | 0.639 | 0.159 |
| Random Forest | 0.811 ± 0.005 | 0.820 | 0.736 | 0.645 | 0.715 | 0.587 | 0.150 |
| Logistic Regression | 0.801 ± 0.008 | 0.805 | 0.706 | 0.651 | 0.629 | 0.675 | 0.171 |

**2014J holdout:** ROC-AUC 0.819, precision 0.665, recall 0.666.

Reading the result: at threshold 0.5, about two in three flagged students do withdraw, and the model catches about two in three of all withdrawals, **using only the first 30 days**. Lowering the threshold in Settings catches more at-risk students but adds more false alarms.

## 4. Four-class outcome (Distinction / Fail / Pass / Withdrawn)

Random Forest, class-balanced.

| Setup | Split | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|---|
| Without day-30 score (primary) | test | **0.531** | **0.462** | 0.525 |
| Without day-30 score | 2014J holdout | 0.534 | 0.458 | 0.533 |
| With day-30 score (experimental) | test | 0.553 | 0.490 | 0.545 |
| With day-30 score | 2014J holdout | 0.531 | 0.475 | 0.538 |

Per class (primary model, test split), precision / recall:
- Withdrawn 0.69 / 0.58
- Pass 0.54 / 0.69
- Fail 0.37 / 0.32
- Distinction 0.31 / 0.25

**Accuracy vs balance.** Without class balancing, accuracy rises to about 0.559 (CV), but macro F1 falls to 0.39 because the model mostly stops predicting Fail and Distinction. For early warning, catching minority outcomes matters, so the balanced model is kept.

**Why about 53% is the ceiling here.** After 30 days, Fail vs Pass and Pass vs Distinction depend mostly on later assessments. That is why the two binary tasks (ROC-AUC about 0.82) are the more useful framing for intervention. The previous Colab experiments (RF 0.527, XGBoost 0.577 accuracy with lower macro F1) fit the same picture.

## 5. What drives risk (global SHAP, mean |SHAP| on test sample)

| Rank | Completion model | Dropout model |
|---|---|---|
| 1 | Active days by day 30 | VLE clicks by day 30 |
| 2 | Module | Module |
| 3 | Assessments submitted by day 30 | Assessments submitted by day 30 |
| 4 | VLE clicks by day 30 | Active days by day 30 |
| 5 | Highest education | Studied credits |

Early behaviour (activity, consistency, submitting the first assessment) dominates both models. These are exactly the levers a mentor can act on, and the system suggests actions for them. Demographic factors rank lower and are never turned into "actions".

## 6. Behavioural segmentation (K-Means, k = 4)

Silhouette scores by k:

| k | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Silhouette | 0.52 | 0.46 | 0.53 | 0.55 | 0.51 |

k = 4 is kept for 4 interpretable profiles. Names come from the measured centroids.

| Segment | Share | Active days | Clicks | Early submissions | Withdrawn | Pass + Distinction |
|---|---|---|---|---|---|---|
| Inactive | 19.1% | 0.4 | 2 | 0.03 | **71%** | 10% |
| Active, no early submission | 19.0% | 8.3 | 184 | 0.00 | 31% | 45% |
| Steady | 36.5% | 8.4 | 166 | 1.03 | 22% | 51% |
| Highly engaged | 25.4% | 21.4 | 641 | 1.03 | 15% | **71%** |

"Active, no early submission" and "Steady" have the same activity level. The difference is whether the first assessment was submitted, and it is associated with a 9-point higher withdrawal rate.

## 7. Employability Readiness Index (PS2)

| Measure | Value |
|---|---|
| Students scored | 6,901 (0 invalid values, 0 duplicates) |
| Mean ERI | 48.5 / 100 (median 48.2) |
| Bands | Ready 4.2% · Developing 40.8% · Needs support 55.0% |
| Gaps (component < 50) | Technical 3,399 · Communication 3,329 · Practical 3,015 · Learning 2,815 · Alignment 2,536 students |
| Lowest average component | Career-focus alignment, 39.7 (others about 50) |
| Weight sensitivity (±50%, 200 runs) | mean Spearman ρ 0.963 (min 0.889); 90.2% keep the same band |
| Cronbach's α across components | ≈ 0, so the components are independent and the index is formative |

**Job-role audit:** 5-fold CV accuracy is 8.3% for Logistic Regression and 8.5% for Random Forest, against 9.1% for the majority class and 8.3% for a random guess across 12 roles. Job role is **not predictable** from PS2, so no job-role classifier is offered (details in [ANALYSIS.md](ANALYSIS.md) §3).

## 8. Honest limitations

- The ERI weights are expert-set and documented. Neither dataset has employment outcomes, so the ERI is a screening aid until it is validated against placements.
- OULAD and PS2 cover different people. Combined readiness needs both kinds of data for the same student.
- Probabilities come from class-balanced models. Brier scores are reported, but no calibration step is applied.
- The day-30 score's availability by day 30 is unverified, so the score model stays experimental.
- No fairness audit across demographic groups has been done yet. It is recommended before any deployment.
