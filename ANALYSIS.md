# EduScope AI: project analysis (what was done, what was missing, what was added)

Project: *Predictive Student Engagement, Course Completion and Employability Readiness Model* (OULAD + PS2).
This document maps the project deck's objectives and research gaps to the code, as of this repository.

## 1. Starting point (baseline commit)

| Area | Status in the baseline |
|---|---|
| Data | Expects a processed file `oulad_day30_features_audited.csv` (made in Colab). No code to build it from raw OULAD. |
| Model | One 4-class Random Forest (Distinction/Fail/Pass/Withdrawn) on day-30 features, with and without the day-30 score. Stratified and course-presentation holdout evaluation. |
| Dashboard | Overview, Student Explorer, Early Warning (rule: active days < 5), Predictions, Engagement, Course analytics, Model Performance, Reports, Data Management. |
| Explainability | Placeholder text: "Feature explanations: Coming soon". |
| Segmentation | None. |
| Dropout / completion as separate tasks | None. Only the 4-class outcome. |
| Employability | None. README states: "OULAD has no employment labels, so nothing here predicts employability." |
| Tests | 10 integration tests on a synthetic fixture. |

## 2. Gap analysis against the project objectives

| # | Objective (deck) | Baseline | Gap |
|---|---|---|---|
| 1 | Analyse and engineer student behaviour | Partial: day-30 aggregates, built outside the repo | Reproducible feature building from raw OULAD |
| 2 | Identify and segment learner patterns | Missing | Behavioural segmentation into learner profiles |
| 3 | Predict course completion, disengagement and dropout, and compare models | Partial: one 4-class RF | Binary completion and dropout models; compare several algorithms |
| 4 | Explainable AI (SHAP) and early-warning framework | Missing (rule-only warning, no SHAP) | SHAP explanations; model-based early warning; prediction-to-intervention |
| 5 | Employability Readiness Indicator | Missing | Whole objective, using the provided PS2 dataset |
| Arch. | Completion prediction, Dropout risk classification, Employability readiness score (system architecture slide) | 0 of 3 as specified | All three |

## 3. Key finding about the PS2 dataset (read before presenting)

`PS2_Dataset.csv` has 6,901 students, 20 columns, no missing values and no duplicates. Its only label is **"Suggested Job Role"** (12 roles).

- 5-fold cross-validated accuracy for predicting job role: **Logistic Regression 8.3%, Random Forest 8.5%**. The **majority-class baseline is 9.1%** and a random guess is 8.3%.
- Chi-square tests show no feature associated with job role except a marginal one (`certification`, p ≈ 0.01, which is expected by chance across 19 tests).
- The numeric skills are essentially uncorrelated with each other (max |r| ≈ 0.03). Every category is almost uniformly distributed.

**Conclusion:** the job-role label cannot be predicted from these features, and the data behaves as if it were randomly generated. A "job role prediction" model on this dataset would be no better than guessing, so the system does **not** offer one. The audit is recomputed by `train_model.py` and shown on the Employability page, so the claim is reproducible. This is worth stating openly in the report: it is a data-quality finding, not a failure of the method.

There is also **no readiness or placement label** in either dataset, so employability readiness cannot be a supervised model. It is built as a transparent, documented index instead (next section).

## 4. What was implemented

### 4.1 Employability Readiness Index (ERI): objective 5
`backend/employability.py`, pages **Employability Readiness** and **Readiness Assessment**.

| Component | Weight | Indicators (PS2) |
|---|---|---|
| Technical skills | 30% | coding skills (1–9), logical quotient (1–9) |
| Practical exposure | 20% | hackathons (0–6), extra courses |
| Communication and teamwork | 20% | public speaking, reading/writing, worked in teams |
| Learning agility | 15% | self-learning, memory capability, takes input from seniors |
| Career focus alignment | 15% | do the certification and workshop match the stated career area? (documented mapping) |

- Bands: **Ready ≥ 70**, **Developing 50–69**, **Needs support < 50**. Percentile within the cohort is shown alongside.
- **Not scored on purpose:** introvert, book preferences, hard/smart worker, management/technical, company type, interested subject. These are personality or preference, not readiness. Scoring them would add bias.
- **Recommendations:** every component below 50 produces specific actions. Career alignment suggests matching certifications and workshops.
- **Robustness:** each weight was perturbed by up to ±50% in 200 runs. Rankings stay stable: mean Spearman ρ = 0.963 (min 0.889), and 90% of students keep the same band.
- Cronbach's α across components ≈ 0. The components are independent in this data, so the ERI is a **formative** index (each part adds distinct information), not a measure of one latent trait.

### 4.2 Bridging OULAD and PS2: learning-based readiness
OULAD and PS2 describe **different people with no shared key**, so they cannot be joined row by row. The system links them at the *framework* level:

- **Learning readiness (0–100)** for every OULAD record: achievement 35% (historical result, or the model's completion probability for an in-progress student), consistency 25% (active days / 30), activity 20% (log clicks vs the cohort's 95th percentile), diligence 20% (early submissions, plus score if known).
- **Combined employability readiness** = w × learning readiness + (1 − w) × skills ERI. The default is w = 0.4, adjustable per assessment. The Readiness Assessment page computes it for one student, using a skills profile plus either an OULAD record or manually entered behaviour. This is how Cloud Counselage could score its own learners, who would have both kinds of data.

### 4.3 Completion and dropout-risk models with model comparison: objective 3
`train_model.train_binary`
- Tasks: **completion** (Pass or Distinction vs Fail or Withdrawn) and **dropout** (Withdrawn vs the rest), on primary day-30 features (no score).
- Candidates: Logistic Regression, Random Forest, Hist Gradient Boosting, all class-balanced. The best is chosen by **5-fold CV ROC-AUC on the training split only**, then reported once on the untouched 20% test split and on a course-presentation holdout. Metrics: ROC-AUC, PR-AUC, F1, precision, recall and Brier score (calibration).

### 4.4 SHAP explanations and intervention suggestions: objective 4, research gaps 5–6
`backend/explain.py`
- TreeExplainer (RF/HGB) or LinearExplainer (LR). One-hot columns are aggregated back to the original features.
- Per student: top factors (raises or lowers risk) and **suggested next steps for actionable behaviours only** (active days, clicks, submissions, workload, late registration). Demographic factors are shown for transparency and never turned into "actions".
- Global mean |SHAP| importance per task on Model Performance.
- Available from: the Student Explorer drawer ("Explain risk"), Risk Predictions, and Readiness Assessment.

### 4.5 Behavioural segmentation: objective 2
K-Means (k = 4) on standardised log clicks, active days and early submissions. Segments are named by centroid rank: **Inactive, Low engagement, Steady, Highly engaged**. Silhouette scores are reported for k = 2–6. The **Learner Segments** page shows the size, behaviour, historical outcome mix and a suggested approach for each segment.

### 4.6 Model-based early warning
The Early Warning page can switch between the original rule (active days < threshold) and **model dropout probability ≥ threshold** (default 0.5, set in Settings). The Explorer and the review queue show dropout risk and segment.

### 4.7 Reproducible OULAD features: objective 1
`backend/build_oulad_features.py` builds the exact app input from the 7 raw OULAD tables. It uses only events dated before day 30, excludes banked assessments, treats no activity as 0 and an unknown score as missing, and streams the 10M-row `studentVle` in chunks. It is tested on a hand-checked mini dataset.

### 4.8 Quality
- 21 tests (10 original, 11 new): ERI arithmetic, vectorised vs per-record agreement, input validation, the job-role audit, the risk API with SHAP, segments, assessment combining, and the feature builder.
- GitHub Actions workflow runs the tests on every push.

### 4.9 Real-data run and accuracy improvements
Trained and evaluated on the real `oulad_day30_features_audited.csv` (32,593 records). Full numbers are in [RESULTS.md](RESULTS.md).
- **Data fix:** empty `assessments_submitted_by_day30` means *no submission* (50% of those students withdraw), not "unknown". Median imputation had turned it into "1 submitted". Reading it as 0 improved every model: 4-class accuracy 0.517 → 0.531, completion ROC-AUC 0.814 → 0.824, dropout 0.810 → 0.821, confirmed on the 2014J holdout.
- **Model selection:** Hist Gradient Boosting won both binary tasks on CV. Engineered features and depth-limited forests were tested and rejected because they gave no gain.
- **Segment names now follow the measured centroids:** the real data shows a distinct "Active, no early submission" group (same activity as "Steady", 9 points more withdrawals).
- **Practicality:** the 4-class forests are saved compressed (350 MB → 91 MB each), and the experimental score model loads only when first used.

## 5. What is still necessary (recommended next steps)

1. ~~Run on the real OULAD data~~: done (§4.9, RESULTS.md).
2. **Validate the ERI against outcomes.** Collect placement or internship results for a cohort, ideally Cloud Counselage learners with both learning and skills data, then (a) check the ERI's correlation and AUC against placement, and (b) learn the weights from data. Until then the ERI is a structured screening aid.
3. **Use a richer employability dataset.** PS2 appears synthetic (see §3). Real records of certifications, internships, projects and employer feedback (the gaps listed on the deck's "What OULAD does not provide" slide) would make the indicator meaningful.
4. **Dynamic behaviour (research gap 3):** add weekly click trends and multiple cut-offs (day 14/30/60) to measure the early-warning vs accuracy trade-off.
5. **Calibration and thresholds:** calibrate dropout probabilities (isotonic/Platt) and choose the alert threshold from mentor capacity (precision at top-k).
6. **Fairness audit:** compare recall and false-positive rates across gender, age band, disability and IMD band before deployment.
7. **Deployment hygiene:** authentication and roles (mentor/admin), server-side storage of review notes (currently in the browser's localStorage), and pinning library versions for model portability.
