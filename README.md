# EduScope AI: student engagement, course completion and employability readiness

One website, two datasets:
- **Learning analytics (OULAD):** course outcome, **completion** and **dropout-risk** prediction from first-30-day behaviour, model comparison, **SHAP** explanations with suggested interventions, **behavioural segmentation**, rule- or model-based early warning, and a learning-readiness score.
- **Employability (PS2 dataset):** a transparent **Employability Readiness Index** (5 components, bands, recommendations), a data audit, and a **Readiness Assessment** that combines a student's skills profile with their learning behaviour.

**Measured results on the real data: [RESULTS.md](RESULTS.md)**

| Task (first 30 days only) | Model | Test ROC-AUC | Holdout 2014J |
|---|---|---|---|
| Course completion | Hist Gradient Boosting | **0.824** | 0.818 |
| Dropout risk | Hist Gradient Boosting | **0.821** | 0.819 |
| 4-class outcome | Random Forest (balanced) | accuracy 0.531, macro F1 0.462 | accuracy 0.534 |

| Overview | Risk prediction with SHAP | Readiness assessment |
|---|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Risk prediction](docs/screenshots/risk_prediction.png) | ![Readiness assessment](docs/screenshots/readiness_assessment.png) |
| **Learner segments** | **Employability readiness** | **Model performance** |
| ![Segments](docs/screenshots/segments.png) | ![Employability](docs/screenshots/employ.png) | ![Model performance](docs/screenshots/model.png) |

See **[ANALYSIS.md](ANALYSIS.md)** for what was already done, what was missing and what was added. It also covers an important finding: the PS2 "Suggested Job Role" label is not predictable (accuracy at chance level).

The single-file frontend (`index.html`) talks to a Flask + scikit-learn backend. Flask also serves the page, so one command runs everything.

## Windows setup (PowerShell)
```
cd eduscope-ai
python -m venv .venv
.venv\Scripts\activate
pip install -r backend\requirements.txt
python backend\train_model.py
python backend\app.py
```
Open http://localhost:5000. Run tests: `python -m unittest discover -s tests -v`.

You can also open `index.html` directly; it then calls http://localhost:5000 (change under Settings).

Both datasets are included in `backend/data/` (sources and licence in [DATA_SOURCES.md](backend/data/DATA_SOURCES.md)). Training takes about 2 minutes and writes the models to `backend/models/` (about 190 MB, not committed). The Employability pages work even before OULAD data is added: run `train_model.py` once to compute the audit and sensitivity check.

## Building OULAD features from raw data
Download the OULAD (CC-BY 4.0) from https://analyse.kmi.open.ac.uk/open_dataset and unzip the CSVs into `backend/data/raw/`, then run `python backend/build_oulad_features.py`. It uses only events before day 30 (pre-start activity counts), excludes banked assessments, writes 0 for no activity and leaves the score empty when unknown.

## What `train_model.py` does
**Employability (PS2):** validates the data, scores every student with the ERI, runs a ±50% weight-sensitivity check, and audits whether job role is predictable. Output: `employability_metrics.json`.

**Completion and dropout risk:** for each task, Logistic Regression, Random Forest and Hist Gradient Boosting are compared by 5-fold CV ROC-AUC on the training split. The best is reported on the untouched test split and a presentation holdout, with SHAP global importance. Output: `risk_completion.joblib`, `risk_dropout.joblib`.

**Segmentation:** K-Means (k=4) on early engagement, giving the profiles Inactive / Low engagement / Steady / Highly engaged. Output: `segments.joblib`.

**4-class outcome model (original):**
Validates the CSV, trains Random Forests once (no search at startup), and writes `backend/models/*.joblib` and `metrics.json`, all measured on held-out data:
- **primary**: day-30 features *without* `average_score_by_day30` (score availability by day 30 is unverified).
- **with_score**: experimental variant including the score; missing scores stay NaN and are median-imputed inside the pipeline.
- Each is evaluated on a stratified 80/20 split (seed 42) and on a course-presentation holdout (latest presentation held out). Fixed settings: 300 trees, min_samples_leaf=2, balanced_subsample. These are not your tuned Colab parameters; edit `build_pipeline` to use them.
- Never inputs: `final_result`, `id_student`, and `code_presentation` (a cohort label that would undermine the holdout). `code_module`, demographics and day-30 engagement are used.
- Your Colab numbers (RF 52.8% / XGBoost 57.3%) are historical; the app shows the freshly measured ones. XGBoost is not required.

## Colab artifact
To use your own model, save `joblib.dump({"pipeline": pipe, "features": [...], "labels": [...], "uses_score": False, "version": "my-v1"}, "rf_day30_primary.joblib")` from Colab with the same scikit-learn version and copy it to `backend/models/`.

## API
| Endpoint | Purpose |
|---|---|
| GET /api/health | server, dataset, loaded models |
| GET /api/dataset/summary | counts, outcomes, engagement means |
| POST /api/dataset/upload | CSV (form field `file`), validated, replaces dataset |
| GET /api/students | `page, page_size, q, module, presentation, outcome, sort, order` |
| GET /api/students/all | all records (used by the frontend) |
| POST /api/predict | one record JSON (+ optional `use_score`) |
| POST /api/predict/batch | `{"records":[...],"use_score":false}` |
| GET /api/model/metrics | measured metrics, per-class, confusion matrices |
| GET /api/analytics/outcomes, /engagement | outcome and engagement summaries |
| GET /api/early-warning | rule flags (`active_days_threshold`), or `mode=model&risk_threshold=0.5` for dropout-model flags |
| POST /api/predict/risk | one record → completion and dropout probability, SHAP factors, suggested actions, segment, learning readiness |
| GET /api/segments | learner segments with behaviour means, outcome mix and silhouette scores |
| GET /api/employability/summary | ERI distribution, bands, components, career-area breakdown, methodology, audit |
| GET /api/employability/students | `page, page_size, band, career, sort, order` |
| GET /api/employability/student/<id> | one PS2 student with component scores and recommendations |
| POST /api/employability/assess | `{"skills": {...}, "learning": {...} or "oulad_key": "AAA|2013J|123", "w_learning": 0.4}` → combined readiness |
| GET /api/employability/options, /methodology, /export.csv | form choices, documented rules, scored CSV |
| POST /api/employability/upload | replace PS2 dataset (form field `file`) |

Sample request:
```
$b = @{code_module="AAA";gender="M";region="East Anglian Region";highest_education="HE Qualification";imd_band="20-30%";age_band="0-35";disability="N";num_of_prev_attempts=0;studied_credits=60;days_before_start_registered=30;clicks_by_day30=120;active_days_by_day30=9;assessments_submitted_by_day30=1} | ConvertTo-Json
Invoke-RestMethod http://localhost:5000/api/predict -Method Post -ContentType application/json -Body $b
```
Probabilities are model-estimated, not calibrated. The early warning rule is a documented screening threshold, not a model or validated probability.

## Troubleshooting
- "Backend: offline": start `python backend\app.py`; click the status button to retry.
- 503 "Model not loaded": run `train_model.py` first.
- 409 "No dataset": copy the CSV into `backend\data\` or upload it in Data Management.
- Model load error after copying from Colab: match the scikit-learn version.
- Port busy: `$env:PORT=5001; python backend\app.py` and update the API URL in Settings.

## Limitations
Random-split results do not prove generalization to new presentations (see holdout). Classes are imbalanced. Predictions support, not replace, advisor judgment. Neither OULAD nor PS2 contains employment outcomes, so the ERI is a documented, expert-weighted screening index. It is not a validated predictor of employment. OULAD and PS2 cover different people, so combined readiness needs both kinds of data for the same student. SHAP explains the model, not causes.
