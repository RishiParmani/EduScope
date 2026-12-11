"""Shared feature definitions, dataset/record validation and pipeline construction."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
LABELS = ["Distinction", "Fail", "Pass", "Withdrawn"]
REQUIRED_COLS = ["code_module", "code_presentation", "id_student", "gender", "region", "highest_education", "imd_band", "age_band",
                 "num_of_prev_attempts", "studied_credits", "disability", "days_before_start_registered", "clicks_by_day30",
                 "active_days_by_day30", "assessments_submitted_by_day30", "average_score_by_day30", "final_result"]
NUM = ["num_of_prev_attempts", "studied_credits", "days_before_start_registered", "clicks_by_day30",
       "active_days_by_day30", "assessments_submitted_by_day30"]
CAT = ["code_module", "gender", "region", "highest_education", "imd_band", "age_band", "disability"]
SCORE = "average_score_by_day30"  # availability by day 30 is unverified -> optional, off in the primary model
SUB = "assessments_submitted_by_day30"
TEXT = CAT + ["code_presentation", "final_result"]
NUMERIC_COLS = NUM + [SCORE, "id_student"]
# Not model inputs: final_result (target), id_student (identifier), code_presentation (cohort label; keeps holdout fair).


def feature_list(use_score):
    return CAT + NUM + ([SCORE] if use_score else [])


def validate_df(df):
    miss = [c for c in REQUIRED_COLS if c not in df.columns]
    if miss:
        raise ValueError("Missing required columns: " + ", ".join(miss))
    if df.empty:
        raise ValueError("The file has no rows.")
    df = df.copy()
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")  # unparseable -> NaN (never 0)
    # The audited file leaves the submission count empty when a student submitted nothing by day 30 (half of them later
    # withdraw), so empty means 0. Median imputation would wrongly turn "no submission" into "1 submitted".
    # The score stays NaN: no submission means no score, which is unknown, not zero.
    df[SUB] = df[SUB].fillna(0)
    for c in TEXT:
        df[c] = df[c].where(df[c].isna(), df[c].astype(str).str.strip()).replace("", np.nan)
    bad = int((~df["final_result"].isin(LABELS)).sum())
    if bad:
        raise ValueError(f"{bad} rows have final_result outside {LABELS}.")
    mv = {c: int(n) for c, n in df.isna().sum().items() if n}
    dup = int(df.duplicated(["code_module", "code_presentation", "id_student"]).sum())
    return df, {"rows": len(df), "cols": len(df.columns), "dup": dup, "mv": mv, "bad": bad, "h": list(df.columns)}


def validate_record(rec, feats):
    if not isinstance(rec, dict):
        return None, ["record must be a JSON object"]
    out, errs = {}, []
    for f in feats:
        if f not in rec:
            errs.append(f"missing field: {f}")
            continue
        v = rec[f]
        if f in CAT:
            out[f] = np.nan if v is None or v == "" else str(v)
            continue
        if v is None or v == "":
            out[f] = 0.0 if f == SUB else np.nan  # no submission recorded = 0; other gaps are imputed in the pipeline
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            errs.append(f"{f} must be numeric")
            continue
        if not np.isfinite(x) or x < 0 or (f == SCORE and x > 100):
            errs.append(f"{f} is out of range")
            continue
        out[f] = x
    return out, errs


def to_frame(clean, feats):
    X = pd.DataFrame(clean, columns=feats)
    for c in CAT:
        if c in X:
            X[c] = X[c].astype(object)
    return X


def build_pipeline(feats, n_estimators=300):
    num = [f for f in feats if f in NUM or f == SCORE]
    cat = [f for f in feats if f in CAT]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    rf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=2, class_weight="balanced_subsample",
                                random_state=SEED, n_jobs=-1)
    return Pipeline([("pre", pre), ("rf", rf)])


# ---------- Binary tasks from the architecture slide: completion prediction and dropout-risk classification ----------
TASKS = {
    "completion": {"label": "Course completion (Pass or Distinction)", "positive": ["Pass", "Distinction"]},
    "dropout": {"label": "Dropout risk (Withdrawn)", "positive": ["Withdrawn"]},
}
CANDIDATES = ["logistic_regression", "random_forest", "hist_gradient_boosting"]
SEGMENT_FEATS = ["clicks_by_day30", "active_days_by_day30", "assessments_submitted_by_day30"]


def task_target(df, task):
    return df["final_result"].isin(TASKS[task]["positive"]).astype(int)


def build_binary(feats, kind, n_estimators=300):
    """Candidate binary classifiers sharing one preprocessing recipe (dense one-hot so every model and SHAP can use it)."""
    num = [f for f in feats if f in NUM or f == SCORE]
    cat = [f for f in feats if f in CAT]
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if kind == "logistic_regression" else [])
    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])
    if kind == "logistic_regression":
        m = LogisticRegression(max_iter=3000, class_weight="balanced")
    elif kind == "random_forest":
        m = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=3, class_weight="balanced_subsample",
                                   random_state=SEED, n_jobs=-1)
    elif kind == "hist_gradient_boosting":
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight="balanced", random_state=SEED)
    else:
        raise ValueError(kind)
    return Pipeline([("pre", pre), ("clf", m)])


def segment_matrix(df):
    """Behavioural segmentation inputs: log clicks, active days, early submissions (missing -> 0 activity)."""
    X = df[SEGMENT_FEATS].astype(float).fillna(0).copy()
    X["clicks_by_day30"] = np.log1p(X["clicks_by_day30"].clip(lower=0))
    return X.values
