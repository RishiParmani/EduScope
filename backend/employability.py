"""Employability Readiness Index (ERI) on the PS2 skills/career dataset, plus the learning-readiness bridge to OULAD.

Why an index and not a classifier: PS2 has no readiness or placement label, and its only label ("Suggested Job Role")
is not predictable from the features (see audit_job_role). The ERI is therefore a transparent, formative composite:
every input, weight and band threshold is documented here and returned by the API, so it can be reviewed and changed.
It is a structured screening view for mentors, not a validated prediction of employment.
"""
import numpy as np, pandas as pd

SEED = 42

# Canonical column names (PS2 headers have stray spaces and question marks; see normalise_columns).
PS2_COLS = {
    "Logical quotient rating": "logical_quotient", "hackathons": "hackathons", "coding skills rating": "coding_skills",
    "public speaking points": "public_speaking", "self-learning capability?": "self_learning", "Extra-courses did": "extra_courses",
    "certifications": "certification", "workshops": "workshop", "reading and writing skills": "reading_writing",
    "memory capability score": "memory", "Interested subjects": "interested_subject", "interested career area": "career_area",
    "Type of company want to settle in?": "company_type", "Taken inputs from seniors or elders": "seniors_input",
    "Interested Type of Books": "books", "Management or Technical": "mgmt_or_tech", "hard/smart worker": "work_style",
    "worked in teams ever?": "teamwork", "Introvert": "introvert", "Suggested Job Role": "job_role"}
LEVEL = {"poor": 0.0, "medium": 0.5, "excellent": 1.0}
YES = {"yes": 1.0, "no": 0.0}

# Each component: weight and its indicators as (field, normaliser, weight inside the component).
COMPONENTS = {
    "technical": {"label": "Technical skills", "weight": 0.30, "items": [("coding_skills", "r19", 0.6), ("logical_quotient", "r19", 0.4)],
                  "why": "Coding and logical reasoning ratings."},
    "practical": {"label": "Practical exposure", "weight": 0.20, "items": [("hackathons", "h06", 0.6), ("extra_courses", "yn", 0.4)],
                  "why": "Hackathons attended and extra courses completed."},
    "communication": {"label": "Communication and teamwork", "weight": 0.20,
                      "items": [("public_speaking", "r19", 0.4), ("reading_writing", "lvl", 0.35), ("teamwork", "yn", 0.25)],
                      "why": "Public speaking, reading/writing and team experience."},
    "learning": {"label": "Learning agility", "weight": 0.15, "items": [("self_learning", "yn", 0.5), ("memory", "lvl", 0.25), ("seniors_input", "yn", 0.25)],
                 "why": "Self-learning, memory capability and seeking guidance."},
    "alignment": {"label": "Career focus alignment", "weight": 0.15, "items": [("alignment", "raw", 1.0)],
                  "why": "Whether the certification and workshop match the stated career area."},
}
# Deliberately excluded: introvert, books, hard/smart worker, management/technical, company type, interested subject.
# They describe personality or preference, not readiness, and scoring them would penalise people for who they are.
EXCLUDED = ["introvert", "books", "work_style", "mgmt_or_tech", "company_type", "interested_subject", "job_role"]
BANDS = [(70, "Ready"), (50, "Developing"), (0, "Needs support")]

# Which certifications / workshops support which career area (documented domain mapping, editable).
CAREER_SKILLS = {
    "developer": {"cert": {"app development", "full stack", "python", "r programming", "shell programming"},
                  "ws": {"web technologies", "game development", "system designing", "testing"}},
    "system developer": {"cert": {"shell programming", "distro making", "python", "full stack", "app development"},
                         "ws": {"system designing", "cloud computing", "database security"}},
    "security": {"cert": {"information security", "shell programming", "distro making"}, "ws": {"hacking", "database security"}},
    "testing": {"cert": {"python", "shell programming", "app development", "full stack"}, "ws": {"testing", "web technologies"}},
    "cloud computing": {"cert": {"hadoop", "shell programming", "python", "distro making"}, "ws": {"cloud computing", "system designing", "database security"}},
    "Business process analyst": {"cert": {"r programming", "machine learning", "python", "hadoop"}, "ws": {"data science", "system designing"}},
}
REQUIRED = [c for c in PS2_COLS.values() if c != "job_role"]
NUMERIC = {"logical_quotient": (1, 9), "coding_skills": (1, 9), "public_speaking": (1, 9), "hackathons": (0, 6)}

ACTIONS = {
    "technical": ["Practise coding problems weekly (e.g. 3 timed problems) and build one small project end to end.",
                  "Strengthen logical reasoning with aptitude practice sets before placement season."],
    "practical": ["Join at least one hackathon or open-source contribution this term.",
                  "Complete a short applied course with a graded project in the target career area."],
    "communication": ["Present work in class or a club meetup; ask for structured feedback on clarity.",
                      "Take on a team project to build collaboration evidence for interviews."],
    "learning": ["Set a self-study plan with weekly goals and track progress.",
                 "Book a session with a mentor or senior to review the plan."],
    "alignment": ["Pick a certification or workshop that matches the stated career area: {suggest}."],
}


def normalise_columns(df):
    m = {k.strip().lower(): v for k, v in PS2_COLS.items()}
    return df.rename(columns={c: m.get(str(c).strip().lower(), str(c).strip()) for c in df.columns})


def validate_ps2(df):
    df = normalise_columns(df)
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError("Missing required PS2 columns: " + ", ".join(miss))
    if df.empty:
        raise ValueError("The file has no rows.")
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    for c in ("self_learning", "extra_courses", "seniors_input", "teamwork", "introvert", "reading_writing", "memory"):
        df[c] = df[c].str.lower()
    for c, (lo, hi) in NUMERIC.items():
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = int(sum(((df[c] < lo) | (df[c] > hi) | df[c].isna()).sum() for c, (lo, hi) in NUMERIC.items()))
    bad += int((~df.reading_writing.isin(LEVEL)).sum() + (~df.memory.isin(LEVEL)).sum())
    bad += int(sum((~df[c].isin(YES)).sum() for c in ("self_learning", "extra_courses", "seniors_input", "teamwork")))
    return df, {"rows": len(df), "cols": len(df.columns), "invalid_values": bad, "duplicates": int(df.duplicated().sum())}


def alignment(career, cert, ws):
    m = CAREER_SKILLS.get(career)
    if not m:
        return 0.5  # unknown career area: neutral, not penalised
    return 0.5 * (cert in m["cert"]) + 0.5 * (ws in m["ws"])


def _norm(v, kind):
    if kind == "r19":
        return (float(v) - 1) / 8
    if kind == "h06":
        return min(float(v), 6) / 6
    if kind == "yn":
        return YES[str(v).lower()]
    if kind == "lvl":
        return LEVEL[str(v).lower()]
    return float(v)


def validate_skill_record(r):
    errs = []
    if not isinstance(r, dict):
        return ["record must be a JSON object"]
    for c, (lo, hi) in NUMERIC.items():
        try:
            x = float(r.get(c))
            if not lo <= x <= hi:
                errs.append(f"{c} must be between {lo} and {hi}")
        except (TypeError, ValueError):
            errs.append(f"{c} must be a number between {lo} and {hi}")
    for c in ("self_learning", "extra_courses", "seniors_input", "teamwork"):
        if str(r.get(c, "")).lower() not in YES:
            errs.append(f"{c} must be yes or no")
    for c in ("reading_writing", "memory"):
        if str(r.get(c, "")).lower() not in LEVEL:
            errs.append(f"{c} must be poor, medium or excellent")
    for c in ("career_area", "certification", "workshop"):
        if not str(r.get(c, "")).strip():
            errs.append(f"{c} is required")
    return errs


def band(score):
    return next(lbl for t, lbl in BANDS if score >= t)


def suggest_for(career):
    m = CAREER_SKILLS.get(career)
    return ", ".join(sorted(m["cert"])[:2] + sorted(m["ws"])[:1]) if m else "one aligned to your goal"


def score_record(r, weights=None):
    """Score one validated record. Returns overall ERI (0-100), band, component scores and recommendations."""
    w = {k: c["weight"] for k, c in COMPONENTS.items()}
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in w and float(v) >= 0})
    tot = sum(w.values()) or 1
    r = {**r, "alignment": alignment(r.get("career_area"), r.get("certification"), r.get("workshop"))}
    comps = {}
    for k, c in COMPONENTS.items():
        comps[k] = 100 * sum(iw * _norm(r[f], kind) for f, kind, iw in c["items"]) / sum(iw for *_, iw in c["items"])
    eri = sum(w[k] * comps[k] for k in comps) / tot
    gaps = sorted([k for k in comps if comps[k] < 50], key=lambda k: comps[k])
    recs = []
    for k in gaps:
        for a in ACTIONS[k][:1 if len(gaps) > 2 else 2]:
            recs.append({"component": COMPONENTS[k]["label"], "action": a.format(suggest=suggest_for(r.get("career_area")))})
    strengths = [COMPONENTS[k]["label"] for k in sorted(comps, key=lambda k: -comps[k]) if comps[k] >= 70][:2]
    return {"eri": round(eri, 2), "band": band(eri), "components": {k: round(v, 2) for k, v in comps.items()},
            "weights": {k: w[k] / tot for k in w}, "gaps": [COMPONENTS[k]["label"] for k in gaps], "strengths": strengths,
            "recommendations": recs}


def score_frame(df, weights=None):
    """Vectorised ERI for a validated PS2 frame (same maths as score_record)."""
    w = {k: c["weight"] for k, c in COMPONENTS.items()}
    if weights:
        w.update(weights)
    tot = sum(w.values())
    d = df.copy()
    d["alignment"] = [alignment(a, b, c) for a, b, c in zip(d.career_area, d.certification, d.workshop)]
    nv = {"r19": lambda s: (s - 1) / 8, "h06": lambda s: s.clip(upper=6) / 6, "yn": lambda s: s.map(YES),
          "lvl": lambda s: s.map(LEVEL), "raw": lambda s: s.astype(float)}
    out = pd.DataFrame(index=d.index)
    for k, c in COMPONENTS.items():
        out[k] = 100 * sum(iw * nv[kind](d[f]) for f, kind, iw in c["items"]) / sum(iw for *_, iw in c["items"])
    out["eri"] = sum(w[k] * out[k] for k in COMPONENTS) / tot
    out["band"] = out.eri.map(band)
    return out


def sensitivity(df, n=200, spread=0.5):
    """How stable is the ranking if each weight is perturbed by up to +/-spread? Mean Spearman rho vs the default ranking."""
    base = score_frame(df).eri.rank()
    rng = np.random.default_rng(SEED)
    rhos, band_agree = [], []
    base_band = score_frame(df).band
    for _ in range(n):
        w = {k: c["weight"] * rng.uniform(1 - spread, 1 + spread) for k, c in COMPONENTS.items()}
        s = score_frame(df, w)
        rhos.append(float(np.corrcoef(base, s.eri.rank())[0, 1]))
        band_agree.append(float((s.band == base_band).mean()))
    return {"perturbations": n, "weight_spread": spread, "mean_spearman": float(np.mean(rhos)), "min_spearman": float(np.min(rhos)),
            "mean_band_agreement": float(np.mean(band_agree))}


def cronbach_alpha(items):
    items = items.dropna()
    k = items.shape[1]
    var_sum = items.var(ddof=1).sum()
    total = items.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - var_sum / total)) if total else None


def audit_job_role(df):
    """Can the features predict 'Suggested Job Role'? Cross-validated accuracy vs majority and chance baselines."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    if "job_role" not in df or df.job_role.nunique() < 2:
        return None
    X, y = df[REQUIRED], df.job_role
    num = list(NUMERIC)
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
    folds = int(min(5, y.value_counts().min()))
    if folds < 2:
        return None
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    res = {}
    for name, m in (("Logistic Regression", LogisticRegression(max_iter=2000)),
                    ("Random Forest", RandomForestClassifier(200, min_samples_leaf=2, random_state=SEED, n_jobs=-1))):
        s = cross_val_score(Pipeline([("p", pre), ("m", m)]), X, y, cv=cv, scoring="accuracy")
        res[name] = {"mean_accuracy": float(s.mean()), "std": float(s.std())}
    from scipy.stats import chi2_contingency
    assoc = {}
    for c in X.columns:
        _, p, _, _ = chi2_contingency(pd.crosstab(X[c], y))
        assoc[c] = float(p)
    num_corr = X[num].corr().abs().values
    maj, chance = float(y.value_counts(normalize=True).max()), 1 / y.nunique()
    best = max(v["mean_accuracy"] for v in res.values())
    return {"classes": int(y.nunique()), "cv_folds": folds, "models": res, "majority_baseline": maj, "chance": chance,
            "chi2_p_values": assoc, "features_with_p_below_0_05": sorted(k for k, p in assoc.items() if p < 0.05),
            "max_abs_correlation_between_numeric_skills": float(np.max(num_corr - np.eye(len(num)))),
            "predictable": bool(best > maj + 0.02),
            "conclusion": ("Job role is predictable above the majority baseline." if best > maj + 0.02 else
                           "Job role is NOT predictable: cross-validated accuracy is at chance level, so no job-role "
                           "classifier is offered. The label appears unrelated to the features (possibly synthetic).")}


# ---------- OULAD learning-readiness bridge ----------
ACH = {"Distinction": 1.0, "Pass": 0.8, "Fail": 0.3, "Withdrawn": 0.0}
LR_WEIGHTS = {"achievement": 0.35, "consistency": 0.25, "activity": 0.20, "diligence": 0.20}


def learning_readiness(rec, ref, completion_prob=None):
    """Learning-based readiness (0-100) from OULAD-style behaviour. ref holds dataset reference points (p95 clicks, p90 submissions).
    achievement = completion probability from the model when given (in-progress student), else the historical outcome."""
    def f(v, d=0.0):
        try:
            x = float(v)
            return d if np.isnan(x) else x
        except (TypeError, ValueError):
            return d
    cons = min(f(rec.get("active_days_by_day30")) / 30, 1)
    act = min(np.log1p(f(rec.get("clicks_by_day30"))) / np.log1p(max(ref["p95_clicks"], 1)), 1)
    sub = min(f(rec.get("assessments_submitted_by_day30")) / max(ref["p90_submissions"], 1), 1)
    sc = rec.get("average_score_by_day30")
    dil = sub if sc is None or (isinstance(sc, float) and np.isnan(sc)) else 0.5 * sub + 0.5 * min(f(sc) / 100, 1)
    if completion_prob is not None:
        ach, src = float(completion_prob), "model-estimated completion probability"
    elif rec.get("final_result") in ACH:
        ach, src = ACH[rec["final_result"]], "historical final result"
    else:
        ach, src = None, "not available"
    parts = {"consistency": cons, "activity": act, "diligence": dil}
    w = dict(LR_WEIGHTS)
    if ach is None:
        w.pop("achievement")
    else:
        parts["achievement"] = ach
    score = 100 * sum(w[k] * parts[k] for k in w) / sum(w.values())
    return {"score": round(score, 2), "band": band(score), "components": {k: round(100 * v, 2) for k, v in parts.items()},
            "weights": {k: v / sum(w.values()) for k, v in w.items()}, "achievement_source": src}


def learning_reference(df):
    return {"p95_clicks": float(np.nanpercentile(df.clicks_by_day30, 95)),
            "p90_submissions": float(max(1, np.nanpercentile(df.assessments_submitted_by_day30, 90)))}


def learning_frame(df, ref):
    cons = (df.active_days_by_day30.fillna(0) / 30).clip(upper=1)
    act = (np.log1p(df.clicks_by_day30.fillna(0)) / np.log1p(max(ref["p95_clicks"], 1))).clip(upper=1)
    sub = (df.assessments_submitted_by_day30.fillna(0) / ref["p90_submissions"]).clip(upper=1)
    dil = np.where(df.average_score_by_day30.isna(), sub, 0.5 * sub + 0.5 * (df.average_score_by_day30 / 100).clip(upper=1))
    ach = df.final_result.map(ACH)
    w = LR_WEIGHTS
    return 100 * (w["achievement"] * ach + w["consistency"] * cons + w["activity"] * act + w["diligence"] * dil)


def combine(skills_score, learning_score, w_learning=0.4):
    if learning_score is None:
        return skills_score, "skills only (no learning data supplied)"
    w_learning = min(max(float(w_learning), 0), 1)
    return round(w_learning * learning_score + (1 - w_learning) * skills_score, 2), f"{round(100 * w_learning)}% learning + {round(100 * (1 - w_learning))}% skills"


def methodology():
    return {"components": {k: {"label": c["label"], "weight": c["weight"], "indicators": [f for f, *_ in c["items"]], "why": c["why"]}
                           for k, c in COMPONENTS.items()},
            "excluded": EXCLUDED, "excluded_reason": "Personality or preference fields are not readiness and would add bias.",
            "bands": [{"min": t, "label": l} for t, l in BANDS], "career_skill_map": {k: {"cert": sorted(v["cert"]), "ws": sorted(v["ws"])} for k, v in CAREER_SKILLS.items()},
            "learning_weights": LR_WEIGHTS, "default_learning_share": 0.4,
            "caveat": "Weights are expert-set and documented, not learned: neither dataset has employment outcomes. "
                      "Validate against placement data before using the score for decisions."}
