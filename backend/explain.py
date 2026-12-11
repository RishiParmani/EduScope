"""SHAP explanations for the binary risk pipelines, aggregated back from one-hot columns to the original features,
and translated into plain-language suggestions (prediction-to-intervention, research gaps 5 and 6)."""
import numpy as np
from model_pipeline import CAT

NICE = {"clicks_by_day30": "VLE clicks by day 30", "active_days_by_day30": "Active days by day 30",
        "assessments_submitted_by_day30": "Assessments submitted by day 30", "average_score_by_day30": "Average score by day 30",
        "days_before_start_registered": "Days registered before start", "num_of_prev_attempts": "Previous attempts",
        "studied_credits": "Studied credits", "code_module": "Module", "gender": "Gender", "region": "Region",
        "highest_education": "Highest education", "imd_band": "Deprivation band (IMD)", "age_band": "Age band", "disability": "Disability"}
# Only behaviours a student or mentor can act on get suggestions; demographics are explained but never "fixed".
ACTIONABLE = {
    "active_days_by_day30": "Agree a weekly study rhythm (e.g. 3+ short VLE sessions a week); low early activity is the strongest warning sign.",
    "clicks_by_day30": "Point the student to the key VLE materials and forum for the next unit; a mentor check-in can help re-engage.",
    "assessments_submitted_by_day30": "Prioritise submitting the next assessment on time; offer an extension or study-skills session if needed.",
    "average_score_by_day30": "Review feedback from early assessments together and plan targeted revision.",
    "studied_credits": "Check workload: the credit load may be too heavy alongside other commitments.",
    "days_before_start_registered": "Late registrants may have missed onboarding: share the induction material.",
}


def _explainer(art):
    if "_explainer" in art:
        return art["_explainer"]
    import shap
    clf = art["pipeline"].named_steps["clf"]
    if art["model_kind"] == "logistic_regression":
        ex = shap.LinearExplainer(clf, art["background"])
    else:
        ex = shap.TreeExplainer(clf)
    art["_explainer"] = ex
    return ex


def _positive_shap(values):
    v = values.values if hasattr(values, "values") else values
    v = np.asarray(v)
    if v.ndim == 3:  # (rows, cols, classes)
        v = v[:, :, 1]
    return v


def shap_by_feature(art, X):
    """Return (rows x original features) SHAP values for the positive class, plus the base value."""
    pre = art["pipeline"].named_steps["pre"]
    Z = pre.transform(X)
    ex = _explainer(art)
    sv = ex(Z, check_additivity=False) if art["model_kind"] != "logistic_regression" else ex(Z)
    v = _positive_shap(sv)
    base = np.asarray(sv.base_values)
    base = float(base.reshape(len(Z), -1)[0, -1]) if base.size else 0.0
    names = pre.get_feature_names_out()
    out = np.zeros((len(Z), len(art["features"])))
    for j, n in enumerate(names):
        raw = n.split("__", 1)[1]
        f = next(f for f in art["features"] if raw == f or (f in CAT and raw.startswith(f + "_")))
        out[:, art["features"].index(f)] += v[:, j]
    return out, base


def explain_record(art, X, record, top=6):
    vals, base = shap_by_feature(art, X)
    v = vals[0]
    order = np.argsort(-np.abs(v))[:top]
    pos = art["task"] == "dropout"  # positive class = risk for dropout, = good for completion
    factors, actions = [], []
    for i in order:
        f = art["features"][i]
        raises_risk = (v[i] > 0) if pos else (v[i] < 0)
        factors.append({"feature": f, "label": NICE.get(f, f), "value": record.get(f), "shap": float(v[i]),
                        "effect": "raises risk" if raises_risk else "lowers risk"})
        if raises_risk and f in ACTIONABLE:
            actions.append({"feature": NICE.get(f, f), "action": ACTIONABLE[f]})
    return {"method": "SHAP (" + ("LinearExplainer" if art["model_kind"] == "logistic_regression" else "TreeExplainer") + ")",
            "scale": "model output (log-odds for linear/boosting, probability for random forest)", "base_value": base,
            "top_factors": factors, "suggested_actions": actions,
            "note": "Explanations describe the model, not causes. Demographic factors are shown for transparency and are never targets for action."}


def global_importance(art, X, n=400):
    Xs = X.sample(min(n, len(X)), random_state=0) if len(X) > n else X
    vals, _ = shap_by_feature(art, Xs)
    imp = np.abs(vals).mean(axis=0)
    return sorted([{"feature": f, "label": NICE.get(f, f), "mean_abs_shap": float(m)} for f, m in zip(art["features"], imp)],
                  key=lambda d: -d["mean_abs_shap"])
