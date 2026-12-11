"""Train once, save fitted pipelines + measured metrics. Usage: python backend/train_model.py [--data CSV] [--out DIR]"""
import argparse, datetime, json, logging, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
import employability as emp
from explain import global_importance
from model_pipeline import (CANDIDATES, LABELS, SEED, SEGMENT_FEATS, TASKS, build_binary, build_pipeline, feature_list,
                            segment_matrix, task_target, validate_df)

BASE = Path(__file__).resolve().parent
log = logging.getLogger("train")


def evaluate(df, use_score, mode):
    feats = feature_list(use_score)
    if mode == "stratified":
        tr, te = train_test_split(df, test_size=0.2, stratify=df["final_result"], random_state=SEED)
        split, hold = "stratified random 80/20 (random_state=42)", None
    else:
        pres = sorted(df["code_presentation"].dropna().unique())
        if len(pres) < 2:
            return None, None
        hold = pres[-1]
        tr, te = df[df["code_presentation"] != hold], df[df["code_presentation"] == hold]
        split = f"course-presentation holdout: train on other presentations, test on {hold}"
    pipe = build_pipeline(feats)
    pipe.fit(tr[feats], tr["final_result"])  # fitted on the training part only
    pred = pipe.predict(te[feats])
    y = te["final_result"]
    rep = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
    return pipe, {
        "name": f"Random Forest ({'with' if use_score else 'without'} day-30 score)", "model_type": "RandomForestClassifier (fixed defaults, no search)",
        "split": split, "holdout_presentation": hold, "features": feats, "labels": LABELS, "train_size": len(tr), "test_size": len(te),
        "accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro", labels=LABELS, zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=LABELS, zero_division=0)),
        "per_class": {l: {"precision": rep[l]["precision"], "recall": rep[l]["recall"], "f1": rep[l]["f1-score"], "support": int(rep[l]["support"])} for l in LABELS},
        "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),
        "test_class_distribution": {l: int((y == l).sum()) for l in LABELS}}


def train(df, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    evals = []
    for key, use in (("primary", False), ("with_score", True)):
        pipe, e = evaluate(df, use, "stratified")
        e["key"] = key
        joblib.dump({"pipeline": pipe, "features": feature_list(use), "labels": LABELS, "uses_score": use,
                     "version": f"random-forest-day30-{key}-v2", "sklearn_version": sklearn.__version__}, out_dir / f"rf_day30_{key}.joblib",
                    compress=3)  # full-depth forests are ~350 MB raw; compressed ~90 MB
        evals.append(e)
        _, h = evaluate(df, use, "holdout")
        if h:
            h["key"] = key
            evals.append(h)
    metrics = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "dataset_rows": len(df),
               "overall_class_distribution": {l: int((df["final_result"] == l).sum()) for l in LABELS}, "evaluations": evals,
               "binary_tasks": {t: train_binary(df, t, out_dir) for t in TASKS}, "segmentation": train_segments(df, out_dir)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def binary_scores(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)), "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)), "brier": float(brier_score_loss(y, p)), "threshold": thr,
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(), "positive_rate": float(np.mean(y))}


def train_binary(df, task, out_dir, cv_folds=5):
    """Compare candidate models with CV on the training split only, pick the best by ROC-AUC, then report the untouched test split
    and a course-presentation holdout. Saves the chosen pipeline with a SHAP background sample."""
    feats = feature_list(False)
    y = task_target(df, task)
    tr, te = train_test_split(df, test_size=0.2, stratify=y, random_state=SEED)
    ytr, yte = task_target(tr, task), task_target(te, task)
    cv = StratifiedKFold(cv_folds, shuffle=True, random_state=SEED)
    comparison = {}
    for kind in CANDIDATES:
        s = cross_val_score(build_binary(feats, kind, n_estimators=150), tr[feats], ytr, cv=cv, scoring="roc_auc", n_jobs=1)
        pipe = build_binary(feats, kind).fit(tr[feats], ytr)
        comparison[kind] = {"cv_roc_auc_mean": float(s.mean()), "cv_roc_auc_std": float(s.std()),
                            "test": binary_scores(yte, pipe.predict_proba(te[feats])[:, 1])}
        comparison[kind]["_pipe"] = pipe
    best = max(CANDIDATES, key=lambda k: comparison[k]["cv_roc_auc_mean"])
    pipe = comparison[best]["_pipe"]
    holdout = None
    pres = sorted(df["code_presentation"].dropna().unique())
    if len(pres) >= 2:
        h = pres[-1]
        htr, hte = df[df.code_presentation != h], df[df.code_presentation == h]
        if task_target(hte, task).nunique() == 2:
            hp = build_binary(feats, best).fit(htr[feats], task_target(htr, task))
            holdout = {"presentation": h, "train_size": len(htr), "test_size": len(hte),
                       **binary_scores(task_target(hte, task), hp.predict_proba(hte[feats])[:, 1])}
    bg = pipe.named_steps["pre"].transform(tr[feats].sample(min(100, len(tr)), random_state=SEED))
    art = {"pipeline": pipe, "features": feats, "task": task, "model_kind": best, "background": bg,
           "version": f"{best}-{task}-day30-v1", "sklearn_version": sklearn.__version__}
    importance = global_importance(art, te[feats])
    art.pop("_explainer", None)
    joblib.dump(art, Path(out_dir) / f"risk_{task}.joblib")
    for k in comparison:
        comparison[k].pop("_pipe")
    log.info("%s: best=%s test ROC-AUC=%.3f", task, best, comparison[best]["test"]["roc_auc"])
    return {"label": TASKS[task]["label"], "positive_classes": TASKS[task]["positive"], "features": feats, "selected_model": best,
            "selection": f"highest mean {cv_folds}-fold CV ROC-AUC on the training split (test split untouched)",
            "train_size": len(tr), "test_size": len(te), "comparison": comparison, "holdout": holdout, "global_shap_importance": importance}


def name_segments(cent):
    """Name clusters from what their centroids show (raw units), not just their rank, so names stay truthful on any data.
    cent: {cluster: {feature: mean}}"""
    names, left = {}, set(cent)
    act = lambda c: cent[c]["active_days_by_day30"]
    for c in sorted(left, key=act):
        if act(c) < 2 and "Inactive" not in names.values():
            names[c] = "Inactive"
    left -= set(names)
    if left:
        top = max(left, key=act)
        if act(top) >= 1.5 * np.median([act(c) for c in cent]):
            names[top] = "Highly engaged"
            left.discard(top)
    for c in sorted(left, key=lambda c: cent[c]["assessments_submitted_by_day30"]):
        if cent[c]["assessments_submitted_by_day30"] < 0.5 and "Active, no early submission" not in names.values():
            names[c] = "Active, no early submission"
    left -= set(names)
    rest = sorted(left, key=act)
    labels = {1: ["Steady"], 2: ["Low engagement", "Steady"], 3: ["Low engagement", "Steady", "Engaged"]}.get(
        len(rest), [f"Segment {i + 1}" for i in range(len(rest))])
    names.update(zip(rest, labels))
    return names



def train_segments(df, out_dir, k=4):
    """Behavioural segmentation (objective 2): K-Means on standardised early engagement. Names come from centroid ranking."""
    X = segment_matrix(df)
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    sample = np.random.default_rng(SEED).choice(len(Z), min(5000, len(Z)), replace=False)
    sil = {}
    for kk in range(2, 7):
        lab = KMeans(kk, n_init=10, random_state=SEED).fit_predict(Z)
        sil[kk] = float(silhouette_score(Z[sample], lab[sample]))
    km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
    order = np.argsort(km.cluster_centers_.sum(axis=1))  # lowest overall engagement first
    lab = km.labels_
    cent = {int(c): {f: float(df.loc[lab == c, f].mean()) for f in SEGMENT_FEATS} for c in range(k)}
    names = name_segments(cent)
    joblib.dump({"scaler": sc, "kmeans": km, "names": names, "features": SEGMENT_FEATS}, Path(out_dir) / "segments.joblib")
    segs = []
    for c in order:
        g = df[lab == c]
        segs.append({"cluster": int(c), "name": names[int(c)], "size": len(g), "share": len(g) / len(df),
                     "means": {f: float(g[f].mean()) for f in SEGMENT_FEATS},
                     "outcomes": {l: float((g.final_result == l).mean()) for l in LABELS}})
    return {"method": "K-Means on standardised log(clicks), active days and submissions by day 30", "k": k,
            "silhouette_by_k": sil, "segments": segs}


def train_employability(path, out_dir):
    """PS2: validate, score with the ERI, check weight sensitivity and audit whether job role is predictable."""
    df, info = emp.validate_ps2(pd.read_csv(path))
    sc = emp.score_frame(df)
    items = pd.DataFrame({k: sc[k] for k in emp.COMPONENTS})
    m = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "info": info,
         "methodology": emp.methodology(), "sensitivity": emp.sensitivity(df),
         "component_correlation": items.corr().round(3).to_dict(), "cronbach_alpha_components": emp.cronbach_alpha(items),
         "job_role_audit": emp.audit_job_role(df)}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "employability_metrics.json").write_text(json.dumps(m, indent=2))
    return m


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(BASE / "data" / "oulad_day30_features_audited.csv"))
    ap.add_argument("--out", default=str(BASE / "models"))
    ap.add_argument("--ps2", default=str(BASE / "data" / "PS2_Dataset.csv"))
    a = ap.parse_args()
    if Path(a.ps2).exists():
        em = train_employability(a.ps2, a.out)
        ja = em["job_role_audit"]
        print(f"Employability: {em['info']['rows']} PS2 rows scored. Weight-sensitivity Spearman={em['sensitivity']['mean_spearman']:.3f}.")
        if ja:
            print(f"Job-role audit: best CV accuracy {max(v['mean_accuracy'] for v in ja['models'].values()):.3f} vs majority {ja['majority_baseline']:.3f}. {ja['conclusion']}")
    else:
        print("PS2 dataset not found, skipping employability:", a.ps2)
    if not Path(a.data).exists():
        sys.exit(f"Dataset not found: {a.data}\nCopy oulad_day30_features_audited.csv into backend/data/ or pass --data.")
    try:
        df, info = validate_df(pd.read_csv(a.data))
    except ValueError as e:
        sys.exit(f"Invalid dataset: {e}")
    log.info("Loaded %s rows, %s duplicate keys", info["rows"], info["dup"])
    m = train(df, a.out)
    for e in m["evaluations"]:
        print(f"{e['name']} | {e['split']} | test={e['test_size']} acc={e['accuracy']:.4f} macroF1={e['macro_f1']:.4f} weightedF1={e['weighted_f1']:.4f}")
    for t, b in m["binary_tasks"].items():
        print(f"{b['label']}: selected {b['selected_model']} | test ROC-AUC={b['comparison'][b['selected_model']]['test']['roc_auc']:.4f}"
              + (f" | holdout {b['holdout']['presentation']} ROC-AUC={b['holdout']['roc_auc']:.4f}" if b["holdout"] else ""))
    print("Segments:", ", ".join(f"{s['name']} {s['share']:.0%}" for s in m["segmentation"]["segments"]))
    print("Saved models and metrics.json to", a.out)
