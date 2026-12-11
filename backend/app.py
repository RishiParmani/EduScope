"""EduScope AI Flask API. Run: python backend/app.py  -> http://localhost:5000"""
import io, json, logging, os
from pathlib import Path
import joblib, pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import HTTPException
from model_pipeline import LABELS, SEGMENT_FEATS, TASKS, feature_list, segment_matrix, to_frame, validate_df, validate_record
import numpy as np
import employability as emp
from explain import explain_record

log = logging.getLogger("eduscope")
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
WARN_RULE = "Flagged when active_days_by_day30 is below the threshold (default 5). A screening signal for human review, not a validated probability or a model prediction."


def create_app(data_path=None, models_dir=None, ps2_path=None):
    data_path = Path(data_path or BASE / "data" / "oulad_day30_features_audited.csv")
    models_dir = Path(models_dir or BASE / "models")
    ps2_path = Path(ps2_path or BASE / "data" / "PS2_Dataset.csv")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024
    CORS(app)
    S = {"df": None, "info": None, "models": {}, "err": None, "risk": {}, "seg": None, "derived": None,
         "ps2": None, "ps2_info": None, "ps2_scores": None, "ps2_err": None}

    def load_data():
        S["df"] = S["info"] = S["err"] = None
        if data_path.exists():
            try:
                df, info = validate_df(pd.read_csv(data_path))
                info["name"] = data_path.name
                S["df"], S["info"] = df, info
            except Exception as e:
                S["err"] = str(e)
                log.error("Dataset invalid: %s", e)

    def load_model(key):
        p = models_dir / f"rf_day30_{key}.joblib"
        if key not in S["models"] and p.exists():
            try:
                S["models"][key] = joblib.load(p)
                log.info("Loaded model %s", p.name)
            except Exception as e:
                log.error("Could not load %s: %s", p, e)
        return S["models"].get(key)

    def load_models():
        load_model("primary")  # the experimental score model is large and loads on first use

    def load_extra():
        for t in TASKS:
            p = models_dir / f"risk_{t}.joblib"
            if p.exists():
                try:
                    S["risk"][t] = joblib.load(p)
                except Exception as e:
                    log.error("Could not load %s: %s", p, e)
        p = models_dir / "segments.joblib"
        if p.exists():
            try:
                S["seg"] = joblib.load(p)
            except Exception as e:
                log.error("Could not load %s: %s", p, e)

    def derive():
        """Per-record model risk, segment and learning readiness, computed once per dataset load."""
        S["derived"] = None
        if S["df"] is None:
            return
        df = S["df"]
        d = pd.DataFrame(index=df.index)
        S["lr_ref"] = emp.learning_reference(df)
        d["learning_readiness"] = emp.learning_frame(df, S["lr_ref"]).round(2)
        for t, art in S["risk"].items():
            d[f"{t}_prob"] = art["pipeline"].predict_proba(df[art["features"]])[:, 1].round(4)
        if S["seg"]:
            lab = S["seg"]["kmeans"].predict(S["seg"]["scaler"].transform(segment_matrix(df)))
            d["segment"] = [S["seg"]["names"][int(c)] for c in lab]
        S["derived"] = d

    def load_ps2():
        S["ps2"] = S["ps2_info"] = S["ps2_scores"] = S["ps2_err"] = None
        if ps2_path.exists():
            try:
                df, info = emp.validate_ps2(pd.read_csv(ps2_path))
                info["name"] = ps2_path.name
                S["ps2"], S["ps2_info"], S["ps2_scores"] = df, info, emp.score_frame(df)
            except Exception as e:
                S["ps2_err"] = str(e)
                log.error("PS2 dataset invalid: %s", e)

    load_data()
    load_models()
    load_extra()
    derive()
    load_ps2()

    def err(msg, code=400, **kw):
        return jsonify({"error": msg, **kw}), code

    def js(df):
        return json.loads(df.to_json(orient="records"))

    def no_data():
        return err(S["err"] or "No dataset loaded. Upload oulad_day30_features_audited.csv.", 409)

    @app.errorhandler(Exception)
    def handle(e):
        if isinstance(e, HTTPException):
            return err(e.description, e.code)
        log.exception("Unhandled error")
        return err("Internal server error", 500)

    @app.get("/")
    def index():
        return send_from_directory(ROOT, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "dataset_loaded": S["df"] is not None, "dataset_file": (S["info"] or {}).get("name"),
                        "dataset_error": S["err"], "models": [{"key": k, "version": S["models"][k]["version"] if k in S["models"] else "available (loads on first use)"}
                                   for k in ("primary", "with_score") if (models_dir / f"rf_day30_{k}.joblib").exists()],
                        "risk_models": [{"task": t, "version": a["version"], "model": a["model_kind"]} for t, a in S["risk"].items()],
                        "segmentation_loaded": S["seg"] is not None, "employability_loaded": S["ps2"] is not None,
                        "employability_rows": (S["ps2_info"] or {}).get("rows"), "employability_error": S["ps2_err"]})

    @app.get("/api/dataset/summary")
    def summary():
        if S["df"] is None:
            return no_data()
        df = S["df"]
        return jsonify({"info": S["info"], "outcomes": {l: int((df.final_result == l).sum()) for l in LABELS},
                        "modules": df.code_module.value_counts().to_dict(), "presentations": df.code_presentation.value_counts().to_dict(),
                        "engagement_means": {c: None if pd.isna(df[c].mean()) else float(df[c].mean()) for c in
                                             ["clicks_by_day30", "active_days_by_day30", "assessments_submitted_by_day30", "average_score_by_day30"]}})

    @app.post("/api/dataset/upload")
    def upload():
        f = request.files.get("file")
        if not f or not f.filename:
            return err("Attach a CSV as form field 'file'.")
        if not f.filename.lower().endswith(".csv"):
            return err("Only .csv files are accepted.")
        raw = f.read()
        try:
            df, info = validate_df(pd.read_csv(io.BytesIO(raw)))
        except ValueError as e:
            return err(str(e))
        except Exception as e:
            return err(f"Could not parse CSV: {e}")
        data_path.parent.mkdir(parents=True, exist_ok=True)
        data_path.write_bytes(raw)
        load_data()
        derive()
        return jsonify({**info, "note": "Dataset replaced. Models are NOT retrained automatically; run train_model.py."})

    @app.get("/api/students")
    def students():
        if S["df"] is None:
            return no_data()
        a, df = request.args, S["df"]
        for col, arg in (("code_module", "module"), ("code_presentation", "presentation"), ("final_result", "outcome")):
            if a.get(arg):
                df = df[df[col] == a[arg]]
        q = a.get("q", "").strip()
        if q:
            df = df[df.id_student.map(lambda x: "" if pd.isna(x) else str(int(x))).str.contains(q, regex=False)]
        sort = a.get("sort", "id_student")
        if sort not in df.columns:
            return err(f"Unknown sort column: {sort}")
        df = df.sort_values(sort, ascending=a.get("order", "asc") != "desc", na_position="last")
        try:
            page, size = max(1, int(a.get("page", 1))), min(200, max(1, int(a.get("page_size", 25))))
        except ValueError:
            return err("page and page_size must be integers")
        return jsonify({"total": len(df), "page": page, "page_size": size, "records": js(df.iloc[(page - 1) * size: page * size])})

    @app.get("/api/students/all")
    def students_all():
        if S["df"] is None:
            return no_data()
        df = S["df"] if S["derived"] is None else pd.concat([S["df"], S["derived"]], axis=1)
        return jsonify({"info": S["info"], "records": js(df)})

    def run_predictions(recs, use_score):
        m = load_model("with_score" if use_score else "primary")
        if m is None:
            return None, [], "Model not loaded. Run: python backend/train_model.py"
        ok, errs = [], []
        for i, r in enumerate(recs):
            c, e = validate_record(r, m["features"])
            if e:
                errs.append({"index": i, "errors": e})
            else:
                ok.append((i, c))
        out = []
        if ok:
            pipe = m["pipeline"]
            P = pipe.predict_proba(to_frame([c for _, c in ok], m["features"]))
            cls = list(pipe.classes_)
            for (i, _), p in zip(ok, P):
                r = recs[i]
                out.append({"index": i, "student_id": r.get("id_student"), "course_module": r.get("code_module"),
                            "course_presentation": r.get("code_presentation"), "predicted_outcome": cls[int(np.argmax(p))],
                            "class_probabilities": {c: float(v) for c, v in zip(cls, p)},
                            "probability_note": "Model-estimated class probability; calibration not evaluated.",
                            "model_version": m["version"], "uses_score_feature": m["uses_score"],
                            "feature_cutoff": "course day 30", "prediction_mode": "model"})
        return out, errs, None

    @app.post("/api/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return err("Request body must be a JSON object of features.")
        us = body.get("use_score", False)
        if not isinstance(us, bool):
            return err("use_score must be true or false")
        out, errs, msg = run_predictions([body], us)
        if msg:
            return err(msg, 503)
        if errs:
            return err("Invalid input", 422, details=errs[0]["errors"])
        return jsonify(out[0])

    @app.post("/api/predict/batch")
    def predict_batch():
        body = request.get_json(silent=True)
        recs = body.get("records") if isinstance(body, dict) else body
        us = body.get("use_score", False) if isinstance(body, dict) else False
        if not isinstance(recs, list) or not recs or not isinstance(us, bool):
            return err("Send {\"records\": [...], \"use_score\": false} with a non-empty list.")
        if len(recs) > 5000:
            return err("At most 5000 records per request.", 413)
        out, errs, msg = run_predictions(recs, us)
        if msg:
            return err(msg, 503)
        return jsonify({"results": out, "invalid": errs}), (200 if out else 422)

    @app.get("/api/model/metrics")
    def metrics():
        p = models_dir / "metrics.json"
        if not p.exists():
            return err("No measured metrics found. Run: python backend/train_model.py", 404)
        return jsonify(json.loads(p.read_text()))

    @app.get("/api/analytics/outcomes")
    def outcomes():
        if S["df"] is None:
            return no_data()
        df = S["df"]
        by = {m: {l: int(((g.final_result == l)).sum()) for l in LABELS} for m, g in df.groupby("code_module")}
        return jsonify({"total": len(df), "counts": {l: int((df.final_result == l).sum()) for l in LABELS}, "by_module": by})

    @app.get("/api/analytics/engagement")
    def engagement():
        if S["df"] is None:
            return no_data()
        cols = ["clicks_by_day30", "active_days_by_day30", "assessments_submitted_by_day30", "average_score_by_day30"]
        agg = lambda g: json.loads(g[cols].agg(["mean", "median"]).to_json())
        df = S["df"]
        return jsonify({"by_outcome": {k: agg(g) for k, g in df.groupby("final_result")}, "by_module": {k: agg(g) for k, g in df.groupby("code_module")}})

    @app.get("/api/early-warning")
    def early():
        if S["df"] is None:
            return no_data()
        try:
            thr, lim = float(request.args.get("active_days_threshold", 5)), int(request.args.get("limit", 200))
        except ValueError:
            return err("active_days_threshold and limit must be numbers")
        df = S["df"]
        if request.args.get("module"):
            df = df[df.code_module == request.args["module"]]
        if request.args.get("mode") == "model":
            return model_warning(df, lim)
        d = df[df.active_days_by_day30 < thr].sort_values(["active_days_by_day30", "clicks_by_day30"])
        rows = []
        for r in js(d.head(lim)):
            why = [f"active days by day 30 ({r['active_days_by_day30']:g}) below threshold {thr:g}"]
            if r["assessments_submitted_by_day30"] == 0:
                why.append("no assessment submissions recorded by day 30")
            rows.append({**{k: r[k] for k in ["id_student", "code_module", "code_presentation", "clicks_by_day30", "active_days_by_day30", "assessments_submitted_by_day30", "average_score_by_day30"]}, "reasons": why})
        return jsonify({"rule": WARN_RULE, "type": "rule-based (not a model prediction)", "threshold": thr, "total_flagged": len(d), "records": rows})

    def model_warning(df, lim):
        if S["derived"] is None or "dropout_prob" not in S["derived"]:
            return err("Dropout-risk model not loaded. Run: python backend/train_model.py", 503)
        try:
            rt = float(request.args.get("risk_threshold", 0.5))
        except ValueError:
            return err("risk_threshold must be a number")
        d = pd.concat([df, S["derived"].loc[df.index]], axis=1)
        d = d[d.dropout_prob >= rt].sort_values("dropout_prob", ascending=False)
        cols = ["id_student", "code_module", "code_presentation", "clicks_by_day30", "active_days_by_day30",
                "assessments_submitted_by_day30", "dropout_prob", "completion_prob", "segment", "learning_readiness"]
        return jsonify({"rule": f"Flagged when the model-estimated dropout probability is at least {rt:g}.", "type": "model (dropout-risk classifier)",
                        "model_version": S["risk"]["dropout"]["version"], "risk_threshold": rt, "total_flagged": len(d),
                        "records": js(d[[c for c in cols if c in d]].head(lim))})

    # ---------- Risk prediction with SHAP explanations ----------
    def risk_for(rec):
        if not S["risk"]:
            return None, "Risk models not loaded. Run: python backend/train_model.py"
        feats = feature_list(False)
        clean, errs = validate_record(rec, feats)
        if errs:
            return {"errors": errs}, None
        X = to_frame([clean], feats)
        out = {}
        for t, art in S["risk"].items():
            p = float(art["pipeline"].predict_proba(X)[0, 1])
            try:
                ex = explain_record(art, X, rec)
            except Exception as e:  # explanation failure must not hide the prediction
                log.exception("SHAP failed")
                ex = {"error": f"Explanation unavailable: {e}"}
            out[t] = {"probability": p, "label": TASKS[t]["label"], "model_version": art["version"], "model": art["model_kind"], "explanation": ex}
        dp = out.get("dropout", {}).get("probability")
        out["risk_level"] = None if dp is None else ("High" if dp >= 0.6 else "Medium" if dp >= 0.35 else "Low")
        if S["seg"]:
            z = S["seg"]["scaler"].transform(segment_matrix(pd.DataFrame([{f: clean.get(f) for f in SEGMENT_FEATS}])))
            out["segment"] = S["seg"]["names"][int(S["seg"]["kmeans"].predict(z)[0])]
        ref = S.get("lr_ref") or {"p95_clicks": 1000, "p90_submissions": 2}
        out["learning_readiness"] = emp.learning_readiness(rec, ref, out.get("completion", {}).get("probability"))
        out["feature_cutoff"] = "course day 30"
        out["probability_note"] = "Model-estimated probabilities (class-balanced training); calibration is reported as a Brier score on Model Performance."
        return out, None

    @app.post("/api/predict/risk")
    def predict_risk():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return err("Request body must be a JSON object of features.")
        out, msg = risk_for(body)
        if msg:
            return err(msg, 503)
        if "errors" in out:
            return err("Invalid input", 422, details=out["errors"])
        return jsonify(out)

    @app.get("/api/segments")
    def segments():
        p = models_dir / "metrics.json"
        seg = json.loads(p.read_text()).get("segmentation") if p.exists() else None
        if not seg:
            return err("Segmentation not trained. Run: python backend/train_model.py", 404)
        return jsonify(seg)

    # ---------- Employability readiness (PS2) ----------
    def no_ps2():
        return err(S["ps2_err"] or "No employability dataset loaded. Put PS2_Dataset.csv in backend/data/ or upload it.", 409)

    @app.get("/api/employability/methodology")
    def emp_method():
        return jsonify(emp.methodology())

    @app.get("/api/employability/options")
    def emp_options():
        base = {"career_area": sorted(emp.CAREER_SKILLS), "certification": sorted({c for v in emp.CAREER_SKILLS.values() for c in v["cert"]}),
                "workshop": sorted({w for v in emp.CAREER_SKILLS.values() for w in v["ws"]})}
        if S["ps2"] is not None:
            for k in base:
                base[k] = sorted(set(base[k]) | set(S["ps2"][k].dropna().unique()))
        return jsonify(base)

    @app.get("/api/employability/summary")
    def emp_summary():
        if S["ps2"] is None:
            return no_ps2()
        df, sc = S["ps2"], S["ps2_scores"]
        comps = list(emp.COMPONENTS)
        hist, edges = np.histogram(sc.eri, bins=10, range=(0, 100))
        gaps = {emp.COMPONENTS[k]["label"]: int((sc[k] < 50).sum()) for k in comps}
        by = lambda col: {k: {"n": len(g), "mean_eri": float(g.eri.mean()), "ready_share": float((g.band == "Ready").mean()),
                               **{c: float(g[c].mean()) for c in comps}} for k, g in sc.join(df[[col]]).groupby(col)}
        p = models_dir / "employability_metrics.json"
        m = json.loads(p.read_text()) if p.exists() else {}
        return jsonify({"info": S["ps2_info"], "n": len(sc), "mean_eri": float(sc.eri.mean()), "median_eri": float(sc.eri.median()),
                        "bands": {l: int((sc.band == l).sum()) for _, l in emp.BANDS},
                        "component_means": {k: float(sc[k].mean()) for k in comps}, "component_labels": {k: emp.COMPONENTS[k]["label"] for k in comps},
                        "histogram": {"edges": edges.tolist(), "counts": hist.tolist()}, "gap_counts": gaps,
                        "by_career_area": by("career_area"), "by_certification": by("certification"),
                        "methodology": emp.methodology(), "sensitivity": m.get("sensitivity"), "job_role_audit": m.get("job_role_audit"),
                        "cronbach_alpha_components": m.get("cronbach_alpha_components"),
                        "audit_note": None if m else "Run train_model.py to compute the weight-sensitivity check and job-role audit."})

    @app.get("/api/employability/students")
    def emp_students():
        if S["ps2"] is None:
            return no_ps2()
        a = request.args
        d = S["ps2"].join(S["ps2_scores"])
        d.insert(0, "record_id", d.index + 1)
        if a.get("band"):
            d = d[d.band == a["band"]]
        if a.get("career"):
            d = d[d.career_area == a["career"]]
        sort = a.get("sort", "eri")
        if sort not in d.columns:
            return err(f"Unknown sort column: {sort}")
        d = d.sort_values(sort, ascending=a.get("order", "desc") != "desc")
        try:
            page, size = max(1, int(a.get("page", 1))), min(200, max(1, int(a.get("page_size", 25))))
        except ValueError:
            return err("page and page_size must be integers")
        rec = d.iloc[(page - 1) * size: page * size].copy()
        allr = S["ps2_scores"].eri
        rec["percentile"] = [round(100 * float((allr < v).mean()), 1) for v in rec.eri]
        return jsonify({"total": len(d), "page": page, "page_size": size, "records": js(rec.round(2))})

    @app.get("/api/employability/student/<int:rid>")
    def emp_student(rid):
        if S["ps2"] is None:
            return no_ps2()
        if not 1 <= rid <= len(S["ps2"]):
            return err("Unknown record_id", 404)
        r = S["ps2"].iloc[rid - 1].to_dict()
        res = emp.score_record(r)
        res["percentile"] = round(100 * float((S["ps2_scores"].eri < res["eri"]).mean()), 1)
        return jsonify({"record_id": rid, "record": {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}, **res})

    @app.post("/api/employability/assess")
    def emp_assess():
        """Combined readiness for one person: skills (PS2 fields) + optional learning behaviour (OULAD fields or an OULAD record key)."""
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("skills"), dict):
            return err('Send {"skills": {...}, "learning": {...} optional, "w_learning": 0.4}.')
        sk = {k: (v.strip() if isinstance(v, str) else v) for k, v in body["skills"].items()}
        e = emp.validate_skill_record(sk)
        if e:
            return err("Invalid skills input", 422, details=e)
        weights = body.get("weights")
        if weights is not None and not (isinstance(weights, dict) and all(isinstance(v, (int, float)) and v >= 0 for v in weights.values())):
            return err("weights must map component names to non-negative numbers")
        res = emp.score_record(sk, weights)
        if S["ps2_scores"] is not None:
            res["percentile"] = round(100 * float((S["ps2_scores"].eri < res["eri"]).mean()), 1)
        learning, lsrc = body.get("learning"), None
        if isinstance(body.get("oulad_key"), str) and S["df"] is not None:
            try:
                m, pr, sid = body["oulad_key"].split("|")
                row = S["df"][(S["df"].code_module == m) & (S["df"].code_presentation == pr) & (S["df"].id_student == float(sid))]
            except ValueError:
                return err("oulad_key must be module|presentation|id_student")
            if row.empty:
                return err("OULAD record not found", 404)
            learning = js(row)[0]
            lsrc = "OULAD record " + body["oulad_key"]
        lr = None
        if isinstance(learning, dict):
            rk, msg = risk_for(learning)
            if msg or "errors" in rk:
                # no model or partial record: score the behaviour without the model
                need = ["clicks_by_day30", "active_days_by_day30", "assessments_submitted_by_day30"]
                miss = [f for f in need if learning.get(f) in (None, "")]
                if miss:
                    return err("Learning input needs: " + ", ".join(miss), 422)
                lr = emp.learning_readiness(learning, S.get("lr_ref") or {"p95_clicks": 1000, "p90_submissions": 2})
            else:
                lr = rk["learning_readiness"]
                res["risk"] = {t: {"probability": rk[t]["probability"], "explanation": rk[t]["explanation"]} for t in TASKS if t in rk}
                res["risk_level"] = rk.get("risk_level")
                res["segment"] = rk.get("segment")
            res["learning_source"] = lsrc or "entered learning behaviour"
        res["skills_eri"] = res.pop("eri")
        res["skills_band"] = res.pop("band")
        res["learning_readiness"] = lr
        res["combined"], res["combination"] = emp.combine(res["skills_eri"], lr["score"] if lr else None, body.get("w_learning", 0.4))
        res["combined_band"] = emp.band(res["combined"])
        res["caveat"] = emp.methodology()["caveat"]
        return jsonify(res)

    @app.get("/api/employability/export.csv")
    def emp_export():
        if S["ps2"] is None:
            return no_ps2()
        d = S["ps2"].join(S["ps2_scores"].round(2))
        d.insert(0, "record_id", d.index + 1)
        return app.response_class(d.to_csv(index=False), mimetype="text/csv",
                                  headers={"Content-Disposition": "attachment; filename=employability_readiness.csv"})

    @app.post("/api/employability/upload")
    def emp_upload():
        f = request.files.get("file")
        if not f or not f.filename or not f.filename.lower().endswith(".csv"):
            return err("Attach a .csv as form field 'file'.")
        raw = f.read()
        try:
            emp.validate_ps2(pd.read_csv(io.BytesIO(raw)))
        except ValueError as e:
            return err(str(e))
        except Exception as e:
            return err(f"Could not parse CSV: {e}")
        ps2_path.parent.mkdir(parents=True, exist_ok=True)
        ps2_path.write_bytes(raw)
        load_ps2()
        return jsonify({**S["ps2_info"], "note": "Employability dataset replaced and re-scored. Re-run train_model.py to refresh the audit."})

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(host="127.0.0.1", port=int(os.getenv("PORT", 5000)), debug=False)
