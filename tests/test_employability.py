"""Tests for the employability readiness index, risk models with SHAP, segmentation and the OULAD feature builder."""
import sys, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tests"))
import employability as emp
import train_model
from app import create_app
from build_oulad_features import build
from model_pipeline import validate_df
from test_integration import fixture

PS2 = ROOT / "backend" / "data" / "PS2_Dataset.csv"
SK = {"logical_quotient": 7, "hackathons": 2, "coding_skills": 8, "public_speaking": 4, "self_learning": "yes", "extra_courses": "no",
      "certification": "information security", "workshop": "hacking", "reading_writing": "medium", "memory": "excellent",
      "career_area": "security", "seniors_input": "yes", "teamwork": "no"}


class ERI(unittest.TestCase):
    def test_score_bounds_and_hand_calculation(self):
        r = emp.score_record(SK)
        c = r["components"]
        self.assertAlmostEqual(c["technical"], 100 * (0.6 * 7 / 8 + 0.4 * 6 / 8))
        self.assertAlmostEqual(c["alignment"], 100.0)  # information security + hacking both match "security"
        self.assertAlmostEqual(r["eri"], round(sum(r["weights"][k] * c[k] for k in c), 2), places=1)
        lo = emp.score_record({**SK, "logical_quotient": 1, "coding_skills": 1, "public_speaking": 1, "hackathons": 0, "self_learning": "no",
                               "reading_writing": "poor", "memory": "poor", "seniors_input": "no", "career_area": "testing"})
        self.assertLess(lo["eri"], r["eri"])
        self.assertEqual(lo["band"], "Needs support")
        self.assertTrue(lo["recommendations"])

    def test_frame_matches_record(self):
        df, info = emp.validate_ps2(pd.read_csv(PS2))
        self.assertEqual(info["invalid_values"], 0)
        s = emp.score_frame(df.head(50))
        for i in range(50):
            self.assertAlmostEqual(s.eri.iloc[i], emp.score_record(df.iloc[i].to_dict())["eri"], places=1)

    def test_validation(self):
        self.assertTrue(emp.validate_skill_record({**SK, "coding_skills": 12}))
        self.assertTrue(emp.validate_skill_record({**SK, "teamwork": "maybe"}))
        self.assertFalse(emp.validate_skill_record(SK))
        with self.assertRaises(ValueError):
            emp.validate_ps2(pd.DataFrame({"a": [1]}))

    def test_job_role_audit_on_random_labels(self):
        df, _ = emp.validate_ps2(pd.read_csv(PS2).sample(1500, random_state=0))
        a = emp.audit_job_role(df)
        self.assertFalse(a["predictable"])

    def test_learning_readiness(self):
        ref = {"p95_clicks": 1000, "p90_submissions": 2}
        hi = emp.learning_readiness({"clicks_by_day30": 1000, "active_days_by_day30": 30, "assessments_submitted_by_day30": 2}, ref, 1.0)
        lo = emp.learning_readiness({"clicks_by_day30": 0, "active_days_by_day30": 0, "assessments_submitted_by_day30": 0}, ref, 0.0)
        self.assertAlmostEqual(hi["score"], 100.0)
        self.assertAlmostEqual(lo["score"], 0.0)
        self.assertEqual(emp.combine(80, None)[0], 80)
        self.assertAlmostEqual(emp.combine(80, 50, 0.4)[0], 68.0)  # 0.4*50 + 0.6*80


class API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.csv = cls.tmp / "d.csv"
        cls.df = fixture(1200, 2)
        cls.df.to_csv(cls.csv, index=False)
        cls.m = train_model.train(validate_df(pd.read_csv(cls.csv))[0], cls.tmp / "m")
        train_model.train_employability(PS2, cls.tmp / "m")
        cls.c = create_app(cls.csv, cls.tmp / "m", PS2).test_client()
        cls.rec = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in cls.df.iloc[0].items() if k != "final_result"}

    def test_binary_metrics(self):
        for t in ("completion", "dropout"):
            b = self.m["binary_tasks"][t]
            self.assertEqual(set(b["comparison"]), {"logistic_regression", "random_forest", "hist_gradient_boosting"})
            self.assertGreater(b["comparison"][b["selected_model"]]["test"]["roc_auc"], 0.6)
            self.assertEqual(len(b["global_shap_importance"]), len(b["features"]))

    def test_predict_risk_with_shap(self):
        r = self.c.post("/api/predict/risk", json=self.rec)
        j = r.get_json()
        self.assertEqual(r.status_code, 200, j)
        for t in ("completion", "dropout"):
            self.assertTrue(0 <= j[t]["probability"] <= 1)
            self.assertTrue(j[t]["explanation"]["top_factors"])
        self.assertIn(j["risk_level"], ["Low", "Medium", "High"])
        names = {x["name"] for x in self.c.get("/api/segments").get_json()["segments"]}
        self.assertIn(j["segment"], names)
        self.assertEqual(len(names), 4)
        self.assertEqual(self.c.post("/api/predict/risk", json={"gender": "M"}).status_code, 422)

    def test_segments_and_model_warning(self):
        s = self.c.get("/api/segments").get_json()
        self.assertEqual(sum(x["size"] for x in s["segments"]), 1200)
        w = self.c.get("/api/early-warning?mode=model&risk_threshold=0.5").get_json()
        self.assertTrue(all(r["dropout_prob"] >= 0.5 for r in w["records"]))
        rec = self.c.get("/api/students/all").get_json()["records"][0]
        self.assertIn("dropout_prob", rec)
        self.assertIn("learning_readiness", rec)

    def test_employability_endpoints(self):
        s = self.c.get("/api/employability/summary").get_json()
        self.assertEqual(sum(s["bands"].values()), s["n"])
        self.assertFalse(s["job_role_audit"]["predictable"])
        j = self.c.get("/api/employability/students?page_size=5&band=Ready").get_json()
        self.assertTrue(all(r["band"] == "Ready" for r in j["records"]))
        self.assertEqual(self.c.get("/api/employability/student/1").status_code, 200)
        self.assertEqual(self.c.get("/api/employability/student/999999").status_code, 404)
        self.assertTrue(self.c.get("/api/employability/export.csv").data.startswith(b"record_id,"))

    def test_assess(self):
        a = self.c.post("/api/employability/assess", json={"skills": SK}).get_json()
        self.assertEqual(a["combined"], a["skills_eri"])
        key = f"{self.rec['code_module']}|{self.rec['code_presentation']}|{self.rec['id_student']}"
        b = self.c.post("/api/employability/assess", json={"skills": SK, "oulad_key": key, "w_learning": 0.5}).get_json()
        self.assertAlmostEqual(b["combined"], 0.5 * b["skills_eri"] + 0.5 * b["learning_readiness"]["score"], places=1)
        self.assertIn("risk", b)
        m = self.c.post("/api/employability/assess", json={"skills": SK, "learning": {"clicks_by_day30": 100, "active_days_by_day30": 5,
                                                                                      "assessments_submitted_by_day30": 0}})
        self.assertEqual(m.status_code, 200)
        self.assertEqual(self.c.post("/api/employability/assess", json={"skills": {**SK, "coding_skills": 99}}).status_code, 422)
        self.assertEqual(self.c.post("/api/employability/assess", json={"skills": SK, "oulad_key": "X|Y|1"}).status_code, 404)


class SegmentNames(unittest.TestCase):
    def test_names_follow_behaviour(self):
        c = {0: {"active_days_by_day30": 0.4, "clicks_by_day30": 2, "assessments_submitted_by_day30": 0},
             1: {"active_days_by_day30": 8.3, "clicks_by_day30": 184, "assessments_submitted_by_day30": 0},
             2: {"active_days_by_day30": 8.4, "clicks_by_day30": 166, "assessments_submitted_by_day30": 1},
             3: {"active_days_by_day30": 21.4, "clicks_by_day30": 640, "assessments_submitted_by_day30": 1}}
        self.assertEqual(train_model.name_segments(c), {0: "Inactive", 1: "Active, no early submission", 2: "Steady", 3: "Highly engaged"})


class Builder(unittest.TestCase):
    def test_build_from_raw_tables(self):
        d = Path(tempfile.mkdtemp())
        K = dict(code_module="AAA", code_presentation="2013J")
        pd.DataFrame([{**K, "id_student": i, "gender": "M", "region": "R", "highest_education": "HE", "imd_band": "10-20%", "age_band": "0-35",
                       "num_of_prev_attempts": 0, "studied_credits": 60, "disability": "N", "final_result": "Pass"} for i in (1, 2)]).to_csv(d / "studentInfo.csv", index=False)
        pd.DataFrame([{**K, "id_student": 1, "date_registration": -20, "date_unregistration": None},
                      {**K, "id_student": 2, "date_registration": -5, "date_unregistration": None}]).to_csv(d / "studentRegistration.csv", index=False)
        pd.DataFrame([{**K, "id_student": 1, "id_site": 9, "date": dt, "sum_click": c} for dt, c in [(-3, 5), (0, 10), (0, 2), (29, 4), (30, 100), (45, 50)]]).to_csv(d / "studentVle.csv", index=False)
        pd.DataFrame([{**K, "id_assessment": 7, "assessment_type": "TMA", "date": 19, "weight": 10},
                      {**K, "id_assessment": 8, "assessment_type": "TMA", "date": 54, "weight": 10}]).to_csv(d / "assessments.csv", index=False)
        pd.DataFrame([{"id_assessment": 7, "id_student": 1, "date_submitted": 18, "is_banked": 0, "score": 80},
                      {"id_assessment": 8, "id_student": 1, "date_submitted": 50, "is_banked": 0, "score": 10}]).to_csv(d / "studentAssessment.csv", index=False)
        out = build(d, 30).set_index("id_student")
        self.assertEqual(out.loc[1, "clicks_by_day30"], 21)       # -3, 0, 0, 29 only (day 30+ excluded)
        self.assertEqual(out.loc[1, "active_days_by_day30"], 3)   # days -3, 0, 29
        self.assertEqual(out.loc[1, "assessments_submitted_by_day30"], 1)
        self.assertEqual(out.loc[1, "average_score_by_day30"], 80)
        self.assertEqual(out.loc[1, "days_before_start_registered"], 20)
        self.assertEqual(out.loc[2, "clicks_by_day30"], 0)
        self.assertTrue(np.isnan(out.loc[2, "average_score_by_day30"]))
        validate_df(out.reset_index())


if __name__ == "__main__":
    unittest.main()
