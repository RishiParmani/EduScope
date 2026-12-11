"""Build the day-N feature file the app uses (oulad_day30_features_audited.csv format) from the raw OULAD tables.

Usage: python backend/build_oulad_features.py --raw backend/data/raw --out backend/data/oulad_day30_features_audited.csv [--cutoff 30]
Download the raw tables (studentInfo, studentRegistration, studentVle, studentAssessment, assessments CSVs) from
https://analyse.kmi.open.ac.uk/open_dataset (CC-BY 4.0) and unzip them into backend/data/raw/.

Leakage rules: only events dated strictly before the cutoff day (relative to module start) are used. Activity before the
module starts (negative dates) counts. Assessment scores count only if submitted before the cutoff and not banked from a
previous presentation. final_result is copied as the label and is never a feature.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

KEY = ["code_module", "code_presentation", "id_student"]
TABLES = ["studentInfo", "studentRegistration", "studentVle", "studentAssessment", "assessments"]


def build(raw, cutoff=30, chunksize=2_000_000):
    raw = Path(raw)
    miss = [t for t in TABLES if not (raw / f"{t}.csv").exists()]
    if miss:
        raise FileNotFoundError("Missing raw OULAD tables in %s: %s" % (raw, ", ".join(f + ".csv" for f in miss)))
    info = pd.read_csv(raw / "studentInfo.csv")
    reg = pd.read_csv(raw / "studentRegistration.csv")
    df = info.merge(reg[KEY + ["date_registration"]], on=KEY, how="left")
    df["days_before_start_registered"] = -pd.to_numeric(df.pop("date_registration"), errors="coerce")

    # studentVle is ~10M rows: aggregate in chunks, keeping only events before the cutoff.
    clicks, days = [], []
    for ch in pd.read_csv(raw / "studentVle.csv", usecols=KEY + ["date", "sum_click"], chunksize=chunksize):
        ch = ch[ch.date < cutoff]
        clicks.append(ch.groupby(KEY).sum_click.sum())
        days.append(ch[KEY + ["date"]].drop_duplicates())
    c = pd.concat(clicks).groupby(level=[0, 1, 2]).sum().rename(f"clicks_by_day{cutoff}")
    d = pd.concat(days).drop_duplicates().groupby(KEY).size().rename(f"active_days_by_day{cutoff}")
    df = df.merge(c, left_on=KEY, right_index=True, how="left").merge(d, left_on=KEY, right_index=True, how="left")

    asm = pd.read_csv(raw / "assessments.csv")[["id_assessment", "code_module", "code_presentation"]]
    sa = pd.read_csv(raw / "studentAssessment.csv").merge(asm, on="id_assessment", how="left")
    sa = sa[(sa.date_submitted < cutoff) & (sa.is_banked == 0)]
    sa["score"] = pd.to_numeric(sa.score, errors="coerce")
    g = sa.groupby(KEY).agg(**{f"assessments_submitted_by_day{cutoff}": ("id_assessment", "nunique"),
                               f"average_score_by_day{cutoff}": ("score", "mean")})
    df = df.merge(g, left_on=KEY, right_index=True, how="left")
    for col in (f"clicks_by_day{cutoff}", f"active_days_by_day{cutoff}", f"assessments_submitted_by_day{cutoff}"):
        df[col] = df[col].fillna(0).astype(int)  # no logged event = zero activity; the score stays NaN (unknown)
    cols = ["code_module", "code_presentation", "id_student", "gender", "region", "highest_education", "imd_band", "age_band",
            "num_of_prev_attempts", "studied_credits", "disability", "days_before_start_registered", f"clicks_by_day{cutoff}",
            f"active_days_by_day{cutoff}", f"assessments_submitted_by_day{cutoff}", f"average_score_by_day{cutoff}", "final_result"]
    return df[cols].drop_duplicates(KEY)


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(base / "data" / "raw"))
    ap.add_argument("--out", default=str(base / "data" / "oulad_day30_features_audited.csv"))
    ap.add_argument("--cutoff", type=int, default=30, help="course day cutoff; the app expects 30")
    a = ap.parse_args()
    try:
        out = build(a.raw, a.cutoff)
    except FileNotFoundError as e:
        sys.exit(str(e))
    out.to_csv(a.out, index=False)
    print(f"Wrote {len(out):,} rows x {out.shape[1]} columns to {a.out}")
    print(out.final_result.value_counts().to_string())
