"""Data loading, safe SQL execution, and statistics tools.
Everything here runs locally on your computer -- no API cost."""
import re
import sqlite3
import numpy as np
import pandas as pd
from scipy import stats

DATA_PATH = "data/Marriage_Data.xlsx"

NUMERIC_COLS = ["AgeM", "AgeF", "IncomeM", "IncomeF", "HeightM", "HeightF",
                "DateMth", "AgeGap", "IncomeGap", "HeightGap", "SameEdu"]
CATEGORICAL_COLS = ["EduM", "EduF", "JobM", "JobF", "Religion"]

# What the AI is told about the data (kept short to save tokens).
SCHEMA_TEXT = """Table: couples  (one row = one couple; 4,051 rows; SQLite dialect)
Columns:
 couple_id INTEGER  - row id
 AgeM, AgeF         - age of husband / wife in years
 IncomeM, IncomeF   - annual income in Korean won (NOT millions)
 EduM, EduF         - 'High School','Associate Degree',"Bachelor's",'Graduate'
 JobM, JobF         - occupation (e.g. Doctor, Lawyer, Engineer, Teacher, Nurse, Office Worker...)
 HeightM, HeightF   - cm
 Religion           - 'None' (neither has one), 'Mixed' (different), 'Same'
 DateMth            - months dated before marriage
 Success            - 1 = marriage classified successful, 0 = not
Derived columns: AgeGap = AgeM-AgeF; IncomeGap = IncomeM-IncomeF (won);
 HeightGap = HeightM-HeightF; SameEdu = 1 if EduM=EduF else 0."""

# Your PBL#1 design. These tables are DESIGNED BUT NOT POPULATED -- no data exists for them yet.
PLANNED_SCHEMA_TEXT = """PBL#1 planned tables (NOT in the dataset; no data yet):
 Members(member_id, gender, age, education_level, annual_income_krw, city_district, membership_tier,
         acquisition_channel, cac_cost_krw, fee_paid_krw)
 Member_Preferences(member_id, marriage_timeline, wants_children, accepts_divorce, debt_disclosure,
         max_age_gap_pref, max_distance_km)
 Matches(match_id, male_member_id, female_member_id, match_date, edu_parity, age_gap, distance_km, match_status)
 Interaction_History(match_id, chat_message_count, avg_response_mins, first_date_occurred, rejection_reason)"""

NOT_IN_DATA = ("No data on: revenue, fees, costs, customer acquisition, dates/time trends, "
               "client IDs, matchmaker/staff, location, children, divorce timing, or how "
               "'Success' was defined. The file is synthetic classroom data and observational.")


# ---------- loading ----------
def _find_excel(path: str) -> str:
    """Accept the file in data/ OR in the main folder, next to the code."""
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (path, os.path.join(here, path), "Marriage_Data.xlsx",
                 os.path.join(here, "Marriage_Data.xlsx")):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("Marriage_Data.xlsx not found. Upload it to the GitHub repo "
                            "(main folder or a folder named data).")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    path = _find_excel(path)
    # keep_default_na=False is essential: otherwise pandas turns the Religion
    # value 'None' into a missing value (2,403 rows would be silently lost).
    df = pd.read_excel(path, sheet_name="Data", keep_default_na=False)
    df.insert(0, "couple_id", range(1, len(df) + 1))
    df["AgeGap"] = df["AgeM"] - df["AgeF"]
    df["IncomeGap"] = df["IncomeM"] - df["IncomeF"]
    df["HeightGap"] = (df["HeightM"] - df["HeightF"]).round(1)
    df["SameEdu"] = (df["EduM"] == df["EduF"]).astype(int)
    return df


def make_connection(df: pd.DataFrame) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    df.to_sql("couples", conn, index=False)
    conn.execute("PRAGMA query_only = ON")  # blocks any write, even if validation failed
    return conn


# ---------- safe SQL ----------
FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|truncate)\b",
    re.I)


def validate_sql(sql: str) -> str:
    s = sql.strip().rstrip(";").strip()
    if not re.match(r"^(select|with)\b", s, re.I):
        raise ValueError("Only SELECT queries are allowed.")
    if ";" in s or "--" in s or "/*" in s:
        raise ValueError("Multiple statements or comments are not allowed.")
    if FORBIDDEN.search(s):
        raise ValueError("Query contains a forbidden keyword.")
    return s


def run_sql(conn: sqlite3.Connection, sql: str, max_rows: int = 200) -> pd.DataFrame:
    s = validate_sql(sql)
    return pd.read_sql_query(f"SELECT * FROM ({s}) LIMIT {max_rows}", conn)


# ---------- statistics tools ----------
def run_correlation(df: pd.DataFrame, columns: list) -> tuple:
    cols = [c for c in columns if c in NUMERIC_COLS]
    if not cols:
        raise ValueError("No valid numeric columns requested.")
    rows = []
    for c in cols:
        r, p = stats.pearsonr(df[c], df["Success"])
        rows.append({"variable": c, "correlation_with_Success": round(r, 3),
                     "p_value": float(f"{p:.3g}"), "n": len(df)})
    out = pd.DataFrame(rows).sort_values("correlation_with_Success", key=abs, ascending=False)
    return out, "Pearson correlation between each variable and Success (0/1). Correlation is not causation."


def run_logit(df: pd.DataFrame, predictors: list) -> tuple:
    num = [p for p in predictors if p in NUMERIC_COLS]
    cat = [p for p in predictors if p in CATEGORICAL_COLS]
    if not (num or cat):
        raise ValueError("No valid predictors requested.")
    parts = []
    for c in num:  # standardise so coefficients are comparable (per 1 std. dev.)
        parts.append(((df[c] - df[c].mean()) / df[c].std()).rename(c))
    if cat:
        parts.append(pd.get_dummies(df[cat].astype(str), drop_first=True).astype(float))
    X = pd.concat(parts, axis=1)
    X.insert(0, "Intercept", 1.0)
    y = df["Success"].values.astype(float)
    Xm = X.values
    beta = np.zeros(Xm.shape[1])
    for _ in range(50):  # Newton-Raphson / IRLS
        p = 1 / (1 + np.exp(-Xm @ beta))
        W = np.clip(p * (1 - p), 1e-9, None)
        H = Xm.T @ (Xm * W[:, None])
        step = np.linalg.pinv(H) @ (Xm.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pv = 2 * (1 - stats.norm.cdf(np.abs(z)))
    out = pd.DataFrame({"term": X.columns, "coefficient": beta.round(3),
                        "odds_ratio": np.exp(beta).round(3), "p_value": [float(f"{v:.3g}") for v in pv]})
    out = out[out.term != "Intercept"].sort_values("p_value")
    note = ("Logistic regression of Success on the chosen predictors. Numeric predictors are "
            "standardised (odds ratio = change in odds per +1 std. dev.). Categorical predictors are "
            "compared with a baseline category. Predictors may be correlated (e.g. income and job).")
    return out, note


# ---------- dashboard tables ----------
def _rate(df, key):
    g = df.groupby(key, observed=True)["Success"].agg(["mean", "count"])
    g["Success rate %"] = (g["mean"] * 100).round(1)
    return g.rename(columns={"count": "Couples"})[["Success rate %", "Couples"]]


def dashboard_tables(df: pd.DataFrame) -> dict:
    d = df.copy()
    d["Religion match"] = d["Religion"].map({"Same": "Same religion", "Mixed": "Mixed religion",
                                            "None": "No religion"})
    d["Age gap (M-F)"] = pd.cut(d["AgeGap"], [-100, 0, 2, 4, 6, 100],
                                labels=["<=0", "1-2", "3-4", "5-6", "7+"])
    d["Dating months"] = pd.cut(d["DateMth"], [0, 6, 12, 18, 24, 100],
                                labels=["<=6", "7-12", "13-18", "19-24", "25+"])
    d["Income gap (M-F)"] = pd.cut(d["IncomeGap"] / 1e6, [-1e3, 0, 20, 40, 1e4],
                                   labels=["Wife earns more", "0-20m", "20-40m", "40m+"])
    d["Education pairing"] = np.where(d["SameEdu"] == 1, "Same education",
                         np.where(d["EduM"].map(_EDU_RANK) > d["EduF"].map(_EDU_RANK),
                                  "Husband higher", "Wife higher"))
    d["Husband age"] = pd.cut(d["AgeM"], [30, 34, 36, 38, 40, 44],
                              labels=["31-34", "35-36", "37-38", "39-40", "41-44"])
    d["Wife age"] = pd.cut(d["AgeF"], [27, 32, 34, 36, 38, 41],
                           labels=["28-32", "33-34", "35-36", "37-38", "39-41"])
    jobs = _rate(d, "JobM")
    jobs = jobs[jobs["Couples"] >= 50].sort_values("Success rate %", ascending=False)
    return {
        "Religion match": _rate(d, "Religion match"),
        "Age gap (husband - wife, years)": _rate(d, "Age gap (M-F)"),
        "Months dated before marriage": _rate(d, "Dating months"),
        "Income gap (husband - wife, KRW)": _rate(d, "Income gap (M-F)"),
        "Education pairing": _rate(d, "Education pairing"),
        "Husband's age (years)": _rate(d, "Husband age"),
        "Wife's age (years)": _rate(d, "Wife age"),
        "Husband's occupation (>=50 couples)": jobs,
    }


_EDU_RANK = {"High School": 1, "Associate Degree": 2, "Bachelor's": 3, "Graduate": 4}


def kpis(df: pd.DataFrame) -> dict:
    return {
        "Couples in data": f"{len(df):,}",
        "Success rate": f"{df['Success'].mean()*100:.1f}%",
        "Avg months dated": f"{df['DateMth'].mean():.1f}",
        "Avg age gap (M-F)": f"{df['AgeGap'].mean():.1f} yrs",
        "Median income gap (M-F)": f"{df['IncomeGap'].median()/1e6:.1f}m KRW",
    }


def hw1_check(df: pd.DataFrame) -> pd.DataFrame:
    """Tests the HW#1 recommendations against the data. Every number is computed live."""
    pct = lambda x: f"{x*100:.1f}%"
    passes = (df["SameEdu"] == 1) & (df["AgeGap"].abs() <= 3)
    gap_rates = df.groupby(pd.cut(df["AgeGap"], [-100, 0, 2, 4, 6, 100]), observed=True)["Success"].mean()
    pp_f = df[df["AgeF"].between(28, 32) & df["EduF"].isin(["Bachelor's", "Graduate"])]
    pp_m = df[df["AgeM"].between(31, 35)]
    m40 = df[df["AgeM"] >= 40]
    rows = [
        ("Parity gate (same education) raises success",
         f"Same education {pct(df[df.SameEdu==1].Success.mean())} vs different {pct(df[df.SameEdu==0].Success.mean())}"),
        ("Parity + age gap <=3 yrs eliminates 82.4% of pool",
         f"{pct(1-passes.mean())} of couples fail the gate; the rest succeed {pct(df[passes].Success.mean())} "
         f"vs {pct(df[~passes].Success.mean())}"),
        ("Age-gap penalty (-1.16 log-odds)",
         f"Success by age-gap band ranges only {pct(gap_rates.min())}-{pct(gap_rates.max())}; "
         f"correlation {df['AgeGap'].corr(df['Success']):.3f} -> gap penalty NOT visible in this file"),
        ("Power Peers: women 28-32 with degrees",
         f"{len(pp_f):,} couples, success {pct(pp_f.Success.mean())}"),
        ("Power Peers: men 31-35",
         f"{len(pp_m):,} couples, success {pct(pp_m.Success.mean())}"),
        ("Men 40+ have >80% failure",
         f"{len(m40):,} couples, failure {pct(1-m40.Success.mean())}"),
    ]
    return pd.DataFrame(rows, columns=["HW#1 claim", "What this dataset shows"])


# ---------- interactive helpers (used by the dashboard and simulator) ----------
EDU_ORDER = ["High School", "Associate Degree", "Bachelor's", "Graduate"]


def apply_filters(df, religions, husb_age, wife_age, edu_pairs):
    d = df[df["Religion"].isin(religions)
           & df["AgeM"].between(*husb_age) & df["AgeF"].between(*wife_age)]
    if edu_pairs:
        rank = d["EduM"].map(_EDU_RANK) - d["EduF"].map(_EDU_RANK)
        label = np.where(rank == 0, "Same education", np.where(rank > 0, "Husband higher", "Wife higher"))
        d = d[pd.Series(label, index=d.index).isin(edu_pairs)]
    return d


def edu_heatmap(df):
    t = df.pivot_table(index="EduM", columns="EduF", values="Success", aggfunc="mean") * 100
    n = df.pivot_table(index="EduM", columns="EduF", values="Success", aggfunc="count")
    return (t.reindex(index=EDU_ORDER, columns=EDU_ORDER).round(1),
            n.reindex(index=EDU_ORDER, columns=EDU_ORDER))


def simulate_rule(df, max_gap, same_edu, max_age_m=44, max_age_f=41):
    """What-if: only allow couples that satisfy the matching rule."""
    keep = (df["AgeGap"].abs() <= max_gap) & (df["AgeM"] <= max_age_m) & (df["AgeF"] <= max_age_f)
    if same_edu:
        keep &= df["SameEdu"] == 1
    kept, out = df[keep], df[~keep]
    return {
        "pool_kept_pct": keep.mean() * 100,
        "n_kept": int(keep.sum()), "n_total": len(df),
        "success_kept": kept["Success"].mean() * 100 if len(kept) else float("nan"),
        "success_excluded": out["Success"].mean() * 100 if len(out) else float("nan"),
        "success_all": df["Success"].mean() * 100,
        "successes_captured_pct": (kept["Success"].sum() / df["Success"].sum() * 100),
    }


def sweep_age_gap(df, same_edu, max_age_m=44, max_age_f=41):
    rows = []
    for g in range(0, 12):
        r = simulate_rule(df, g, same_edu, max_age_m, max_age_f)
        rows.append({"Max age gap (yrs)": g, "Pool kept %": r["pool_kept_pct"],
                     "Success rate of kept %": r["success_kept"]})
    return pd.DataFrame(rows)


ER_DOT = """digraph G { rankdir=LR; bgcolor="transparent"; node [shape=record, fontname="Helvetica", fontsize=10, style="filled,dashed", fillcolor="#f4f6f8", color="#8a94a6"]; edge [fontname="Helvetica", fontsize=9, color="#5b6b82"];
Members [label="{Members (planned)|member_id PK\\lgender, age, education_level\\lannual_income_krw\\lcity_district\\lmembership_tier\\lacquisition_channel\\lcac_cost_krw, fee_paid_krw\\l}"];
Prefs [label="{Member_Preferences (planned)|preference_id PK\\lmember_id FK (1:1)\\lmarriage_timeline, wants_children\\laccepts_divorce, debt_disclosure\\lmax_age_gap_pref, max_distance_km\\l}"];
Matches [label="{Matches (planned)|match_id PK\\lmale_member_id FK\\lfemale_member_id FK\\lmatch_date, edu_parity, age_gap\\ldistance_km, match_status\\l}"];
Inter [label="{Interaction_History (planned)|interaction_id PK\\lmatch_id FK (1:1)\\lchat_message_count\\lavg_response_mins\\lfirst_date_occurred\\lrejection_reason, counselor_notes\\l}"];
Couples [label="{couples (LIVE DATA: Marriage_Data.xlsx)|4,051 rows\\lAgeM/AgeF, IncomeM/IncomeF\\lEduM/EduF, JobM/JobF\\lHeightM/HeightF, Religion\\lDateMth, Success\\l}", style="filled", fillcolor="#d8f3ec", color="#2a9d8f"];
Members -> Prefs [label="1 : 1"]; Members -> Matches [label="1 : N (male)"]; Members -> Matches [label="1 : N (female)"]; Matches -> Inter [label="1 : 1"];
Couples -> Matches [label="today's data\\lreplaces this table", style=dotted, color="#2a9d8f"]; }"""
