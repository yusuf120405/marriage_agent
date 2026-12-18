"""Loading + describing the real dataset. Nothing here is hard-coded data; it all comes from Marriage_Data.xlsx."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "Marriage_Data.xlsx"
CONTEXT_PATH = Path(__file__).parent / "context" / "hw_context.md"
EDU_ORDER = ["High School", "Associate Degree", "Bachelor's", "Graduate"]

# Fields proposed in the PBL#1 database design that do NOT exist in the real data.
FIELDS_NOT_IN_DATA = {
    "Geography": ["city_district", "max_distance_km", "distance_km"],
    "Dealbreakers / intent": ["wants_children", "accepts_divorce", "divorce_history", "debt_disclosure", "marriage_timeline"],
    "Platform telemetry": ["chat_message_count", "avg_response_mins", "first_date_occurred", "rejection_reason"],
    "Unit economics": ["membership_tier", "acquisition_channel", "cac_cost_krw", "fee_paid_krw", "revenue / churn / lifetime value"],
    "Structure": ["member_id (data is one row per COUPLE)", "match_date / any timestamp", "match_status other than Success 0/1"],
}


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    # keep_default_na=False is essential: the Religion label "None" would otherwise be read as missing.
    df = pd.read_excel(path, sheet_name="Data", keep_default_na=False, na_values=[""])
    df.insert(0, "CoupleID", np.arange(1, len(df) + 1))
    rank = {e: i + 1 for i, e in enumerate(EDU_ORDER)}
    df["AgeGap"] = df["AgeM"] - df["AgeF"]                      # husband minus wife
    df["AbsAgeGap"] = df["AgeGap"].abs()
    df["EduMatch"] = (df["EduM"] == df["EduF"]).astype(int)     # 1 = same education level
    df["EduRankM"] = df["EduM"].map(rank)
    df["EduRankF"] = df["EduF"].map(rank)
    df["EduRankDiff"] = df["EduRankM"] - df["EduRankF"]
    df["IncomeGap"] = df["IncomeM"] - df["IncomeF"]             # KRW, husband minus wife
    df["IncomeRatio"] = df["IncomeM"] / df["IncomeF"]
    df["HeightGap"] = df["HeightM"] - df["HeightF"]
    df["WifeEarnsMore"] = (df["IncomeF"] > df["IncomeM"]).astype(int)
    df["ParityFirstEligible"] = ((df["EduMatch"] == 1) & (df["AbsAgeGap"] <= 3)).astype(int)
    return df


def load_notes(path: Path | str = DATA_PATH) -> str:
    n = pd.read_excel(path, sheet_name="Notes", header=None)
    return "\n".join(str(v) for v in n[0].dropna())


def describe_schema(df: pd.DataFrame) -> str:
    """Auto-generated schema so the LLM sees the REAL columns/values, not a guess."""
    lines = [f"Table `couples` / DataFrame `df`: {len(df)} rows, one row per couple."]
    for c in df.columns:
        s = df[c]
        if s.dtype == object or str(s.dtype).startswith("str"):
            vals = s.value_counts(dropna=False)
            lines.append(f"- {c} (text): " + ", ".join(f"{k} (n={v})" for k, v in vals.head(20).items())
                         + (" ..." if len(vals) > 20 else ""))
        else:
            lines.append(f"- {c} ({s.dtype}): min={s.min():.4g}, mean={s.mean():.4g}, max={s.max():.4g}, nulls={int(s.isna().sum())}")
    return "\n".join(lines)


DERIVED_DOC = """Derived columns (already in df): CoupleID; AgeGap = AgeM-AgeF; AbsAgeGap = |AgeGap|;
EduMatch = 1 if EduM==EduF; EduRankM/EduRankF = 1..4 (High School<Associate Degree<Bachelor's<Graduate);
EduRankDiff = EduRankM-EduRankF; IncomeGap = IncomeM-IncomeF (KRW); IncomeRatio = IncomeM/IncomeF;
HeightGap = HeightM-HeightF; WifeEarnsMore = 1 if IncomeF>IncomeM;
ParityFirstEligible = 1 if EduMatch==1 and AbsAgeGap<=3 (the HW#1 'Parity-First' rule).
Codebook: Success 1 = marriage classified successful, 0 = not; DateMth = months dating before marriage; incomes are annual KRW;
Religion: 'None' = neither has affiliation, 'Mixed' = different, 'Same' = same."""
