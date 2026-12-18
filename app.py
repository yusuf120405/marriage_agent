"""Streamlit app: CEO dashboard + natural-language data-analysis agent."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from agent import AgentTurn, CEOAgent
from data_utils import EDU_ORDER, FIELDS_NOT_IN_DATA, load_data

st.set_page_config(page_title="Matchmaking CEO Analyst", page_icon="💍", layout="wide")


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_data()


df = get_data()


def rate_table(frame: pd.DataFrame, by, min_n: int = 1) -> pd.DataFrame:
    t = frame.groupby(by, observed=True).agg(success_rate=("Success", "mean"), n=("Success", "size")).reset_index()
    return t[t["n"] >= min_n]


def bar(t: pd.DataFrame, x: str, title: str, overall: float):
    fig = px.bar(t, x=x, y="success_rate", text=t["success_rate"].map("{:.0%}".format), hover_data=["n"],
                 title=title, color_discrete_sequence=["#4C78A8"])
    fig.add_hline(y=overall, line_dash="dot", annotation_text=f"overall {overall:.0%}")
    fig.update_yaxes(tickformat=".0%", range=[0, 1], title="Success rate")
    fig.update_layout(margin=dict(t=50, b=10), height=330)
    return fig


# ------------------------------------------------------------------ sidebar
st.sidebar.title("💍 CEO Analyst")
page = st.sidebar.radio("View", ["📊 Dashboard", "🤖 Ask the Agent", "🧾 Data & Method"])

st.sidebar.divider()
st.sidebar.subheader("OpenAI settings")
try:
    api_key = st.secrets["OPENAI_API_KEY"]
except Exception:  # no secrets.toml yet, or key missing
    api_key = ""
api_key = api_key or os.getenv("OPENAI_API_KEY", "")
if not api_key:
    api_key = st.sidebar.text_input("API key", type="password", help="Kept only in this session's memory.")
model = st.sidebar.text_input("Model", value="gpt-4o", help="Any chat model your key can use, e.g. gpt-4o, gpt-4.1, gpt-4o-mini.")

# ------------------------------------------------------------------ dashboard
if page == "📊 Dashboard":
    st.title("Matchmaking Performance Dashboard")
    st.caption("All figures are computed live from Marriage_Data.xlsx (one row per couple; synthetic classroom data).")

    overall = df["Success"].mean()
    par = df[df["EduMatch"] == 1]["Success"].mean()
    nopar = df[df["EduMatch"] == 0]["Success"].mean()
    elig = df["ParityFirstEligible"].mean()
    elig_rate = df[df["ParityFirstEligible"] == 1]["Success"].mean()
    inelig_rate = df[df["ParityFirstEligible"] == 0]["Success"].mean()

    c = st.columns(5)
    c[0].metric("Couples analysed", f"{len(df):,}")
    c[1].metric("Overall success rate", f"{overall:.1%}")
    c[2].metric("Same-education couples", f"{df['EduMatch'].mean():.1%}",
                f"success {par:.1%} vs {nopar:.1%} otherwise", delta_color="off")
    c[3].metric("Parity-First eligible (same edu, gap ≤3y)", f"{elig:.1%}",
                f"success {elig_rate:.1%} vs {inelig_rate:.1%}", delta_color="off")
    c[4].metric("Avg months dating", f"{df['DateMth'].mean():.1f}",
                f"success {df[df.Success==1].DateMth.mean():.1f} vs {df[df.Success==0].DateMth.mean():.1f}", delta_color="off")

    st.info(f"Under the HW#1 Parity-First rule, {1 - elig:.1%} of couples in this file would NOT qualify "
            f"(this is the 'market thinning' trade-off, measured on the real data).")

    left, right = st.columns(2)
    with left:
        heat = df.pivot_table(index="EduM", columns="EduF", values="Success", aggfunc="mean").reindex(index=EDU_ORDER[::-1], columns=EDU_ORDER)
        fig = px.imshow(heat, text_auto=".0%", zmin=0, zmax=1, color_continuous_scale="Blues", aspect="auto",
                        labels=dict(x="Wife education", y="Husband education", color="Success"),
                        title="Success rate by education pairing")
        fig.update_layout(margin=dict(t=50, b=10), height=330)
        st.plotly_chart(fig, width="stretch")
    with right:
        seg = np.select(
            [(df.EduMatch == 1) & (df.AbsAgeGap <= 3), (df.EduMatch == 1), (df.AbsAgeGap <= 3)],
            ["Same edu + gap ≤3y", "Same edu, gap >3y", "Diff edu, gap ≤3y"], "Diff edu, gap >3y")
        t = rate_table(df.assign(Segment=seg), "Segment")
        st.plotly_chart(bar(t, "Segment", "Success rate by parity segment", overall), width="stretch")

    l2, r2 = st.columns(2)
    with l2:
        d = df.assign(AgeBand=pd.cut(df.AgeM, [30, 34, 38, 42, 45], labels=["31-34", "35-38", "39-42", "43-44"]))
        st.plotly_chart(bar(rate_table(d, "AgeBand"), "AgeBand", "Success rate by husband's age band", overall), width="stretch")
    with r2:
        d = df.assign(GapBand=pd.cut(df.AgeGap, [-6, 0, 3, 6, 12], labels=["≤0y", "1-3y", "4-6y", "7+y"]))
        st.plotly_chart(bar(rate_table(d, "GapBand"), "GapBand", "Success rate by age gap (husband − wife)", overall), width="stretch")

    l3, r3 = st.columns(2)
    with l3:
        d = df.assign(IncGap=pd.cut(df.IncomeGap / 1e6, [-200, 0, 20, 40, 200], labels=["Wife earns more", "0-20m", "20-40m", ">40m"]))
        st.plotly_chart(bar(rate_table(d, "IncGap"), "IncGap", "Success rate by income gap (KRW, husband − wife)", overall), width="stretch")
    with r3:
        st.plotly_chart(bar(rate_table(df, "Religion"), "Religion", "Success rate by religion match", overall), width="stretch")

    l4, r4 = st.columns(2)
    with l4:
        fig = px.box(df.assign(Outcome=df.Success.map({1: "Successful", 0: "Not successful"})), x="Outcome", y="DateMth",
                     title="Months dating before marriage", color="Outcome")
        fig.update_layout(margin=dict(t=50, b=10), height=330, showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with r4:
        t = rate_table(df, "JobM", min_n=30).sort_values("success_rate")
        fig = px.bar(t, x="success_rate", y="JobM", orientation="h", hover_data=["n"], title="Success rate by husband's job (n ≥ 30)",
                     color_discrete_sequence=["#4C78A8"])
        fig.update_xaxes(tickformat=".0%")
        fig.update_layout(margin=dict(t=50, b=10), height=330)
        st.plotly_chart(fig, width="stretch")
    st.caption("Associations only; the data is observational and synthetic, so do not read these as causal or real-market estimates.")

# ------------------------------------------------------------------ agent
elif page == "🤖 Ask the Agent":
    st.title("Ask the Data Analyst")
    st.caption("Type a business question. The agent plans the analysis, runs real code on the dataset, then explains the result. "
               "Nothing is pre-written.")

    if "turns" not in st.session_state:
        st.session_state.turns = []
    if "pending" not in st.session_state:
        st.session_state.pending = None

    with st.expander("Example questions"):
        examples = [
            "Does educational parity really improve success, and by how much?",
            "How many couples would the Parity-First rule exclude, and what is their success rate?",
            "Which age gap should we cap matches at?",
            "Is the HW#1 claim that high-disparity couples fail >80% of the time true in this data?",
            "Which CAC channel should we defund?",
        ]
        for e in examples:
            if st.button(e, key=e):
                st.session_state.pending = e

    def render_turn(turn: AgentTurn):
        if turn.error:
            st.error(f"The agent hit an error: {turn.error}")
            return
        r = turn.report
        st.markdown(f"### {r.get('headline', '')}")
        st.markdown(r.get("answer", ""))
        for s in turn.steps:
            if s.ok and s.fig is not None:
                st.plotly_chart(s.fig, width="stretch")
            elif s.ok and s.table is not None and 2 <= len(s.table) <= 60 and len(s.table.columns) <= 4:
                num = s.table.select_dtypes("number").columns
                cat = [c for c in s.table.columns if c not in num]
                if cat and len(num):
                    y = next((c for c in num if "rate" in c.lower() or "mean" in c.lower()), num[0])
                    st.plotly_chart(px.bar(s.table, x=cat[0], y=y, title=s.title), width="stretch")
        if r.get("recommendations"):
            st.markdown("**Recommendations** _(judgement based on the evidence above)_")
            for x in r["recommendations"]:
                st.markdown(f"- {x}")
        if r.get("missing_information"):
            st.warning("**Missing information**\n\n" + "\n".join(f"- {x}" for x in r["missing_information"]))
        if r.get("caveats"):
            st.caption("Caveats: " + " | ".join(r["caveats"]))
        if turn.audit:
            st.caption("🔎 Verification check: these numbers in the narrative were not found directly in the result tables "
                       f"(they may be derived; check against the calculation): {', '.join(turn.audit)}")
        with st.expander("How this was calculated"):
            st.markdown(r.get("how_calculated", ""))
            st.markdown(f"**Interpretation:** {turn.plan.get('interpretation', '')}")
            st.markdown(f"**Approach:** {turn.plan.get('analysis_approach', '')}")
            for i, s in enumerate(turn.steps, 1):
                st.markdown(f"**Step {i}: {s.title}** ({s.method}{', auto-repaired ' + str(s.repairs) + 'x' if s.repairs else ''})")
                st.code(s.code, language="sql" if s.method == "sql" else "python")
                if s.ok and s.table is not None:
                    st.dataframe(s.table.head(200), width="stretch")
                elif not s.ok:
                    st.error(s.error)
                if s.stdout.strip():
                    st.text(s.stdout[:2000])

    for t in st.session_state.turns:
        with st.chat_message("user"):
            st.write(t.question)
        with st.chat_message("assistant"):
            render_turn(t)

    question = st.chat_input("Ask a business question about the matchmaking data…") or st.session_state.pending
    st.session_state.pending = None
    if question:
        if not api_key:
            st.error("Add your OpenAI API key in the sidebar (or .streamlit/secrets.toml) first.")
        else:
            from openai import OpenAI

            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                with st.spinner("Planning the analysis, running it on the data, writing up results…"):
                    agent = CEOAgent(OpenAI(api_key=api_key), model, df)
                    turn = agent.ask(question, st.session_state.turns)
                render_turn(turn)
            st.session_state.turns.append(turn)

# ------------------------------------------------------------------ data & method
else:
    st.title("Data & Method")
    st.markdown("""
**What the agent can see:** only `Marriage_Data.xlsx` (4,051 couples, one row each).
**How it answers:** (1) an LLM *plans* and writes SQL/Python, (2) our code *executes* it on the real data in a restricted
sandbox (auto-repair on errors), (3) the LLM *explains only the returned tables*, (4) a check flags numbers that are not in the results.
Every answer shows its code and result table so the CEO can audit it.
""")
    st.subheader("Fields proposed in the PBL#1 database that do NOT exist in the data")
    for k, v in FIELDS_NOT_IN_DATA.items():
        st.markdown(f"- **{k}:** {', '.join(v)}")
    st.subheader("Preview (with derived columns)")
    st.dataframe(df.head(50), width="stretch")
    st.subheader("Summary statistics")
    st.dataframe(df.describe().T, width="stretch")
