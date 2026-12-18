import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from openai import OpenAI
import data_tools as dt
from agent import answer_question, Usage

st.set_page_config(page_title="Matchmaking Insights Agent", page_icon="💞", layout="wide")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_QUESTIONS = 30  # per browser session -- protects your budget
GOOD, MID, BAD = "#6c5ce7", "#fdcb6e", "#ff7675"
EXAMPLES = [
    "Does enforcing same education plus an age gap of at most 3 years improve success? How many couples would we lose?",
    "Does the age gap matter once we control for education match and husband's age?",
    "At what husband and wife ages does success drop sharply?",
    "Which factors are most strongly related to marriage success?",
    "Which acquisition channel has the lowest CAC compared with VIP fee revenue?",
]

st.markdown("""
<style>
.hero{background:linear-gradient(120deg,#4834d4 0%,#e84393 100%);padding:1.6rem 2rem;border-radius:20px;margin-bottom:1.2rem;box-shadow:0 6px 18px rgba(72,52,212,.25)}
.hero h1{color:#fff;margin:0;font-size:2rem}.hero p{color:#fde8f3;margin:.3rem 0 0 0}
[data-testid="stMetric"]{background:#f6f3ff;border:1px solid #e1d9ff;border-left:5px solid #6c5ce7;border-radius:14px;padding:.8rem 1rem}
[data-testid="stMetricValue"]{color:#3b2fa0}
[data-testid="stMetricLabel"]{color:#5b5675}
button[data-baseweb="tab"]{font-size:1.05rem;font-weight:600}
</style>
<div class="hero"><h1>💞 Matchmaking Insights Agent</h1>
<p>Ask a question · the app runs real analysis on the real data · the AI explains the result and never invents numbers</p></div>
""", unsafe_allow_html=True)


@st.cache_data
def get_df():
    return dt.load_data()


@st.cache_resource
def get_conn():
    return dt.make_connection(get_df())


@st.cache_resource
def get_client():
    key = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", None)
    return OpenAI(api_key=key) if key else None


@st.cache_resource
def answer_cache():
    return {}  # same question -> reuse answer, no extra API cost


df, conn, client = get_df(), get_conn(), get_client()
if "usage" not in st.session_state:
    st.session_state.usage, st.session_state.history = Usage(), []


# ---------------- chart helpers ----------------
def style(fig, h=340):
    fig.update_layout(template="plotly_white", height=h, margin=dict(t=55, b=10, l=10, r=10),
                      coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
    return fig


def rate_bar(tbl, title, avg):
    t = tbl.reset_index()
    t.iloc[:, 0] = t.iloc[:, 0].astype(str)
    x = t.columns[0]
    fig = px.bar(t, x=x, y="Success rate %", text="Success rate %", color="Success rate %",
                 color_continuous_scale=[BAD, MID, GOOD], range_color=[0, 100],
                 hover_data={"Couples": True, "Success rate %": ":.1f"}, title=title)
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside", cliponaxis=False)
    fig.add_hline(y=avg, line_dash="dot", line_color="#555",
                  annotation_text=f"avg {avg:.0f}%", annotation_position="top left")
    fig.update_yaxes(range=[0, 118])
    return style(fig)


def auto_chart(res):
    """Draw a chart for an AI answer when the result table suits one."""
    if res is None or res.empty or len(res) > 40:
        return None
    pri = ["success_rate_pct", "Success rate %", "correlation_with_Success", "coefficient"]
    ycol = next((c for c in pri if c in res.columns), None)
    xcol = next((c for c in res.columns if res[c].dtype == object or str(res[c].dtype) == "str"), None)
    if ycol is None:
        return None
    if xcol is None:
        xcol = res.columns[0]
    t = res.copy()
    t[xcol] = t[xcol].astype(str)
    fig = px.bar(t, x=xcol, y=ycol, color=ycol, text=ycol,
                 color_continuous_scale=[BAD, MID, GOOD], hover_data=list(res.columns))
    fig.update_traces(textposition="outside", cliponaxis=False)
    return style(fig, 320)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("🔎 Dashboard filters")
    st.caption("Apply to the Dashboard tab and update every chart live.")
    religions = st.multiselect("Religion", ["None", "Mixed", "Same"], default=["None", "Mixed", "Same"])
    husb = st.slider("Husband's age", 31, 44, (31, 44))
    wife = st.slider("Wife's age", 28, 41, (28, 41))
    pairs = st.multiselect("Education pairing", ["Same education", "Husband higher", "Wife higher"],
                           default=[])
    st.caption("(empty = all pairings)")
    st.divider()
    st.header("💰 API budget")
    u = st.session_state.usage
    st.metric("Estimated spend", f"${u.cost:.4f}")
    st.caption(f"{u.calls} calls · {u.prompt + u.completion:,} tokens · "
               f"{len(st.session_state.history)}/{MAX_QUESTIONS} questions · `{MODEL}`")
    if client is None:
        st.error("No OPENAI_API_KEY found. Dashboard works; Q&A is disabled.")

tab_dash, tab_sim, tab_ask, tab_map = st.tabs(
    ["📊 Overview", "🎛️ What-If Simulator", "🤖 Ask the Data", "🗄️ Database Map"])

# ---------------- Dashboard ----------------
with tab_dash:
    fdf = dt.apply_filters(df, religions, husb, wife, pairs)
    if len(fdf) < 20:
        st.warning(f"Only {len(fdf)} couples match these filters — widen them in the sidebar.")
    else:
        k = dt.kpis(fdf)
        cols = st.columns(5)
        for c, (label, val) in zip(cols, k.items()):
            c.metric(label, val)
        share = len(fdf) / len(df) * 100
        st.caption(f"Showing {len(fdf):,} of {len(df):,} couples ({share:.0f}%). "
                   f"Dotted line = average success rate of the filtered group.")
        avg = fdf["Success"].mean() * 100
        tables = dt.dashboard_tables(fdf)
        names = list(tables)
        for i in range(0, len(names), 2):
            left, right = st.columns(2)
            for col, name in zip((left, right), names[i:i + 2]):
                with col:
                    st.plotly_chart(rate_bar(tables[name], name, avg), use_container_width=True,
                                    key=f"bar_{name}")
        st.subheader("Education pairing heatmap (wife × husband)")
        rate, cnt = dt.edu_heatmap(fdf)
        fig = px.imshow(rate, text_auto=".0f", color_continuous_scale=[BAD, MID, GOOD], zmin=0, zmax=100,
                        labels=dict(x="Wife's education", y="Husband's education", color="Success %"),
                        aspect="auto")
        fig.update_traces(customdata=cnt.values,
                          hovertemplate="Husband: %{y}<br>Wife: %{x}<br>Success: %{z:.1f}%<br>Couples: %{customdata}<extra></extra>")
        st.plotly_chart(style(fig, 380), use_container_width=True, key="heat")
        st.info("Associations in synthetic data, not proof of cause and effect. "
                "Hover over any bar to see group sizes.")

# ---------------- Strategy Simulator ----------------
with tab_sim:
    st.subheader("What if we enforced the HW#1 matching rule?")
    st.write("Set a matching rule and see, using the real data, how much of the pool survives "
             "(**market thinning**) and how many successful marriages the rule would have blocked.")
    c1, c2, c3, c4 = st.columns(4)
    gap = c1.slider("Max age gap (years)", 0, 11, 3)
    same = c2.toggle("Require same education", value=True)
    max_m = c3.slider("Max husband age", 31, 44, 44)
    max_f = c4.slider("Max wife age", 28, 41, 41)
    r = dt.simulate_rule(df, gap, same, max_m, max_f)
    if r["n_kept"] == 0:
        st.warning("No couples satisfy this rule.")
    else:
        m = st.columns(4)
        m[0].metric("Pool kept", f"{r['pool_kept_pct']:.1f}%", f"-{100 - r['pool_kept_pct']:.1f}% thinning",
                    delta_color="inverse")
        m[1].metric("Success rate (kept)", f"{r['success_kept']:.1f}%",
                    f"{r['success_kept'] - r['success_all']:+.1f} pts vs all")
        m[2].metric("Success rate (blocked)", f"{r['success_excluded']:.1f}%")
        m[3].metric("Successful marriages captured", f"{r['successes_captured_pct']:.1f}%",
                    "rest would be blocked", delta_color="off")
        left, right = st.columns(2)
        with left:
            comp = pd.DataFrame({"Group": ["Everyone", "Allowed by rule", "Blocked by rule"],
                                 "Success rate %": [r["success_all"], r["success_kept"], r["success_excluded"]]})
            fig = px.bar(comp, x="Group", y="Success rate %", text="Success rate %", color="Group",
                         color_discrete_sequence=["#a0a7b8", GOOD, BAD], title="Success rate by group")
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
            fig.update_yaxes(range=[0, 110])
            st.plotly_chart(style(fig).update_layout(showlegend=False), use_container_width=True, key="sim1")
        with right:
            sw = dt.sweep_age_gap(df, same, max_m, max_f)
            fig = go.Figure()
            fig.add_scatter(x=sw["Max age gap (yrs)"], y=sw["Pool kept %"], name="Pool kept %",
                            mode="lines+markers", line_color="#e84393")
            fig.add_scatter(x=sw["Max age gap (yrs)"], y=sw["Success rate of kept %"],
                            name="Success rate of kept %", mode="lines+markers", line_color=GOOD)
            fig.add_vline(x=gap, line_dash="dot", line_color="#555")
            fig.update_layout(title="Trade-off: stricter gap → higher success, smaller pool",
                              template="plotly_white", height=340, margin=dict(t=55, b=10, l=10, r=10),
                              legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, use_container_width=True, key="sim2")
        st.info("Business reading: the stricter the rule, the higher the success rate of couples you allow — "
                "but the more candidates (and potential fee-paying members) you turn away. "
                "This is exactly the liquidity-vs-quality dilemma from HW#1.")
    st.subheader("HW#1 claims tested against the data")
    st.dataframe(dt.hw1_check(df), use_container_width=True, hide_index=True)

# ---------------- Q&A ----------------
def render(r, i):
    if r["error"]:
        st.error(f"Something went wrong: {r['error']}")
        return
    rep = r["report"]
    st.markdown(f"#### {rep.get('headline', '')}")
    for f in rep.get("findings", []):
        st.markdown(f"- {f}")
    if r["result"] is not None:
        fig = auto_chart(r["result"])
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True, key=f"ans_{i}")
        st.dataframe(r["result"], use_container_width=True)
        st.download_button("⬇️ Download result (CSV)", r["result"].to_csv(index=False),
                           file_name="result.csv", key=f"dl_{i}")
    if rep.get("recommendations"):
        st.success("**Recommendations**\n\n" + "\n".join(f"- {x}" for x in rep["recommendations"]))
    if rep.get("calculation"):
        with st.expander("🧮 How was this calculated?"):
            st.write(rep["calculation"])
            plan = r["plan"] or {}
            st.write(f"Tool: `{plan.get('tool')}` — {plan.get('approach', '')}")
            if plan.get("sql"):
                st.code(plan["sql"], language="sql")
    if rep.get("caveats") or rep.get("missing_info"):
        with st.expander("⚠️ Caveats and missing information", expanded=True):
            for x in rep.get("caveats", []):
                st.markdown(f"- ⚠️ {x}")
            for x in rep.get("missing_info", []):
                st.markdown(f"- ❓ {x}")


with tab_ask:
    def set_q(q):
        st.session_state.q = q

    st.write("Ask in plain English, or try an example:")
    for q in EXAMPLES:
        st.button(q, on_click=set_q, args=(q,), key=f"ex_{q}")
    question = st.text_area("Your question", key="q", height=80)
    go_btn = st.button("🔍 Analyze", type="primary", disabled=client is None)

    if go_btn and question.strip():
        if len(st.session_state.history) >= MAX_QUESTIONS:
            st.warning("Question limit reached for this session (budget protection). Reload to reset.")
        else:
            key = question.strip().lower()
            cache = answer_cache()
            if key in cache:
                res = cache[key]
            else:
                with st.spinner("Planning and running the analysis..."):
                    res = answer_question(client, MODEL, question.strip(), df, conn, st.session_state.usage)
                if not res["error"]:
                    cache[key] = res
            st.session_state.history.insert(0, res)

    for i, r in enumerate(st.session_state.history):
        st.divider()
        st.markdown(f"**Q: {r['question']}**")
        render(r, i)

# ---------------- Roadmap ----------------
with tab_map:
    st.subheader("From today's data to the PBL#1 information system")
    st.write("Green = data we have today and analyse in this app. Blue, purple, orange and pink = tables from the PBL#1 design "
             "that are **not populated yet**. Questions about CAC, VIP fees, distance or chat activity will "
             "be answered with “missing data” until those tables exist — the agent never invents them.")
    st.graphviz_chart(dt.ER_DOT, use_container_width=True)
    unlock = pd.DataFrame([
        ("Is VIP revenue worth the CAC? (PBL#1 Query 3)", "Members.cac_cost_krw, fee_paid_krw, membership_tier", "No data yet"),
        ("Does distance reduce dating frequency?", "Matches.distance_km, Members.city_district", "No data yet"),
        ("Do high-chat matches convert to dates?", "Interaction_History.chat_message_count, first_date_occurred", "No data yet"),
        ("Do dealbreakers explain failures?", "Member_Preferences.*", "No data yet"),
        ("Which couple traits predict success?", "couples (education, age, religion, dating months...)", "✅ Answerable now"),
    ], columns=["Management question", "Data needed", "Status"])
    st.dataframe(unlock, use_container_width=True, hide_index=True)
