import os

import streamlit as st

from openai import OpenAI

import data_tools as dt
from agent import answer_question, Usage

st.set_page_config(page_title="Matchmaking CEO Agent", page_icon="💞", layout="wide")

# ---------------- Visual theme (design only) ----------------
ACCENT = "#0F766E"      # deep teal  (charts, buttons, highlights)
ACCENT_DARK = "#115E59"
CORAL = "#E4572E"       # warm accent
CREAM = "#FDF8F3"
SAND = "#F3E8DC"
INK = "#2D2A32"
CHART_COLOR = ACCENT

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600;700&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Inter', 'Segoe UI', sans-serif;
        color: {INK};
    }}

    /* Headings */
    h1, h2, h3 {{
        font-family: 'Fraunces', Georgia, serif !important;
        letter-spacing: -0.01em;
    }}
    h1 {{
        background: linear-gradient(90deg, {ACCENT} 0%, {CORAL} 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }}
    h2, h3 {{ color: {ACCENT_DARK}; }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background: {SAND};
        border-right: 3px solid {ACCENT};
    }}

    /* KPI / metric cards */
    [data-testid="stMetric"] {{
        background: #FFFFFF;
        border: 1px solid #E6D9C9;
        border-left: 6px solid {CORAL};
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 2px 8px rgba(45, 42, 50, 0.06);
    }}
    [data-testid="stMetricValue"] {{ color: {ACCENT_DARK}; font-weight: 700; }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
    .stTabs [data-baseweb="tab"] {{
        background: {SAND};
        border-radius: 12px 12px 0 0;
        padding: 8px 18px;
    }}
    .stTabs [aria-selected="true"] {{
        background: {ACCENT};
        color: #FFFFFF !important;
    }}
    .stTabs [data-baseweb="tab-highlight"] {{ background-color: {CORAL}; }}

    /* Buttons (example questions + Analyze) */
    .stButton > button {{
        border-radius: 999px;
        border: 1.5px solid {ACCENT};
        color: {ACCENT_DARK};
        background: #FFFFFF;
        transition: all 0.15s ease-in-out;
    }}
    .stButton > button:hover {{
        background: {ACCENT};
        color: #FFFFFF;
        border-color: {ACCENT};
    }}
    .stButton > button[kind="primary"] {{
        background: {CORAL};
        border-color: {CORAL};
        color: #FFFFFF;
        font-weight: 600;
    }}
    .stButton > button[kind="primary"]:hover {{
        background: #C84621;
        border-color: #C84621;
    }}

    /* Expanders, inputs, dividers */
    [data-testid="stExpander"] {{
        border: 1px solid #E6D9C9;
        border-radius: 12px;
        background: #FFFFFF;
    }}
    .stTextArea textarea {{
        border-radius: 12px;
        border: 1.5px solid #D9C7B2;
        background: #FFFFFF;
    }}
    hr {{ border-color: #E6D9C9; }}
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

MAX_QUESTIONS = 30  # per browser session -- protects your $10 budget

EXAMPLES = [
    "Does enforcing same education plus an age gap of at most 3 years improve success? How many couples would we lose?",
    "Does the age gap matter once we control for education match and husband's age?",
    "At what husband and wife ages does success drop sharply?",
    "Which factors are most strongly related to marriage success?",
    "Which acquisition channel has the lowest CAC compared with VIP fee revenue?",
]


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

st.title("💞 Matchmaking CEO Analytics Agent")
st.caption("Dataset: Marriage_Data.xlsx (synthetic, observational). All numbers come from running real "
           "analysis on this data; the AI only plans the analysis and explains the result.")

with st.sidebar:
    st.header("🧾 API budget")
    u = st.session_state.usage
    st.metric("Estimated spend this session", f"${u.cost:.4f}")
    st.write(f"{u.calls} API calls · {u.prompt + u.completion:,} tokens")
    st.write(f"Questions asked: {len(st.session_state.history)} / {MAX_QUESTIONS}")
    st.write(f"Model: `{MODEL}`")
    if client is None:
        st.error("No OPENAI_API_KEY found. Dashboard works; Q&A is disabled.")

tab_dash, tab_ask = st.tabs(["📈 CEO Dashboard", "💬 Ask the Data"])

# ---------------- Dashboard ----------------
with tab_dash:
    cols = st.columns(5)
    for c, (label, val) in zip(cols, dt.kpis(df).items()):
        c.metric(label, val)
    st.subheader("Success rate (%) by couple characteristic")
    tables = dt.dashboard_tables(df)
    names = list(tables)
    for i in range(0, len(names), 2):
        left, right = st.columns(2)
        for col, name in zip((left, right), names[i:i + 2]):
            with col:
                st.markdown(f"**{name}**")
                st.bar_chart(tables[name]["Success rate %"], height=250, color=CHART_COLOR)
                with st.expander("Show numbers"):
                    st.dataframe(tables[name])
    st.subheader("HW#1 recommendations tested against this data")
    st.dataframe(dt.hw1_check(df), use_container_width=True, hide_index=True)
    st.info("These are associations in synthetic data, not proof of cause and effect.")


# ---------------- Q&A ----------------
def render(r):
    if r["error"]:
        st.error(f"Something went wrong: {r['error']}")
        return
    rep = r["report"]
    st.markdown(f"### {rep.get('headline','')}")
    for f in rep.get("findings", []):
        st.markdown(f"- {f}")
    if r["result"] is not None:
        st.dataframe(r["result"], use_container_width=True)
    if rep.get("recommendations"):
        st.markdown("**Recommendations**")
        for x in rep["recommendations"]:
            st.markdown(f"- {x}")
    if rep.get("calculation"):
        with st.expander("How was this calculated?"):
            st.write(rep["calculation"])
            plan = r["plan"] or {}
            st.write(f"Tool: `{plan.get('tool')}` — {plan.get('approach','')}")
            if plan.get("sql"):
                st.code(plan["sql"], language="sql")
    if rep.get("caveats") or rep.get("missing_info"):
        with st.expander("Caveats and missing information", expanded=True):
            for x in rep.get("caveats", []):
                st.markdown(f"- 🔶 {x}")
            for x in rep.get("missing_info", []):
                st.markdown(f"- 🔷 {x}")


with tab_ask:
    def set_q(q):
        st.session_state.q = q

    st.write("Ask in plain English, or click an example:")
    for q in EXAMPLES:
        st.button(q, on_click=set_q, args=(q,), key=f"ex_{q}")
    question = st.text_area("Your question", key="q", height=80)
    go = st.button("Analyze", type="primary", disabled=client is None)

    if go and question.strip():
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
        render(r)
