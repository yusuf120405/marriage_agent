"""CEO data-analysis agent: question -> plan -> execute real code on real data -> grounded answer.

Pipeline (each stage is a separate LLM call or a deterministic step):
  1. PLAN        LLM decides what analysis is needed and writes SQL/Python (no answer text yet).
  2. EXECUTE     Our code runs it on the actual dataset (sandboxed). Errors are fed back for up to 2 repairs.
  3. SYNTHESISE  LLM only sees the real result tables and must explain, recommend, and list missing info.
  4. AUDIT       Deterministic check flags numbers in the narrative that are not in the result tables.
"""
from __future__ import annotations

import ast
import builtins
import contextlib
import io
import json
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from data_utils import CONTEXT_PATH, DERIVED_DOC, FIELDS_NOT_IN_DATA, describe_schema, load_notes

# --------------------------------------------------------------------------------------
# Safe execution
# --------------------------------------------------------------------------------------
_BLOCKED_NAMES = {"open", "exec", "eval", "compile", "input", "globals", "locals", "vars", "getattr", "setattr",
                  "delattr", "breakpoint", "help", "exit", "quit", "os", "sys", "subprocess", "importlib", "__import__"}
_BLOCKED_ATTRS = {"read_csv", "read_excel", "read_pickle", "read_json", "read_parquet", "read_sql", "read_html",
                  "read_table", "read_feather", "read_hdf", "to_csv", "to_excel", "to_pickle", "to_json",
                  "to_parquet", "to_sql", "to_feather", "to_hdf", "to_clipboard", "write_html", "write_image",
                  "system", "popen", "load", "save", "savefig"}
_SAFE_BUILTINS = {n: getattr(builtins, n) for n in (
    "abs all any bool dict enumerate filter float format int isinstance len list map max min pow print range "
    "reversed round set slice sorted str sum tuple zip True False None ValueError TypeError KeyError "
    "Exception").split()}
_FORBIDDEN_SQL = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum|reindex|truncate)\b", re.I)


def validate_python(code: str) -> ast.AST:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Imports are not allowed; pd, np, stats, sm, smf, px, go are already available.")
        if isinstance(node, ast.Name) and (node.id in _BLOCKED_NAMES or node.id.startswith("__")):
            raise ValueError(f"Use of '{node.id}' is not allowed.")
        if isinstance(node, ast.Attribute) and (node.attr in _BLOCKED_ATTRS or node.attr.startswith("__")):
            raise ValueError(f"Use of attribute '.{node.attr}' is not allowed.")
    return tree


def validate_sql(sql: str) -> str:
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        raise ValueError("Only a single SQL statement is allowed.")
    if not re.match(r"^(select|with)\b", s, re.I):
        raise ValueError("Only SELECT queries are allowed.")
    if _FORBIDDEN_SQL.search(s):
        raise ValueError("Only read-only SELECT queries are allowed.")
    return s


def _normalise_result(obj: Any) -> pd.DataFrame | None:
    if obj is None:
        return None
    if isinstance(obj, pd.DataFrame):
        return obj.reset_index() if not isinstance(obj.index, pd.RangeIndex) else obj
    if isinstance(obj, pd.Series):
        return obj.rename(obj.name or "value").reset_index()
    if isinstance(obj, dict):
        if all(np.isscalar(v) or v is None for v in obj.values()):
            return pd.DataFrame({"metric": list(obj.keys()), "value": list(obj.values())})
        return pd.DataFrame(obj)
    if isinstance(obj, (list, tuple, np.ndarray)):
        return pd.DataFrame({"value": list(obj)})
    return pd.DataFrame({"value": [obj]})


@dataclass
class StepResult:
    title: str
    method: str
    code: str
    ok: bool = False
    error: str | None = None
    table: pd.DataFrame | None = None
    fig: go.Figure | None = None
    stdout: str = ""
    repairs: int = 0


def run_python(code: str, df: pd.DataFrame) -> tuple[pd.DataFrame | None, go.Figure | None, str]:
    tree = validate_python(code)
    env: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "df": df.copy(), "pd": pd, "np": np, "stats": stats,
                           "sm": sm, "smf": smf, "px": px, "go": go}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(tree, "<agent>", "exec"), env)  # noqa: S102 - validated AST, restricted builtins
    table = _normalise_result(env.get("result"))
    fig = env.get("fig")
    return table, fig if isinstance(fig, go.Figure) else None, buf.getvalue()


def run_sql(sql: str, df: pd.DataFrame) -> pd.DataFrame:
    q = validate_sql(sql)
    conn = sqlite3.connect(":memory:")
    try:
        df.to_sql("couples", conn, index=False)
        conn.execute("PRAGMA query_only = ON")
        return pd.read_sql_query(q, conn)
    finally:
        conn.close()


# --------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------
def _not_in_data_text() -> str:
    return "\n".join(f"- {k}: {', '.join(v)}" for k, v in FIELDS_NOT_IN_DATA.items())


def build_planner_prompt(df: pd.DataFrame) -> str:
    return f"""You are the analytics planner for the CEO of a marriage-matchmaking company.
Your job is ONLY to decide what analysis is needed and write code for it. You do NOT answer the question.

DATA YOU CAN QUERY (the only data that exists):
{describe_schema(df)}

{DERIVED_DOC}

DATASET NOTES (from the workbook):
{load_notes()}

FIELDS THAT DO NOT EXIST IN THE DATA (they appear only in a proposed database design):
{_not_in_data_text()}

ANALYST'S PRIOR WORK (claims to verify, not facts):
{CONTEXT_PATH.read_text(encoding='utf-8')}

RULES
1. Never invent data, columns, or numbers. Use only the columns listed above.
2. If the question needs fields that do not exist (geography, revenue, CAC, churn, telemetry, dealbreakers...),
   list them in "required_fields_missing". If part of the question can still be answered, plan that part.
3. If a prior-work claim is relevant, plan code that RE-COMPUTES it from the data.
4. Choose method per step: "sql" (SQLite, table `couples`; no STDDEV/CORR/regression) or "python"
   (pandas). Use python for correlations, tests, regression, charts.
5. Python environment: variables df, pd, np, stats (scipy.stats), sm (statsmodels.api), smf (statsmodels.formula.api),
   px (plotly.express), go (plotly.graph_objects) already exist. NO imports, NO file access, NO network.
   You MUST assign the final table to a variable named `result` (a DataFrame; for a regression use
   `result = model.summary2().tables[1].reset_index()`). Optionally assign a plotly figure to `fig`.
   Round results sensibly. Always include group sizes (n) when reporting rates so small groups can be judged.
6. Success is binary (0/1): the mean of Success is the success rate. Do not treat this as causal; the data is
   observational and synthetic.
7. Use 1-3 steps. Keep each step small and readable; a CEO's analyst will read the code.

Reply with ONE JSON object:
{{"interpretation": "what the CEO is really asking, one sentence",
 "can_answer_with_data": true|false,
 "analysis_approach": "2-5 plain-English sentences on how you will answer it",
 "steps": [{{"title": "short title", "method": "sql"|"python", "code": "..."}}],
 "required_fields_missing": ["field - why it matters", "..."]}}"""


REPAIR_PROMPT = """The code you wrote failed. Fix it and keep the same goal. Remember the environment rules
(no imports, assign `result`, columns only from the schema, SQLite dialect for sql).
Reply with ONE JSON object: {"code": "<fixed code>"}"""

SYNTH_PROMPT = """You are the senior analyst writing for the CEO of a marriage-matchmaking company.
You are given the CEO's question, the analysis plan, and the ACTUAL RESULTS computed from the dataset.

STRICT RULES
- Every number you state must come from the RESULTS provided. Do not use outside knowledge or memory for figures.
  If you compute a simple derived number (difference, ratio), say it is derived.
- If a step failed or results are empty, say so plainly. Do not fill the gap with guesses.
- Do not claim causation; the data is observational. The dataset is synthetic classroom data, so say that
  results illustrate method rather than real-world market estimates when relevant.
- Recommendations must follow from the evidence shown and state what evidence supports each one. Label them as
  judgement. If evidence is insufficient for a recommendation, say what is needed instead of recommending.
- 'missing_information' must list data that would be needed to answer fully but is not in the dataset
  (use the missing-fields list given plus anything else you notice). Be specific.
- Write for an executive: plain language, short. Use markdown. Money in KRW (millions where helpful).

Reply with ONE JSON object:
{"headline": "one-sentence answer",
 "answer": "markdown: the findings, citing numbers from RESULTS",
 "how_calculated": "markdown: plain-English explanation of the calculation steps, the metric definitions, and sample sizes",
 "recommendations": ["each: action - supporting evidence - main risk"],
 "missing_information": ["specific missing data/field and why it matters"],
 "caveats": ["limitations of this analysis"]}"""


# --------------------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------------------
@dataclass
class AgentTurn:
    question: str
    plan: dict = field(default_factory=dict)
    steps: list[StepResult] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    audit: list[str] = field(default_factory=list)
    error: str | None = None


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _table_for_llm(t: pd.DataFrame | None, max_rows: int = 40) -> str:
    if t is None:
        return "(no table)"
    shown = t.head(max_rows).copy()
    for c in shown.select_dtypes("float").columns:
        shown[c] = shown[c].round(4)
    return f"[{len(t)} rows x {len(t.columns)} cols; showing first {len(shown)}]\n" + shown.to_csv(index=False)


def audit_numbers(text: str, tables: list[pd.DataFrame], question: str) -> list[str]:
    """Soft grounding check: which numbers in the narrative do not appear (in any common form) in the result tables?"""
    values: list[float] = []
    for t in tables:
        if t is None:
            continue
        for v in pd.to_numeric(pd.Series(t.to_numpy().ravel()), errors="coerce").dropna():
            values.append(float(v))
        values.append(float(len(t)))
    forms = []
    for v in values:
        for k in (1, 100, 1e-6, 1e-3, 1e6):
            forms.append(v * k)
    forms_arr = np.array(forms) if forms else np.array([])
    qnums = {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", question) if x.replace(",", "").replace(".", "").isdigit()}
    flagged = []
    for tok in re.findall(r"(?<![\w.])\d[\d,]*\.?\d*", text):
        raw = tok.replace(",", "").rstrip(".")
        try:
            x = float(raw)
        except ValueError:
            continue
        if x <= 10 or 1900 <= x <= 2100 or x in qnums:
            continue
        if forms_arr.size and np.any(np.abs(forms_arr - x) <= np.maximum(0.011, 0.01 * abs(x))):
            continue
        flagged.append(tok)
    return sorted(set(flagged))


class CEOAgent:
    def __init__(self, client, model: str, df: pd.DataFrame):
        self.client, self.model, self.df = client, model, df
        self.planner_prompt = build_planner_prompt(df)

    def _chat(self, system: str, user: str) -> dict:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
        )
        return _parse_json(resp.choices[0].message.content)

    # 1 ----------------------------------------------------------------------------
    def plan(self, question: str, history: list[AgentTurn]) -> dict:
        ctx = ""
        if history:
            ctx = "Earlier in this conversation:\n" + "\n".join(
                f"- Q: {h.question} -> {h.report.get('headline', 'n/a')}" for h in history[-3:]) + "\n\n"
        return self._chat(self.planner_prompt, f"{ctx}CEO question: {question}")

    # 2 ----------------------------------------------------------------------------
    def execute(self, step: dict) -> StepResult:
        res = StepResult(title=step.get("title", "Analysis"), method=str(step.get("method", "python")).lower(),
                         code=step.get("code", ""))
        for attempt in range(3):
            try:
                if res.method == "sql":
                    res.table, res.fig, res.stdout = run_sql(res.code, self.df), None, ""
                else:
                    res.table, res.fig, res.stdout = run_python(res.code, self.df)
                    if res.table is None and not res.stdout.strip():
                        raise ValueError("Code ran but did not assign a variable named `result`.")
                res.ok, res.error = True, None
                return res
            except Exception as e:  # noqa: BLE001
                res.error = f"{type(e).__name__}: {e}"
                if attempt == 2:
                    break
                try:
                    fixed = self._chat(
                        REPAIR_PROMPT + "\n\nSchema:\n" + describe_schema(self.df),
                        f"Method: {res.method}\nCode:\n{res.code}\n\nError:\n{res.error}")
                    res.code, res.repairs = fixed.get("code", res.code), res.repairs + 1
                except Exception:  # noqa: BLE001
                    break
        return res

    # 3 ----------------------------------------------------------------------------
    def synthesise(self, turn: AgentTurn) -> dict:
        blocks = []
        for i, s in enumerate(turn.steps, 1):
            body = f"ERROR (no result): {s.error}" if not s.ok else _table_for_llm(s.table)
            if s.stdout.strip():
                body += f"\nPrinted output:\n{s.stdout[:1500]}"
            blocks.append(f"### Step {i}: {s.title} ({s.method})\nCode:\n{s.code}\nRESULT:\n{body}")
        payload = (f"CEO question: {turn.question}\n\nInterpretation: {turn.plan.get('interpretation')}\n"
                   f"Approach: {turn.plan.get('analysis_approach')}\n"
                   f"Required fields missing (from planner): {json.dumps(turn.plan.get('required_fields_missing', []))}\n"
                   f"Fields known not to exist in the dataset:\n{_not_in_data_text()}\n\n"
                   + ("\n\n".join(blocks) if blocks else "No analysis steps were run (question not answerable with the data)."))
        return self._chat(SYNTH_PROMPT, payload)

    # all --------------------------------------------------------------------------
    def ask(self, question: str, history: list[AgentTurn] | None = None) -> AgentTurn:
        turn = AgentTurn(question=question)
        try:
            turn.plan = self.plan(question, history or [])
            turn.steps = [self.execute(s) for s in (turn.plan.get("steps") or [])[:3]]
            turn.report = self.synthesise(turn)
            narrative = " ".join(str(turn.report.get(k, "")) for k in ("headline", "answer", "recommendations"))
            turn.audit = audit_numbers(narrative, [s.table for s in turn.steps if s.ok], question)
        except Exception as e:  # noqa: BLE001
            turn.error = f"{type(e).__name__}: {e}"
        return turn
