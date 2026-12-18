"""The AI agent: (1) plan the analysis, (2) run it locally, (3) explain the result.
Two small API calls per question (about $0.001-0.003 with gpt-4o-mini)."""
import json
import pandas as pd
import data_tools as dt

# gpt-4o-mini prices in USD per 1M tokens -- check https://openai.com/api/pricing
PRICE_IN, PRICE_OUT = 0.15, 0.60

PLANNER_SYSTEM = f"""You are the planning step of a data-analysis agent for the CEO of a marriage matchmaking company.
You NEVER answer from memory and NEVER invent numbers. You only decide which analysis to run on this dataset.

{dt.SCHEMA_TEXT}

{dt.PLANNED_SCHEMA_TEXT}
Only the 'couples' table exists. Questions about CAC, fees/VIP revenue, distance, chat/telemetry, dealbreakers
or match status need the PLANNED tables, so use tool "none" and name the exact planned table.field in missing_info.

Choose ONE tool:
 "sql"         - aggregation/cross-tab/ranking. Write one SQLite SELECT. Always include COUNT(*) AS n and
                 ROUND(AVG(Success)*100,1) AS success_rate_pct when comparing groups. Use CASE for bins.
                 No STDDEV/CORR in SQLite. Return at most ~40 rows.
                 If the question is about a RULE, FILTER or SEGMENT (e.g. "if we required X", "how many would we
                 lose"), compare both sides in ONE query: GROUP BY CASE WHEN <rule> THEN 'Meets rule' ELSE
                 'Does not meet rule' END, with n, share_of_all_pct (n*100.0/(SELECT COUNT(*) FROM couples))
                 and success_rate_pct, plus SUM(Success) AS successful_couples. Never return only the passing group.
 "correlation" - correlation of numeric columns with Success. Give "columns" (from: {dt.NUMERIC_COLS}).
 "logit"       - logistic regression of Success; use for "what matters most", "controlling for" questions.
                 Give "columns" (predictors from: {dt.NUMERIC_COLS + dt.CATEGORICAL_COLS}; max 6).
 "none"        - the question cannot be answered with this data (e.g. revenue, cost, trends over time,
                 client satisfaction, future predictions of individuals). Say what data is missing.

Return JSON only:
{{"tool": "...", "sql": "...", "columns": [], "approach": "1-3 plain sentences: what you will compute and why",
 "missing_info": ["data the question needs but the dataset lacks, if any"]}}
Known limits of the data: {dt.NOT_IN_DATA}"""

INTERPRETER_SYSTEM = """You are the reporting step of a data-analysis agent advising a matchmaking-company CEO.
You are given the question, the analysis that was run, and its ACTUAL result table.
Rules:
- Use ONLY numbers that appear in the result table. Never invent or estimate other figures.
- Flag groups with n < 30 as unreliable. Association is not causation.
- If any group's rate is exactly 0% or 100%, say this looks like a data-generation artifact of the synthetic file
  (near-deterministic thresholds), not a realistic real-world pattern, and avoid strong causal claims.
- The data is synthetic and observational; mention this once under caveats if conclusions are strong.
- Recommendations must follow from the results and be practical for a matchmaking business; say when
  the data cannot support a recommendation.
- List missing information that would be needed for a firmer conclusion.
Return JSON only:
{"headline": "one-sentence answer",
 "findings": ["2-4 short bullets citing numbers from the table"],
 "calculation": "plain-English explanation of how the numbers were calculated",
 "recommendations": ["1-3 business actions"],
 "caveats": ["limitations / possible confounders"],
 "missing_info": ["data that would improve the answer"]}"""


class Usage:
    def __init__(self):
        self.prompt = self.completion = self.calls = 0

    def add(self, resp):
        self.prompt += resp.usage.prompt_tokens
        self.completion += resp.usage.completion_tokens
        self.calls += 1

    @property
    def cost(self):
        return self.prompt / 1e6 * PRICE_IN + self.completion / 1e6 * PRICE_OUT


def _chat(client, model, system, user, usage, max_tokens):
    resp = client.chat.completions.create(
        model=model, temperature=0, max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    usage.add(resp)
    return json.loads(resp.choices[0].message.content)


def _execute(plan, df, conn):
    tool = plan.get("tool")
    if tool == "sql":
        return dt.run_sql(conn, plan.get("sql", "")), "SQL query on the couples table."
    if tool == "correlation":
        return dt.run_correlation(df, plan.get("columns", []))
    if tool == "logit":
        return dt.run_logit(df, plan.get("columns", [])[:6])
    raise ValueError(f"Unknown tool: {tool}")


def answer_question(client, model, question, df, conn, usage):
    out = {"question": question, "plan": None, "result": None, "report": None, "error": None}
    try:
        plan = _chat(client, model, PLANNER_SYSTEM, question, usage, 500)
        out["plan"] = plan
        if plan.get("tool") == "none":
            out["report"] = {"headline": "This question can't be answered with the current dataset.",
                             "findings": [], "calculation": plan.get("approach", ""),
                             "recommendations": [], "caveats": [],
                             "missing_info": plan.get("missing_info", [])}
            return out
        try:
            result, note = _execute(plan, df, conn)
        except Exception as e:  # one automatic repair attempt
            fix = _chat(client, model, PLANNER_SYSTEM,
                        f"{question}\n\nYour previous plan failed: {plan}\nError: {e}\nReturn a corrected plan.",
                        usage, 500)
            out["plan"] = plan = fix
            result, note = _execute(plan, df, conn)
        out["result"] = result
        shown = result.head(40).round(3).to_csv(index=False)
        user = (f"Dataset total: {len(df):,} couples, {int(df['Success'].sum()):,} successful.\n"
                f"Question: {question}\nAnalysis: {plan.get('approach')}\nMethod note: {note}\n"
                f"Result ({min(len(result),40)} of {len(result)} rows):\n{shown}")
        report = _chat(client, model, INTERPRETER_SYSTEM, user, usage, 800)
        report["missing_info"] = list(dict.fromkeys(
            (plan.get("missing_info") or []) + (report.get("missing_info") or [])))
        out["report"] = report
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out
