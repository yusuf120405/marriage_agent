"""Offline tests: run with `python test_offline.py` (no API key needed)."""
import json
from types import SimpleNamespace
import pandas as pd
from data_utils import load_data
from agent import CEOAgent, run_python, run_sql, validate_python, validate_sql, audit_numbers

df = load_data()
assert df.Religion.value_counts().to_dict() == {"None": 2403, "Mixed": 1083, "Same": 565}

# sandbox blocks
for bad in ["import os", "open('x')", "df.to_csv('a.csv')", "().__class__", "eval('1')"]:
    try: validate_python(bad); raise SystemExit(f"NOT BLOCKED: {bad}")
    except ValueError: pass
for bad in ["DROP TABLE couples", "select 1; select 2", "update couples set Success=1"]:
    try: validate_sql(bad); raise SystemExit(f"NOT BLOCKED: {bad}")
    except ValueError: pass

# real execution
t, f, _ = run_python("result = df.groupby('EduMatch').Success.agg(['mean','size']).round(3)\nfig = px.bar(result.reset_index(), x='EduMatch', y='mean')", df)
print(t); assert f is not None
print(run_sql("SELECT EduMatch, AVG(Success) r, COUNT(*) n FROM couples GROUP BY 1", df))

# fake LLM: first python step is broken -> must be auto-repaired
calls = []
def fake_create(**kw):
    sysm = kw["messages"][0]["content"]; calls.append(sysm[:30])
    if "analytics planner" in sysm:
        out = {"interpretation": "x", "can_answer_with_data": True, "analysis_approach": "y", "required_fields_missing": ["cac_cost_krw"],
               "steps": [{"title": "parity", "method": "python", "code": "result = df.groupby('NoSuchCol').Success.mean()"}]}
    elif "The code you wrote failed" in sysm:
        out = {"code": "result = df.groupby('EduMatch').Success.agg(['mean','size']).reset_index()"}
    else:
        user = kw["messages"][1]["content"]; assert "RESULT:" in user and "EduMatch" in user
        out = {"headline": "Parity 0.82 vs 0.35; 9999 invented", "answer": "a", "how_calculated": "b", "recommendations": [], "missing_information": [], "caveats": []}
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(out)))])
client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
turn = CEOAgent(client, "fake", df).ask("Does parity matter?")
assert turn.error is None and turn.steps[0].ok and turn.steps[0].repairs == 1
print("audit flagged:", turn.audit); assert "9999" in turn.audit and "0.82" not in turn.audit
print("ALL OFFLINE TESTS PASSED")
