# AI Data-Analysis Agent for a Matchmaking CEO (PBL#2)

Streamlit + OpenAI API app. It answers CEO questions by planning an analysis, running real SQL/Python on
`data/Marriage_Data.xlsx`, and explaining the results, with recommendations and missing information.

## Run locally
```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste your OpenAI key
streamlit run app.py
```
Or skip secrets.toml and paste the key into the sidebar box. **Never commit your key** (`.gitignore` already excludes secrets.toml).

## Architecture
| File | Role |
|---|---|
| `app.py` | Dashboard, chat UI, "Data & Method" page |
| `agent.py` | Plan -> Execute (sandboxed SQL/Python, auto-repair) -> Synthesise -> Number audit |
| `data_utils.py` | Loads the real data, adds derived columns, builds schema text, lists fields missing from the data |
| `context/hw_context.md` | HW#1/PBL#1 summary given to the agent as *claims to verify* |
| `test_offline.py` | Tests with a fake LLM (no key needed): sandbox, SQL guard, auto-repair, number audit |

## How it meets the assignment
1. Dashboard: KPIs + 8 charts computed live from the data.
2. Natural-language input: `st.chat_input`.
3. Decides the analysis: planner LLM call returns interpretation, approach, steps, missing fields.
4. Executes real analysis: SQLite (read-only SELECT) or restricted pandas/scipy/statsmodels.
5. Results + recommendations: synthesiser sees only the returned tables.
6. Explains calculations + missing info: "How this was calculated" panel shows code and result tables.
7. No invented data: no canned answers; schema is auto-generated from the file; the prompt forbids outside numbers;
   a deterministic check flags narrative numbers that are not in the results.

## Deploy (optional)
Push to GitHub, then share.streamlit.io -> New app -> `app.py`; add `OPENAI_API_KEY` under Advanced settings > Secrets.

## Known limits
Synthetic, couple-level data only (no revenue, CAC, geography, telemetry). The Python sandbox is classroom-grade, not
production-grade. LLM-written code can be wrong, which is why every answer exposes its code.
