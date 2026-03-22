# CLAUDE.md — Project context for Claude Code

## What this project is
A Streamlit app that lets users upload CSV/Excel files and ask natural language questions about their data. Text is converted to SQL via an LLM, executed against SQLite, and results are shown as a table and optional chart.

Deployment target: Streamlit Community Cloud (free).

## Stack
- **UI**: Streamlit
- **Database**: SQLite in-memory (`sqlite3` stdlib), loaded per session
- **LLM providers**: Anthropic, Groq, Gemini, HuggingFace (user picks in sidebar)
- **Charts**: Plotly Express
- **Observability**: Langfuse (optional, via `@observe()` decorators)
- **Tests**: pytest, always mock LLM calls — no real API keys in tests

## Architecture
```
question
    ↓
planner()       → PlanResult (needs_chart, chart_type, x/y columns)
generate_sql()  → SQL string (with self-healing on failure)
validate_sql()  → blocks non-SELECT, injection, recursive CTEs
run_query()     → DataFrame
make_chart()    → Plotly Figure | None
summarize()     → plain-language summary string (always generated)
```

All orchestrated by `core/agent.py → run()`, which returns an `AgentResult`.

## Key files
| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI, session state, provider selection |
| `config.py` | PROVIDERS dict, MAX_TOKENS, MAX_RETRIES |
| `core/agent.py` | Agentic loop: plan → SQL → guard → execute → self-heal → chart |
| `core/planner.py` | LLM decides chart type and columns → `PlanResult` |
| `core/llm.py` | `generate_sql()`, `fix_sql()`, private `_anthropic/_groq/_gemini/_huggingface()` |
| `core/guard.py` | `validate_sql()` — SELECT only, no semicolons, no recursive CTEs |
| `core/schema.py` | `get_schema()` — PRAGMA table_info → string for LLM prompt |
| `core/ingestion.py` | `load_file()` — CSV/Excel → SQLite, table named after filename |
| `core/query.py` | `run_query()` — SQL → DataFrame |
| `core/tools/chart_tool.py` | `make_chart()` — DataFrame + PlanResult → Plotly Figure |
| `core/tools/summary_tool.py` | `summarize()` — question + DataFrame → plain-language string (always called) |

## Conventions
- **No async** — everything is synchronous
- **No over-engineering** — add features progressively, don't abstract prematurely
- **Separate concerns** — `core/` modules have no Streamlit imports; UI logic stays in `app.py`
- **Provider functions** accept `system_prompt` as an optional parameter (default = `SYSTEM_PROMPT`) so the planner can reuse them with a different prompt
- **SQLite connection** stored in `st.session_state.conn` with `check_same_thread=False`
- **API keys** never in code — always via `st.secrets` or sidebar input at runtime
- **Langfuse** tracing is optional — app works normally if keys are absent

## Testing rules
- Always mock `core.agent.plan`, `core.agent.generate_sql`, `core.agent.fix_sql` in agent tests
- Test `_parse_plan()` directly for planner logic (no LLM needed)
- Test `make_chart()` directly for chart logic (no LLM needed)
- `data/` folder is gitignored — sample files live there

## Self-healing loop
1. `generate_sql()` → SQL
2. `validate_sql()` → raises `UnsafeSQLError` if not safe
3. `run_query()` → DataFrame or raises exception
4. On exception: `fix_sql(bad_sql, error)` → new SQL → retry
5. Max retries: `config.MAX_RETRIES` (default 3)

## SQL guard rules
- Blocks: `INSERT`, `UPDATE`, `DELETE`, `DROP`, `CREATE`, `ALTER`, `TRUNCATE`, `REPLACE`, `MERGE`, `GRANT`, `REVOKE`
- Blocks: `WITH RECURSIVE` (DoS risk)
- Blocks: multiple statements (semicolons after stripping trailing one)
- Allows: `SELECT`, `WITH` (CTEs)

## Secrets layout (.streamlit/secrets.toml)
```toml
ANTHROPIC_API_KEY = ""
GROQ_API_KEY      = ""
GEMINI_API_KEY    = ""
HF_API_KEY        = ""
LANGFUSE_PUBLIC_KEY = ""
LANGFUSE_SECRET_KEY = ""
LANGFUSE_HOST       = "https://cloud.langfuse.com"
```

## What has been intentionally decided
- Single query per question (no multi-query yet)
- Always go through the planner (no routing for simple vs complex questions)
- Chart types: bar, line, scatter, pie
- Table named after the uploaded filename (sanitized)
- `data/` is gitignored — never commit sample data
