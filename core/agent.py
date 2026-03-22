import sqlite3
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from langfuse import get_client, observe

import config
from core.guard import validate_sql
from core.llm import fix_sql, generate_sql
from core.planner import plan
from core.query import run_query
from core.tools.chart_tool import make_chart
from core.tools.summary_tool import summarize


@dataclass
class AgentResult:
    """Holds the outcome of a run() call."""
    sql: str
    dataframe: pd.DataFrame | None = None
    chart: Any | None = None  # Plotly Figure, or None if no chart
    summary: str = ""
    attempts: int = 1
    success: bool = True
    error: str = ""
    healing_log: list[str] = field(default_factory=list)


@observe(name="agent.run", capture_input=False, capture_output=False)
def run(
    question: str,
    schema: str,
    conn: sqlite3.Connection,
    provider: str,
    api_key: str,
) -> AgentResult:
    """
    Agentic loop: plan → generate SQL → validate → execute → self-heal → chart.

    Steps:
    1. Planner decides if the answer needs a chart and what kind.
    2. Generate SQL from the question.
    3. Validate SQL safety (SELECT only, no injection).
    4. Execute SQL against SQLite.
    5. If execution fails, send the error back to the LLM and retry.
    6. If a chart was planned, generate it from the result DataFrame.

    Args:
        question: The user's plain-language question.
        schema: The database schema description (from core.schema).
        conn: The SQLite connection holding the data.
        provider: One of the keys in config.PROVIDERS.
        api_key: The API key for the selected provider.

    Returns:
        AgentResult with the final SQL, DataFrame, optional chart, and healing log.
    """
    get_client().update_current_span(
        input={"question": question},
        metadata={"provider": provider},
    )

    # Step 1: plan — decide if a chart is needed (runs in parallel with intent)
    plan_result = plan(question, schema, provider, api_key)

    # Step 2: generate SQL — pass column hints so aliases match the planner's predictions
    column_hints = (
        {"x_column": plan_result.x_column, "y_column": plan_result.y_column}
        if plan_result.needs_chart
        else None
    )
    sql = generate_sql(question, schema, provider, api_key, column_hints=column_hints)

    if sql.startswith("ERROR:"):
        return AgentResult(sql=sql, success=False, error=sql)

    healing_log = []

    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            # Step 3: guard — reject non-SELECT SQL before touching the database
            validate_sql(sql)

            # Step 4: execute
            df = run_query(sql, conn)

            # Step 5: generate chart if planned
            chart = make_chart(df, plan_result)

            # Step 6: summarize result in plain language
            summary = summarize(question, df, provider, api_key)

            get_client().update_current_span(
                output={"sql": sql, "success": True, "attempts": attempt, "has_chart": chart is not None},
            )
            return AgentResult(
                sql=sql,
                dataframe=df,
                chart=chart,
                summary=summary,
                attempts=attempt,
                success=True,
                healing_log=healing_log,
            )

        except Exception as e:
            error_msg = str(e)
            healing_log.append(
                f"Attempt {attempt} failed.\nSQL: {sql}\nError: {error_msg}"
            )

            if attempt == config.MAX_RETRIES:
                get_client().update_current_span(
                    output={"sql": sql, "success": False, "attempts": attempt, "error": error_msg},
                )
                get_client().update_current_span(level="ERROR")
                return AgentResult(
                    sql=sql,
                    attempts=attempt,
                    success=False,
                    error=error_msg,
                    healing_log=healing_log,
                )

            # Step 6: ask the LLM to fix the SQL
            sql = fix_sql(question, schema, sql, error_msg, provider, api_key)
