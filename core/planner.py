import json
from dataclasses import dataclass

from langfuse import get_client, observe

import config
from core.llm import _anthropic, _clean_sql, _gemini, _groq, _huggingface

PLANNER_PROMPT = """You are a data analysis planner. Given a user question and a database schema, decide whether the answer would benefit from a chart visualization.

Available chart types: bar, line, scatter, pie.

Chart decision rules — be decisive, default to YES for chart when in doubt:
- ALWAYS use "bar" when the question involves a GROUP BY, comparison across categories, \
averages/counts/sums per group (e.g. "average salary by department", "how many employees per country")
- ALWAYS use "line" for trends over time or ordered sequences (e.g. "sales per month")
- ALWAYS use "scatter" for correlations between two numeric columns (e.g. "salary vs years of experience")
- Use "pie" ONLY for proportions of a whole with 6 or fewer categories (e.g. "share of employees per department")
- Use needs_chart: false ONLY for: single-value results, raw row lookups with no aggregation, \
or questions explicitly asking to "list" or "show" specific records

Column name rules — critical for chart rendering:
- x_column and y_column must exactly match the column names that the SQL query will produce
- If the query uses an alias (e.g. AVG(salary) AS average_salary), use the alias (average_salary)
- If the query uses no alias (e.g. COUNT(*)), use the exact SQLite default (e.g. COUNT(*))
- Prefer simple aliases: assume the SQL will alias AVG(salary) as average_salary, COUNT(*) as count, SUM(x) as total_x

Return ONLY a valid JSON object — no explanation, no markdown, no code fences.

If no chart is needed:
{"needs_chart": false}

If a chart is needed:
{
  "needs_chart": true,
  "chart_type": "bar" | "line" | "scatter" | "pie",
  "x_column": "<exact column name as it will appear in the query result>",
  "y_column": "<exact column name as it will appear in the query result>",
  "title": "<short descriptive chart title>"
}
"""


@dataclass
class PlanResult:
    """Holds the planner's decision about chart visualization."""
    needs_chart: bool
    chart_type: str = ""
    x_column: str = ""
    y_column: str = ""
    title: str = ""


@observe(name="planner", capture_input=False)
def plan(question: str, schema: str, provider: str, api_key: str) -> PlanResult:
    """
    Ask the LLM to decide if the question needs a chart and what kind.

    Args:
        question: The user's plain-language question.
        schema: The database schema description.
        provider: One of the keys in config.PROVIDERS.
        api_key: The API key for the selected provider.

    Returns:
        A PlanResult with the chart decision and specs.
    """
    get_client().update_current_span(
        input={"question": question},
        metadata={"provider": provider},
    )

    prompt = f"Schema:\n{schema}\n\nQuestion: {question}"

    if provider == "Anthropic":
        raw = _anthropic(prompt, api_key, system_prompt=PLANNER_PROMPT)
    elif provider == "Groq":
        raw = _groq(prompt, api_key, system_prompt=PLANNER_PROMPT)
    elif provider == "Gemini":
        raw = _gemini(prompt, api_key, system_prompt=PLANNER_PROMPT)
    elif provider == "HuggingFace":
        raw = _huggingface(prompt, api_key, system_prompt=PLANNER_PROMPT)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    return _parse_plan(raw)


def _parse_plan(raw: str) -> PlanResult:
    """Parse the LLM JSON response into a PlanResult. Falls back to no-chart on error."""
    try:
        # Strip accidental markdown fences
        cleaned = _clean_sql(raw)  # reuse the fence stripper
        data = json.loads(cleaned)
        if not data.get("needs_chart"):
            return PlanResult(needs_chart=False)
        return PlanResult(
            needs_chart=True,
            chart_type=data.get("chart_type", "bar"),
            x_column=data.get("x_column", ""),
            y_column=data.get("y_column", ""),
            title=data.get("title", ""),
        )
    except (json.JSONDecodeError, KeyError):
        # If the planner fails, degrade gracefully — just skip the chart
        return PlanResult(needs_chart=False)
