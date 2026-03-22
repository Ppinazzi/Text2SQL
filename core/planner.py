import json
from dataclasses import dataclass, field

from langfuse import get_client, observe

import config
from core.llm import _anthropic, _clean_sql, _gemini, _groq, _huggingface

DATA_PLANNER_PROMPT = """You are a data analytics planner. Given a user question and a database schema, \
decide whether the answer would benefit from a chart and — if so — specify exactly what data shape \
the SQL query must return to support that visualization.

## Chart types and when to use them:

TREND over time → "line"
  The question asks how a metric changes over a time dimension (date, month, year, quarter).
  Examples: "sales per month", "defect rate over time", "production trend by year"

COMPARISON across categories → "bar" or "horizontal_bar"
  Use "bar" when: few categories (≤8), counts or sums, time-ordered labels.
    Examples: "how many units per shift", "total output by line"
  Use "horizontal_bar" when: many categories (>8), OR metric is a rate/percentage/ranking.
    Examples: "defect rate by product type", "top 10 machines by downtime"

COMPOSITION — breakdown into sub-groups → "stacked_bar"
  The question asks how a category splits into sub-groups across multiple groups.
  Examples: "pass vs fail by product", "quality grade distribution by shift", "defect type by line"
  Requires three dimensions: main category, sub-group, and a numeric value (count or percentage).

PART OF A WHOLE — single total only → "pie"
  Use only when showing shares of one total with 5 or fewer categories.
  Examples: "proportion of defect types overall", "revenue share by product"

RELATIONSHIP between two numeric variables → "scatter"
  Examples: "temperature vs defect rate", "pressure vs cycle time"

NO CHART → needs_chart: false
  Single scalar result, raw row lookup, "list"/"find"/"show me record" questions.

## Output format:

Return ONLY a valid JSON object — no explanation, no markdown, no code fences.

No chart:
{"needs_chart": false}

Chart needed:
{
  "needs_chart": true,
  "chart_type": "<bar|horizontal_bar|stacked_bar|line|scatter|pie>",
  "required_dimensions": [
    "<column_name>: <description of what this column must contain>"
  ]
}

The required_dimensions list tells the SQL generator exactly what columns to produce.
Each entry is a short instruction, e.g.:
  "product_type: the main category (x-axis)"
  "status: sub-group label, e.g. 'Passed' or 'Failed' (color dimension)"
  "percentage: share of each sub-group within the category, numeric 0-100"
  "defect_rate: number of defects divided by total parts, as a decimal"
"""


@dataclass
class DataPlanResult:
    """Holds the data planner's decision about what the SQL query must return."""
    needs_chart: bool
    chart_type: str = ""
    required_dimensions: list[str] = field(default_factory=list)


@observe(name="data_planner", capture_input=False, capture_output=False)
def data_plan(question: str, schema: str, provider: str, api_key: str) -> DataPlanResult:
    """
    Decide whether the question needs a chart and what data shape the SQL must return.

    Args:
        question: The user's plain-language question.
        schema: The database schema description.
        provider: One of the keys in config.PROVIDERS.
        api_key: The API key for the selected provider.

    Returns:
        A DataPlanResult describing the required data shape.
    """
    get_client().update_current_span(
        input={"question": question},
        metadata={"provider": provider},
    )

    prompt = f"Schema:\n{schema}\n\nQuestion: {question}"

    if provider == "Anthropic":
        raw = _anthropic(prompt, api_key, system_prompt=DATA_PLANNER_PROMPT)
    elif provider == "Groq":
        raw = _groq(prompt, api_key, system_prompt=DATA_PLANNER_PROMPT)
    elif provider == "Gemini":
        raw = _gemini(prompt, api_key, system_prompt=DATA_PLANNER_PROMPT)
    elif provider == "HuggingFace":
        raw = _huggingface(prompt, api_key, system_prompt=DATA_PLANNER_PROMPT)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    result = _parse_data_plan(raw)
    get_client().update_current_span(
        output={"needs_chart": result.needs_chart, "chart_type": result.chart_type},
    )
    return result


def _parse_data_plan(raw: str) -> DataPlanResult:
    """Parse the LLM JSON response into a DataPlanResult. Falls back to no-chart on error."""
    try:
        cleaned = _clean_sql(raw)
        data = json.loads(cleaned)
        if not data.get("needs_chart"):
            return DataPlanResult(needs_chart=False)
        return DataPlanResult(
            needs_chart=True,
            chart_type=data.get("chart_type", "bar"),
            required_dimensions=data.get("required_dimensions", []),
        )
    except (json.JSONDecodeError, KeyError):
        return DataPlanResult(needs_chart=False)
