import json
from dataclasses import dataclass

import pandas as pd
from langfuse import get_client, observe

import config
from core.llm import _anthropic, _clean_sql, _gemini, _groq, _huggingface

VIZ_PLANNER_PROMPT = """You are a data visualization specialist. Given a user question, a suggested \
chart type, and the actual query result (column names, types, sample rows), map the data columns \
to the correct chart axes.

Your job is NOT to re-decide the chart type — use the suggested one unless the data makes it \
clearly impossible (e.g. suggested stacked_bar but only one categorical column exists).

## Mapping rules by chart type:

bar / horizontal_bar:
  x_column: the categorical or label column
  y_column: the numeric metric column

line:
  x_column: the time or ordered column
  y_column: the numeric metric column

scatter:
  x_column: first numeric variable
  y_column: second numeric variable

pie:
  x_column: the category/label column
  y_column: the numeric value column

stacked_bar:
  x_column: the main category column (e.g. product_type)
  y_column: the numeric value column (e.g. percentage, count)
  color_column: the sub-group column (e.g. status, grade, defect_type)

## Output format:
Return ONLY a valid JSON object — no explanation, no markdown, no code fences.

For bar / horizontal_bar / line / scatter / pie:
{
  "chart_type": "<type>",
  "x_column": "<exact column name from the data>",
  "y_column": "<exact column name from the data>",
  "title": "<short descriptive chart title>"
}

For stacked_bar:
{
  "chart_type": "stacked_bar",
  "x_column": "<exact column name>",
  "y_column": "<exact column name>",
  "color_column": "<exact column name>",
  "title": "<short descriptive chart title>"
}
"""

_MAX_SAMPLE_ROWS = 5


@dataclass
class VizPlanResult:
    """Holds the viz planner's column mapping for chart rendering."""
    chart_type: str
    x_column: str
    y_column: str
    color_column: str = ""
    title: str = ""


@observe(name="viz_planner", capture_input=False, capture_output=False)
def plan_viz(
    question: str,
    df: pd.DataFrame,
    suggested_chart_type: str,
    provider: str,
    api_key: str,
) -> VizPlanResult | None:
    """
    Map actual DataFrame columns to chart axes.

    Runs after the SQL query so it works with real column names,
    not predicted ones.

    Args:
        question: The original user question.
        df: The query result DataFrame.
        suggested_chart_type: Chart type decided by the data planner.
        provider: One of the keys in config.PROVIDERS.
        api_key: The API key for the selected provider.

    Returns:
        A VizPlanResult with exact column mappings, or None if mapping fails.
    """
    get_client().update_current_span(
        input={
            "question": question,
            "suggested_chart_type": suggested_chart_type,
            "columns": list(df.columns),
        },
        metadata={"provider": provider},
    )

    df_description = _describe_dataframe(df)
    prompt = (
        f"Question: {question}\n\n"
        f"Suggested chart type: {suggested_chart_type}\n\n"
        f"Query result:\n{df_description}"
    )

    if provider == "Anthropic":
        raw = _anthropic(prompt, api_key, system_prompt=VIZ_PLANNER_PROMPT)
    elif provider == "Groq":
        raw = _groq(prompt, api_key, system_prompt=VIZ_PLANNER_PROMPT)
    elif provider == "Gemini":
        raw = _gemini(prompt, api_key, system_prompt=VIZ_PLANNER_PROMPT)
    elif provider == "HuggingFace":
        raw = _huggingface(prompt, api_key, system_prompt=VIZ_PLANNER_PROMPT)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    result = _parse_viz_plan(raw, df)
    get_client().update_current_span(
        output={"chart_type": result.chart_type if result else None,
                "x_column": result.x_column if result else None,
                "y_column": result.y_column if result else None},
    )
    return result


def _describe_dataframe(df: pd.DataFrame) -> str:
    """Produce a compact description of the DataFrame for the LLM prompt."""
    lines = [f"Columns ({len(df)} rows):"]
    for col in df.columns:
        dtype = "numeric" if pd.api.types.is_numeric_dtype(df[col]) else "text"
        sample = df[col].dropna().unique()[:3].tolist()
        lines.append(f"  - {col} ({dtype}): e.g. {sample}")
    lines.append("\nFirst rows:")
    lines.append(df.head(_MAX_SAMPLE_ROWS).to_string(index=False))
    return "\n".join(lines)


def _parse_viz_plan(raw: str, df: pd.DataFrame) -> VizPlanResult | None:
    """Parse LLM response and validate columns exist in the DataFrame."""
    try:
        cleaned = _clean_sql(raw)
        data = json.loads(cleaned)

        x = data.get("x_column", "")
        y = data.get("y_column", "")
        color = data.get("color_column", "")

        # Validate required columns exist
        if x not in df.columns or y not in df.columns:
            return None
        if color and color not in df.columns:
            color = ""

        return VizPlanResult(
            chart_type=data.get("chart_type", "bar"),
            x_column=x,
            y_column=y,
            color_column=color,
            title=data.get("title", ""),
        )
    except (json.JSONDecodeError, KeyError):
        return None
