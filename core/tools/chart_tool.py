import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from core.planner import PlanResult


def make_chart(df: pd.DataFrame, plan: PlanResult) -> go.Figure | None:
    """
    Generate a Plotly figure from a DataFrame and a PlanResult.

    Returns None if:
    - The plan doesn't require a chart
    - The DataFrame is empty
    - The specified columns don't exist in the DataFrame

    Args:
        df: The query result DataFrame.
        plan: The PlanResult from the planner containing chart specs.

    Returns:
        A Plotly Figure, or None if a chart cannot be generated.
    """
    if not plan.needs_chart or df.empty:
        return None

    # Validate that the planned columns actually exist in the result
    missing = [col for col in [plan.x_column, plan.y_column] if col not in df.columns]
    if missing:
        return None

    if plan.chart_type == "bar":
        return px.bar(df, x=plan.x_column, y=plan.y_column, title=plan.title)

    if plan.chart_type == "line":
        return px.line(df, x=plan.x_column, y=plan.y_column, title=plan.title)

    if plan.chart_type == "scatter":
        return px.scatter(df, x=plan.x_column, y=plan.y_column, title=plan.title)

    if plan.chart_type == "pie":
        return px.pie(df, names=plan.x_column, values=plan.y_column, title=plan.title)

    return None
