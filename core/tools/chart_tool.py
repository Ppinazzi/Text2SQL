import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from core.tools.viz_planner import VizPlanResult


def make_chart(df: pd.DataFrame, viz: VizPlanResult) -> go.Figure | None:
    """
    Generate a Plotly figure from a DataFrame and a VizPlanResult.

    Returns None if the DataFrame is empty or required columns are missing.

    Args:
        df: The query result DataFrame.
        viz: The VizPlanResult from the viz planner with exact column mappings.

    Returns:
        A Plotly Figure, or None if a chart cannot be generated.
    """
    if df.empty:
        return None

    if viz.x_column not in df.columns or viz.y_column not in df.columns:
        return None

    if viz.chart_type == "bar":
        return px.bar(df, x=viz.x_column, y=viz.y_column, title=viz.title)

    if viz.chart_type == "horizontal_bar":
        return px.bar(
            df.sort_values(viz.y_column, ascending=True),
            x=viz.y_column,
            y=viz.x_column,
            orientation="h",
            title=viz.title,
        )

    if viz.chart_type == "stacked_bar":
        color_col = viz.color_column if viz.color_column in df.columns else None
        return px.bar(
            df,
            x=viz.x_column,
            y=viz.y_column,
            color=color_col,
            barmode="relative",  # 100% stacked
            title=viz.title,
        )

    if viz.chart_type == "line":
        return px.line(df, x=viz.x_column, y=viz.y_column, title=viz.title)

    if viz.chart_type == "scatter":
        return px.scatter(df, x=viz.x_column, y=viz.y_column, title=viz.title)

    if viz.chart_type == "pie":
        return px.pie(df, names=viz.x_column, values=viz.y_column, title=viz.title)

    return None
