"""
Tests for core/tools/chart_tool.py — Plotly chart generation.
"""

import pandas as pd
import pytest

from core.planner import PlanResult
from core.tools.chart_tool import make_chart


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def df():
    return pd.DataFrame({
        "department": ["Engineering", "Marketing", "HR"],
        "salary": [95000, 72000, 65000],
        "headcount": [10, 5, 3],
    })


@pytest.fixture
def plan():
    return PlanResult(
        needs_chart=True,
        chart_type="bar",
        x_column="department",
        y_column="salary",
        title="Salary by Department",
    )


# ── No chart cases ────────────────────────────────────────────────────────────

def test_no_chart_when_not_planned(df):
    result = make_chart(df, PlanResult(needs_chart=False))
    assert result is None


def test_no_chart_when_dataframe_empty(plan):
    empty_df = pd.DataFrame({"department": [], "salary": []})
    result = make_chart(empty_df, plan)
    assert result is None


def test_no_chart_when_column_missing(df, plan):
    """x_column exists but y_column doesn't — should return None gracefully."""
    bad_plan = PlanResult(
        needs_chart=True,
        chart_type="bar",
        x_column="department",
        y_column="nonexistent_column",
        title="Test",
    )
    result = make_chart(df, bad_plan)
    assert result is None


# ── Chart types ───────────────────────────────────────────────────────────────

def test_bar_chart(df, plan):
    result = make_chart(df, plan)
    assert result is not None


def test_line_chart(df):
    line_plan = PlanResult(needs_chart=True, chart_type="line", x_column="department", y_column="salary", title="Trend")
    result = make_chart(df, line_plan)
    assert result is not None


def test_scatter_chart(df):
    scatter_plan = PlanResult(needs_chart=True, chart_type="scatter", x_column="salary", y_column="headcount", title="Scatter")
    result = make_chart(df, scatter_plan)
    assert result is not None


def test_pie_chart(df):
    pie_plan = PlanResult(needs_chart=True, chart_type="pie", x_column="department", y_column="salary", title="Share")
    result = make_chart(df, pie_plan)
    assert result is not None


def test_unknown_chart_type_returns_none(df):
    unknown_plan = PlanResult(needs_chart=True, chart_type="radar", x_column="department", y_column="salary", title="?")
    result = make_chart(df, unknown_plan)
    assert result is None
