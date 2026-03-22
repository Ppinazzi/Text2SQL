"""
Tests for core/agent.py — the self-healing SQL loop.

LLM calls (data_plan, generate_sql, fix_sql, plan_viz, summarize) are mocked
so tests run offline with no API key required. SQLite uses a real in-memory database.
"""

import sqlite3
from unittest.mock import patch

import pandas as pd
import pytest

import config
from core.agent import run
from core.planner import DataPlanResult
from core.tools.viz_planner import VizPlanResult

MOCK_SUMMARY = "This is a mock summary."

# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def db():
    """In-memory SQLite database with a small employees table."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("""
        CREATE TABLE employees (
            name TEXT,
            department TEXT,
            salary INTEGER
        )
    """)
    conn.executemany(
        "INSERT INTO employees VALUES (?, ?, ?)",
        [
            ("Alice", "Engineering", 95000),
            ("Bob", "Marketing", 72000),
            ("Carol", "Engineering", 105000),
        ],
    )
    conn.commit()
    yield conn
    conn.close()


SCHEMA = "Table: employees\nColumns: name (TEXT), department (TEXT), salary (INTEGER)"
VALID_SQL = "SELECT name, salary FROM employees ORDER BY salary DESC"
BROKEN_SQL = "SELECT name, salary FORM employees"  # typo: FORM instead of FROM
VALID_SQL_WITH_DEPT = "SELECT department, salary FROM employees"

NO_CHART = DataPlanResult(needs_chart=False)
WITH_CHART = DataPlanResult(
    needs_chart=True,
    chart_type="bar",
    required_dimensions=["department: category", "salary: numeric metric"],
)
MOCK_VIZ = VizPlanResult(
    chart_type="bar",
    x_column="department",
    y_column="salary",
    title="Salary by Department",
)


# ── Test 1: happy path ────────────────────────────────────────────────────────

@patch("core.agent.summarize", return_value=MOCK_SUMMARY)
@patch("core.agent.data_plan", return_value=NO_CHART)
@patch("core.agent.generate_sql", return_value=VALID_SQL)
@patch("core.agent.fix_sql")
def test_success_on_first_attempt(mock_fix, mock_generate, mock_plan, mock_summarize, db):
    """Valid SQL on first attempt — no self-healing needed."""
    result = run(
        question="show all employees by salary",
        schema=SCHEMA,
        conn=db,
        provider="Groq",
        api_key="fake-key",
    )

    assert result.success is True
    assert result.attempts == 1
    assert result.healing_log == []
    assert isinstance(result.dataframe, pd.DataFrame)
    assert len(result.dataframe) == 3
    assert result.chart is None
    mock_fix.assert_not_called()


# ── Test 2: self-healing ──────────────────────────────────────────────────────

@patch("core.agent.summarize", return_value=MOCK_SUMMARY)
@patch("core.agent.data_plan", return_value=NO_CHART)
@patch("core.agent.generate_sql", return_value=BROKEN_SQL)
@patch("core.agent.fix_sql", return_value=VALID_SQL)
def test_self_healing_on_second_attempt(mock_fix, mock_generate, mock_plan, mock_summarize, db):
    """Broken SQL on first attempt, fixed SQL on second — one healing cycle."""
    result = run(
        question="show all employees by salary",
        schema=SCHEMA,
        conn=db,
        provider="Groq",
        api_key="fake-key",
    )

    assert result.success is True
    assert result.attempts == 2
    assert len(result.healing_log) == 1
    assert isinstance(result.dataframe, pd.DataFrame)
    mock_fix.assert_called_once()


# ── Test 3: max retries exceeded ──────────────────────────────────────────────

@patch("core.agent.data_plan", return_value=NO_CHART)
@patch("core.agent.generate_sql", return_value=BROKEN_SQL)
@patch("core.agent.fix_sql", return_value=BROKEN_SQL)
def test_failure_after_max_retries(mock_fix, mock_generate, mock_plan, db):
    """All attempts return broken SQL — agent gives up after MAX_RETRIES."""
    result = run(
        question="show all employees by salary",
        schema=SCHEMA,
        conn=db,
        provider="Groq",
        api_key="fake-key",
    )

    assert result.success is False
    assert result.attempts == config.MAX_RETRIES
    assert len(result.healing_log) == config.MAX_RETRIES
    assert result.dataframe is None
    assert result.chart is None
    assert mock_fix.call_count == config.MAX_RETRIES - 1


# ── Test 4: chart is generated when planner requests it ──────────────────────

@patch("core.agent.summarize", return_value=MOCK_SUMMARY)
@patch("core.agent.plan_viz", return_value=MOCK_VIZ)
@patch("core.agent.data_plan", return_value=WITH_CHART)
@patch("core.agent.generate_sql", return_value=VALID_SQL_WITH_DEPT)
@patch("core.agent.fix_sql")
def test_chart_generated_when_planned(mock_fix, mock_generate, mock_plan, mock_viz, mock_summarize, db):
    """Data planner requests a bar chart — viz planner maps columns — agent returns a chart."""
    result = run(
        question="show salary by department",
        schema=SCHEMA,
        conn=db,
        provider="Groq",
        api_key="fake-key",
    )

    assert result.success is True
    assert result.chart is not None
    mock_viz.assert_called_once()
