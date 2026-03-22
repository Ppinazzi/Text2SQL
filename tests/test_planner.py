"""
Tests for core/planner.py — JSON plan parsing.

The LLM call is not tested here (that would require a real API key).
We test _parse_plan() directly, which is the logic that matters.
"""

import pytest

from core.planner import PlanResult, _parse_plan


# ── No chart needed ───────────────────────────────────────────────────────────

def test_parse_no_chart():
    result = _parse_plan('{"needs_chart": false}')
    assert result.needs_chart is False


# ── Chart needed ──────────────────────────────────────────────────────────────

def test_parse_bar_chart():
    raw = '{"needs_chart": true, "chart_type": "bar", "x_column": "department", "y_column": "salary", "title": "Salary by Dept"}'
    result = _parse_plan(raw)
    assert result.needs_chart is True
    assert result.chart_type == "bar"
    assert result.x_column == "department"
    assert result.y_column == "salary"
    assert result.title == "Salary by Dept"


@pytest.mark.parametrize("chart_type", ["bar", "line", "scatter", "pie"])
def test_parse_all_chart_types(chart_type):
    raw = f'{{"needs_chart": true, "chart_type": "{chart_type}", "x_column": "x", "y_column": "y", "title": "Test"}}'
    result = _parse_plan(raw)
    assert result.chart_type == chart_type


# ── Graceful degradation ──────────────────────────────────────────────────────

def test_parse_invalid_json_returns_no_chart():
    """Malformed JSON from LLM should degrade gracefully — no chart."""
    result = _parse_plan("this is not json at all")
    assert result.needs_chart is False


def test_parse_json_wrapped_in_fences():
    """Some models wrap JSON in markdown fences despite instructions."""
    raw = '```json\n{"needs_chart": false}\n```'
    result = _parse_plan(raw)
    assert result.needs_chart is False


def test_parse_empty_string_returns_no_chart():
    result = _parse_plan("")
    assert result.needs_chart is False
