"""
Tests for core/tools/summary_tool.py — plain-language result summarization.

LLM calls are mocked so tests run offline with no API key required.
"""

from unittest.mock import patch

import pandas as pd
import pytest

from core.tools.summary_tool import summarize, _df_to_text


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def df():
    return pd.DataFrame({
        "department": ["Engineering", "Marketing", "HR"],
        "avg_salary": [100000, 75000, 65000],
    })


# ── summarize() ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("provider,mock_path", [
    ("Anthropic",   "core.tools.summary_tool._anthropic"),
    ("Groq",        "core.tools.summary_tool._groq"),
    ("Gemini",      "core.tools.summary_tool._gemini"),
    ("HuggingFace", "core.tools.summary_tool._huggingface"),
])
def test_summarize_calls_correct_provider(provider, mock_path, df):
    with patch(mock_path, return_value="Engineering pays the most.") as mock:
        result = summarize("avg salary by dept", df, provider, "fake-key")
    assert result == "Engineering pays the most."
    mock.assert_called_once()


def test_summarize_empty_dataframe():
    """Empty DataFrame should return a fixed message without calling the LLM."""
    empty_df = pd.DataFrame({"department": [], "avg_salary": []})
    with patch("core.tools.summary_tool._groq") as mock:
        result = summarize("avg salary by dept", empty_df, "Groq", "fake-key")
    assert "no results" in result.lower()
    mock.assert_not_called()


def test_summarize_unknown_provider(df):
    with pytest.raises(ValueError, match="Unknown provider"):
        summarize("question", df, "UnknownProvider", "fake-key")


# ── _df_to_text() ─────────────────────────────────────────────────────────────

def test_df_to_text_includes_column_names(df):
    text = _df_to_text(df)
    assert "department" in text
    assert "avg_salary" in text


def test_df_to_text_truncates_large_dataframe():
    """DataFrames larger than _MAX_ROWS_IN_PROMPT should be truncated."""
    from core.tools.summary_tool import _MAX_ROWS_IN_PROMPT
    large_df = pd.DataFrame({"x": range(_MAX_ROWS_IN_PROMPT + 10)})
    text = _df_to_text(large_df)
    # Only MAX_ROWS_IN_PROMPT rows should appear
    assert text.count("\n") <= _MAX_ROWS_IN_PROMPT
