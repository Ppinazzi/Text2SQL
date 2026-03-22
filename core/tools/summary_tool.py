import pandas as pd
from langfuse import get_client, observe

from core.llm import _anthropic, _gemini, _groq, _huggingface

SUMMARY_PROMPT = """You are a data analyst. Given a user question and a query result, \
write a concise plain-language summary of the findings.

Rules:
- 1-3 sentences maximum.
- Focus on the key insight — use specific numbers from the data.
- Do not say "the query shows" or "the results indicate" — just state the finding directly.
- If the result is empty, say so clearly.
"""

_MAX_ROWS_IN_PROMPT = 20


@observe(name="summary_tool", capture_input=False)
def summarize(
    question: str,
    df: pd.DataFrame,
    provider: str,
    api_key: str,
) -> str:
    """
    Ask the LLM to summarize a DataFrame result in plain language.

    Args:
        question: The original user question.
        df: The query result DataFrame.
        provider: One of the keys in config.PROVIDERS.
        api_key: The API key for the selected provider.

    Returns:
        A plain-language summary string.
    """
    get_client().update_current_span(
        input={"question": question, "rows": len(df), "columns": list(df.columns)},
        metadata={"provider": provider},
    )

    if df.empty:
        return "The query returned no results."

    prompt = (
        f"Question: {question}\n\n"
        f"Result ({len(df)} row(s)):\n"
        f"{_df_to_text(df)}"
    )

    if provider == "Anthropic":
        return _anthropic(prompt, api_key, system_prompt=SUMMARY_PROMPT)
    if provider == "Groq":
        return _groq(prompt, api_key, system_prompt=SUMMARY_PROMPT)
    if provider == "Gemini":
        return _gemini(prompt, api_key, system_prompt=SUMMARY_PROMPT)
    if provider == "HuggingFace":
        return _huggingface(prompt, api_key, system_prompt=SUMMARY_PROMPT)

    raise ValueError(f"Unknown provider: {provider}")


def _df_to_text(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a compact string for the LLM prompt."""
    sample = df.head(_MAX_ROWS_IN_PROMPT)
    return sample.to_string(index=False)
