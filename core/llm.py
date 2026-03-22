import anthropic
from google import genai
from groq import Groq
from huggingface_hub import InferenceClient
from langfuse import get_client, observe

import config

SYSTEM_PROMPT = """You are an expert SQL assistant. Your job is to translate natural language questions into valid SQLite SQL queries.

Rules:
- Return ONLY the raw SQL query — no explanation, no markdown, no code fences.
- Use only the tables and columns that exist in the provided schema.
- Write clean, correct SQLite syntax.
- If the question cannot be answered with the available schema, or is ambiguous, \
return exactly: ERROR: <brief explanation>

Result quality:
- Always include identifying or contextual columns (e.g. name, id, title, label) \
alongside the requested data, even if the user did not explicitly ask for them. \
A result table should be human-readable on its own, not just a column of numbers.
- Prefer SELECT <relevant columns> over SELECT * unless the user asks for everything.
- When ranking, filtering, or aggregating rows, include the columns that make \
each row meaningful in context.

Handling ambiguous text filters:
- When filtering a text column by a geographic or categorical value that may have \
multiple representations (e.g. the user says "America" but the column may contain \
"USA", "United States", or "US"), use LIKE with wildcards or OR across common variants. \
Example: country LIKE '%US%' OR country LIKE '%America%' OR country = 'United States'
- Never assume an exact match when the user's term is a common alias or abbreviation.
"""


@observe(name="generate_sql", capture_input=False)
def generate_sql(
    question: str,
    schema: str,
    provider: str,
    api_key: str,
    column_hints: dict | None = None,
) -> str:
    """
    Generate a SQL query from a natural language question using the selected provider.

    Args:
        question: The user's plain-language question.
        schema: The database schema description (from core.schema).
        provider: One of the keys in config.PROVIDERS.
        api_key: The API key for the selected provider.
        column_hints: Optional dict with 'x_column' and 'y_column' keys from the planner.
                      When provided, the SQL must alias aggregated columns to match these names
                      so that chart rendering works correctly.

    Returns:
        A SQL string, or a string starting with "ERROR:" if generation failed.
    """
    get_client().update_current_span(
        input={"question": question, "schema": schema},
        metadata={"provider": provider, "model": config.PROVIDERS[provider]["model"]},
    )

    prompt = f"Schema:\n{schema}\n\nQuestion: {question}"
    if column_hints:
        prompt += (
            f"\n\nIMPORTANT: The result must include columns named exactly:"
            f" '{column_hints['x_column']}' and '{column_hints['y_column']}'."
            f" Use AS aliases if needed so these exact names appear in the output."
        )

    if provider == "Anthropic":
        result = _anthropic(prompt, api_key)
    elif provider == "Groq":
        result = _groq(prompt, api_key)
    elif provider == "Gemini":
        result = _gemini(prompt, api_key)
    elif provider == "HuggingFace":
        result = _huggingface(prompt, api_key)
    else:
        raise ValueError(f"Unknown provider: {provider}")
    return _clean_sql(result)


FIX_PROMPT_TEMPLATE = """The following SQLite SQL query produced an error.

Schema:
{schema}

Original question: {question}

Broken SQL:
{sql}

Error message:
{error}

Return the corrected SQL query only — no explanation, no markdown, no code fences."""


@observe(name="fix_sql", capture_input=False)
def fix_sql(
    question: str,
    schema: str,
    bad_sql: str,
    error: str,
    provider: str,
    api_key: str,
) -> str:
    """
    Ask the LLM to fix a SQL query that produced an error.

    Args:
        question: The original user question.
        schema: The database schema description.
        bad_sql: The SQL query that failed.
        error: The error message returned by SQLite.
        provider: One of the keys in config.PROVIDERS.
        api_key: The API key for the selected provider.

    Returns:
        A corrected SQL string.
    """
    get_client().update_current_span(
        input={"question": question, "bad_sql": bad_sql, "error": error},
        metadata={"provider": provider, "model": config.PROVIDERS[provider]["model"]},
    )

    prompt = FIX_PROMPT_TEMPLATE.format(
        schema=schema,
        question=question,
        sql=bad_sql,
        error=error,
    )

    if provider == "Anthropic":
        result = _anthropic(prompt, api_key)
    elif provider == "Groq":
        result = _groq(prompt, api_key)
    elif provider == "Gemini":
        result = _gemini(prompt, api_key)
    elif provider == "HuggingFace":
        result = _huggingface(prompt, api_key)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    return _clean_sql(result)


# ── Provider implementations ──────────────────────────────────────────────────

def _anthropic(prompt: str, api_key: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=config.PROVIDERS["Anthropic"]["model"],
        max_tokens=config.MAX_TOKENS,
        system=system_prompt,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text.strip()


def _groq(prompt: str, api_key: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=config.PROVIDERS["Groq"]["model"],
        max_tokens=config.MAX_TOKENS,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content.strip()


def _gemini(prompt: str, api_key: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=config.PROVIDERS["Gemini"]["model"],
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            system_instruction=system_prompt,
        ),
    )
    return response.text.strip()


def _huggingface(prompt: str, api_key: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    client = InferenceClient(
        model=config.PROVIDERS["HuggingFace"]["model"],
        token=api_key,
    )
    response = client.chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        max_tokens=config.MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean_sql(text: str) -> str:
    """
    Strip markdown code fences if a model wrapped the SQL despite instructions.
    E.g.: ```sql SELECT ... ``` → SELECT ...
    """
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [line for line in lines if not line.startswith("```")]
        text = "\n".join(lines).strip()
    return text
