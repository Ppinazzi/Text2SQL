import re

# SQL statements that are never allowed — this app is read-only.
_BLOCKED_STATEMENTS = re.compile(
    r"^\s*(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE|REPLACE|MERGE|GRANT|REVOKE)\b"
    r"|WITH\s+RECURSIVE\b",
    re.IGNORECASE,
)

_SELECT_STATEMENT = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)


class UnsafeSQLError(ValueError):
    """Raised when generated SQL contains a forbidden statement."""
    pass


def validate_sql(sql: str) -> None:
    """
    Ensure the SQL is a safe, single read-only SELECT statement.

    Raises UnsafeSQLError if:
    - The statement contains multiple statements (semicolon injection)
    - The statement is not a SELECT
    - The statement starts with a blocked keyword (DROP, DELETE, etc.)

    Args:
        sql: The SQL string to validate.
    """
    # Strip a trailing semicolon (LLMs sometimes add one) then reject any remaining semicolons
    # as they indicate multi-statement injection: SELECT ...; DROP TABLE ...
    cleaned = sql.rstrip().rstrip(";")
    if ";" in cleaned:
        raise UnsafeSQLError(
            f"SQL contains multiple statements, which is not allowed.\nSQL: {sql}"
        )

    if _BLOCKED_STATEMENTS.search(cleaned):
        raise UnsafeSQLError(
            f"Generated SQL contains a forbidden operation. Only SELECT is allowed.\nSQL: {sql}"
        )

    if not _SELECT_STATEMENT.match(cleaned):
        raise UnsafeSQLError(
            f"Generated SQL is not a SELECT statement.\nSQL: {sql}"
        )
