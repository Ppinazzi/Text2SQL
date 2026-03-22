import sqlite3


def get_schema(conn: sqlite3.Connection) -> str:
    """
    Return a human-readable schema description for all tables in the connection.

    The output is used as context in the LLM prompt so the model knows
    what tables and columns are available.
    """
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [row[0] for row in cursor.fetchall()]

    parts = []
    for table in tables:
        cursor.execute(f"PRAGMA table_info({table})")
        columns = cursor.fetchall()
        # col tuple: (cid, name, type, notnull, default_value, pk)
        cols_desc = ", ".join(f"{col[1]} ({col[2]})" for col in columns)
        parts.append(f"Table: {table}\nColumns: {cols_desc}")

    return "\n\n".join(parts)
