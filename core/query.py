import sqlite3

import pandas as pd


def run_query(sql: str, conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Execute a SQL query against the SQLite connection and return results.

    Args:
        sql: A valid SQL SELECT statement.
        conn: The SQLite connection holding the data.

    Returns:
        A pandas DataFrame with the query results.

    Raises:
        sqlite3.Error: If the SQL is invalid or execution fails.
    """
    return pd.read_sql_query(sql, conn)
