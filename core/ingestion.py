import re
import sqlite3
from pathlib import Path

import pandas as pd


def sanitize_table_name(filename: str) -> str:
    """Convert a filename into a valid SQLite table name."""
    name = Path(filename).stem  # strip extension
    name = re.sub(r"[^a-zA-Z0-9_]", "_", name)  # replace invalid chars with _
    if name[0].isdigit():
        name = f"t_{name}"  # table names can't start with a digit
    return name.lower()


def load_file(file, conn: sqlite3.Connection) -> str:
    """
    Read a CSV or Excel file and load it into SQLite.

    Args:
        file: Streamlit UploadedFile object.
        conn: SQLite connection (in-memory or file-based).

    Returns:
        The name of the created SQLite table.
    """
    filename = file.name

    if filename.endswith(".csv"):
        df = pd.read_csv(file)
    elif filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(file)
    else:
        raise ValueError(f"Unsupported file type: {filename}")

    table_name = sanitize_table_name(filename)
    df.to_sql(table_name, conn, if_exists="replace", index=False)

    return table_name
