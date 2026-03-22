"""
Tests for core/guard.py — SQL safety validation.
"""

import pytest

from core.guard import UnsafeSQLError, validate_sql


# ── Safe queries — should pass ────────────────────────────────────────────────

def test_valid_select():
    validate_sql("SELECT name, salary FROM employees")

def test_valid_select_with_where():
    validate_sql("SELECT * FROM employees WHERE department = 'Engineering'")

def test_valid_select_with_subquery():
    validate_sql("SELECT name FROM employees WHERE salary > (SELECT AVG(salary) FROM employees)")


# ── Blocked statements — should raise ────────────────────────────────────────

@pytest.mark.parametrize("sql", [
    "DROP TABLE employees",
    "DELETE FROM employees",
    "INSERT INTO employees VALUES ('Eve', 'HR', 50000)",
    "UPDATE employees SET salary = 0",
    "ALTER TABLE employees ADD COLUMN age INT",
    "TRUNCATE TABLE employees",
    "CREATE TABLE new_table (id INT)",
])
def test_blocked_statements(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


# ── CTEs — should pass ───────────────────────────────────────────────────────

def test_valid_cte():
    validate_sql("""
        WITH avg_salary AS (SELECT AVG(salary) FROM employees)
        SELECT name FROM employees WHERE salary > (SELECT * FROM avg_salary)
    """)

def test_blocked_recursive_cte():
    with pytest.raises(UnsafeSQLError):
        validate_sql("WITH RECURSIVE r AS (SELECT 1 UNION ALL SELECT 1) SELECT * FROM r")


# ── Injection attempts — should raise ────────────────────────────────────────

@pytest.mark.parametrize("sql", [
    "SELECT * FROM employees; DROP TABLE employees",
    "SELECT name FROM employees; DELETE FROM employees",
])
def test_injection_via_semicolon(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)
