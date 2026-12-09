"""
database.py
===========
Every conversation with MySQL happens in this file and nowhere else.

We use **mysql-connector-python** and plain SQL strings. There is no ORM
(no SQLAlchemy), so you can read a function here and know exactly which
query is sent to the server - which is exactly what you want when someone
asks you "and what does this line do?" in an interview.

Two rules are followed everywhere in this file:

1.  Every value that comes from the user is passed as a **parameter**
    (the %s placeholders), never glued into the SQL string. That is what
    stops SQL injection.
2.  Every connection is opened inside a `with` block, so it is always
    closed again even if the query raises an error.

Run `python database.py --init` once to create the database and tables.
"""

import json
import os
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from decimal import Decimal

import mysql.connector

import config


class DatabaseError(Exception):
    """Raised when MySQL is unreachable or a query fails."""


# ==========================================================================
#  1. Connections
# ==========================================================================

def get_connection(use_database=True):
    """
    Open a new connection to MySQL.

    use_database=False is used only by init_database(), because at that
    moment the `expense_tracker` database does not exist yet.
    """
    settings = {
        "host": config.MYSQL_HOST,
        "port": config.MYSQL_PORT,
        "user": config.MYSQL_USER,
        "password": config.MYSQL_PASSWORD,
        "charset": "utf8mb4",
        "collation": "utf8mb4_unicode_ci",
        "autocommit": False,
    }
    if use_database:
        settings["database"] = config.MYSQL_DATABASE

    try:
        return mysql.connector.connect(**settings)
    except mysql.connector.Error as error:
        raise DatabaseError("Could not connect to MySQL: {}".format(error))


@contextmanager
def get_cursor(commit=False, dictionary=True, use_database=True):
    """
    A small helper so that every query looks the same:

        with get_cursor(commit=True) as cursor:
            cursor.execute("INSERT ...", (a, b))

    It opens a connection, gives you a cursor, then commits (if asked),
    rolls back on error, and always closes everything afterwards.
    """
    connection = get_connection(use_database=use_database)
    cursor = connection.cursor(dictionary=dictionary)
    try:
        yield cursor
        if commit:
            connection.commit()
    except mysql.connector.Error as error:
        connection.rollback()
        raise DatabaseError("Query failed: {}".format(error))
    finally:
        cursor.close()
        connection.close()


def check_connection():
    """
    Used by the /health endpoint. Returns (True, "ok") or (False, reason).
    """
    try:
        with get_cursor() as cursor:
            cursor.execute("SELECT 1 AS ok")
            cursor.fetchall()
        return True, "connected"
    except DatabaseError as error:
        return False, str(error)


# ==========================================================================
#  2. Creating the schema
# ==========================================================================

def _split_sql_statements(sql_text):
    """
    Split a .sql file into individual statements.

    We remove the `--` comment lines first, then split on ';'. This is
    simple on purpose - our schema file contains no semicolons inside
    strings, so nothing clever is needed.
    """
    lines = []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or stripped == "":
            continue
        lines.append(line)
    joined = "\n".join(lines)
    return [part.strip() for part in joined.split(";") if part.strip()]


def init_database(sql_path=None):
    """
    Create the database and all four tables by executing database.sql.

    Safe to run more than once: every statement uses IF NOT EXISTS.
    """
    if sql_path is None:
        sql_path = os.path.join(config.BASE_DIR, "database.sql")

    with open(sql_path, "r", encoding="utf-8") as handle:
        statements = _split_sql_statements(handle.read())

    connection = get_connection(use_database=False)
    cursor = connection.cursor()
    try:
        for statement in statements:
            cursor.execute(statement)
        connection.commit()
    except mysql.connector.Error as error:
        connection.rollback()
        raise DatabaseError("Could not create schema: {}".format(error))
    finally:
        cursor.close()
        connection.close()

    return len(statements)


# ==========================================================================
#  3. Small conversion helpers
# ==========================================================================
#  MySQL gives us DECIMAL values as Python `Decimal` objects and DATE
#  values as `date` objects. Pandas and json are happier with float and
#  ISO strings, so we normalise every row as it leaves this file.
# --------------------------------------------------------------------------

def _clean(row):
    """Turn Decimal -> float in a single row dictionary."""
    if row is None:
        return None
    cleaned = {}
    for key, value in row.items():
        if isinstance(value, Decimal):
            cleaned[key] = float(value)
        else:
            cleaned[key] = value
    return cleaned


def _clean_all(rows):
    return [_clean(row) for row in rows]


# ==========================================================================
#  4. users
# ==========================================================================

def get_or_create_user(whatsapp_number, name=None):
    """
    Find the user by phone number, or create the row the first time this
    number ever messages the bot. Always returns a dictionary.
    """
    with get_cursor(commit=True) as cursor:
        cursor.execute(
            "SELECT * FROM users WHERE whatsapp_number = %s",
            (whatsapp_number,),
        )
        user = cursor.fetchone()

        if user is None:
            cursor.execute(
                "INSERT INTO users (name, whatsapp_number) VALUES (%s, %s)",
                (name, whatsapp_number),
            )
            new_id = cursor.lastrowid
            cursor.execute("SELECT * FROM users WHERE id = %s", (new_id,))
            user = cursor.fetchone()

        # If we learned the person's WhatsApp profile name later on, save it.
        elif name and not user.get("name"):
            cursor.execute(
                "UPDATE users SET name = %s WHERE id = %s", (name, user["id"])
            )
            user["name"] = name

    return _clean(user)


def get_user(user_id):
    with get_cursor() as cursor:
        cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))
        return _clean(cursor.fetchone())


def get_all_users():
    with get_cursor() as cursor:
        cursor.execute("SELECT * FROM users ORDER BY id")
        return _clean_all(cursor.fetchall())


def set_monthly_budget(user_id, amount):
    """Store the budget and reset this month's alert state."""
    with get_cursor(commit=True) as cursor:
        cursor.execute(
            "UPDATE users SET monthly_budget = %s, alert_level_sent = 0 "
            "WHERE id = %s",
            (float(amount), user_id),
        )
    return True


def update_budget_alert(user_id, month_key, level):
    """Remember that we already sent the `level`% alert for `month_key`."""
    with get_cursor(commit=True) as cursor:
        cursor.execute(
            "UPDATE users SET alert_level_sent = %s, alert_month = %s "
            "WHERE id = %s",
            (int(level), month_key, user_id),
        )
    return True


def set_user_name(user_id, name):
    with get_cursor(commit=True) as cursor:
        cursor.execute("UPDATE users SET name = %s WHERE id = %s", (name, user_id))
    return True


# ==========================================================================
#  5. expenses
# ==========================================================================

def insert_expense(user_id, expense_date, amount, category,
                   description=None, merchant=None,
                   source="text", receipt_image=None):
    """
    Insert one expense and return its new id.
    `expense_date` may be a date object or a 'YYYY-MM-DD' string.
    """
    if isinstance(expense_date, datetime):
        expense_date = expense_date.date()

    with get_cursor(commit=True) as cursor:
        cursor.execute(
            """
            INSERT INTO expenses
                (user_id, date, merchant, description, amount,
                 category, source, receipt_image)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                user_id,
                expense_date,
                merchant,
                description,
                float(amount),
                category,
                source,
                receipt_image,
            ),
        )
        return cursor.lastrowid


def insert_expense_items(expense_id, items):
    """
    Insert the individual receipt lines.

    `items` is a list of dictionaries:
        [{"item_name": "Rice", "amount": 650.0, "category": "Groceries"}, ...]
    """
    if not items:
        return 0

    rows = [
        (
            expense_id,
            item.get("item_name") or item.get("name") or "item",
            float(item.get("amount", 0.0)),
            item.get("category", config.DEFAULT_CATEGORY),
        )
        for item in items
    ]

    with get_cursor(commit=True) as cursor:
        cursor.executemany(
            "INSERT INTO expense_items (expense_id, item_name, amount, category) "
            "VALUES (%s, %s, %s, %s)",
            rows,
        )
    return len(rows)


def get_expense(expense_id):
    with get_cursor() as cursor:
        cursor.execute("SELECT * FROM expenses WHERE id = %s", (expense_id,))
        expense = _clean(cursor.fetchone())
        if expense is None:
            return None
        cursor.execute(
            "SELECT * FROM expense_items WHERE expense_id = %s ORDER BY id",
            (expense_id,),
        )
        expense["items"] = _clean_all(cursor.fetchall())
    return expense


def get_expenses(user_id, start_date=None, end_date=None):
    """
    All expenses for a user, optionally limited to a date range.
    Returned oldest first, which is what Pandas wants for trends.
    """
    sql = "SELECT * FROM expenses WHERE user_id = %s"
    params = [user_id]

    if start_date is not None:
        sql += " AND date >= %s"
        params.append(start_date)
    if end_date is not None:
        sql += " AND date <= %s"
        params.append(end_date)

    sql += " ORDER BY date ASC, id ASC"

    with get_cursor() as cursor:
        cursor.execute(sql, tuple(params))
        return _clean_all(cursor.fetchall())


def get_expense_items(user_id, start_date=None, end_date=None):
    """
    All receipt lines for a user, joined back to their parent expense so
    that we can filter by date.
    """
    sql = """
        SELECT i.id, i.expense_id, i.item_name, i.amount, i.category,
               e.date, e.merchant
        FROM expense_items i
        JOIN expenses e ON e.id = i.expense_id
        WHERE e.user_id = %s
    """
    params = [user_id]

    if start_date is not None:
        sql += " AND e.date >= %s"
        params.append(start_date)
    if end_date is not None:
        sql += " AND e.date <= %s"
        params.append(end_date)

    sql += " ORDER BY e.date ASC, i.id ASC"

    with get_cursor() as cursor:
        cursor.execute(sql, tuple(params))
        return _clean_all(cursor.fetchall())


def get_recent_expenses(user_id, limit=5):
    with get_cursor() as cursor:
        cursor.execute(
            "SELECT * FROM expenses WHERE user_id = %s "
            "ORDER BY date DESC, id DESC LIMIT %s",
            (user_id, int(limit)),
        )
        return _clean_all(cursor.fetchall())


def get_biggest_expense(user_id, start_date=None, end_date=None):
    sql = "SELECT * FROM expenses WHERE user_id = %s"
    params = [user_id]
    if start_date is not None:
        sql += " AND date >= %s"
        params.append(start_date)
    if end_date is not None:
        sql += " AND date <= %s"
        params.append(end_date)
    sql += " ORDER BY amount DESC LIMIT 1"

    with get_cursor() as cursor:
        cursor.execute(sql, tuple(params))
        return _clean(cursor.fetchone())


def get_merchant_total(user_id, merchant_text, start_date=None, end_date=None):
    """
    Total spent at a shop. Uses LIKE so "abc" also matches
    "ABC Supermarket". Also looks in the description, because a text
    expense ("paid 300 at Reliance") has no merchant column filled in.
    """
    pattern = "%" + merchant_text.strip().lower() + "%"
    sql = """
        SELECT COUNT(*) AS transactions, COALESCE(SUM(amount), 0) AS total
        FROM expenses
        WHERE user_id = %s
          AND (LOWER(COALESCE(merchant, '')) LIKE %s
               OR LOWER(COALESCE(description, '')) LIKE %s)
    """
    params = [user_id, pattern, pattern]
    if start_date is not None:
        sql += " AND date >= %s"
        params.append(start_date)
    if end_date is not None:
        sql += " AND date <= %s"
        params.append(end_date)

    with get_cursor() as cursor:
        cursor.execute(sql, tuple(params))
        return _clean(cursor.fetchone())


def delete_expense(user_id, expense_id):
    """Delete one expense (its items disappear too, via ON DELETE CASCADE)."""
    with get_cursor(commit=True) as cursor:
        cursor.execute(
            "DELETE FROM expenses WHERE id = %s AND user_id = %s",
            (expense_id, user_id),
        )
        return cursor.rowcount > 0


# ==========================================================================
#  6. Duplicate detection  (see section 19 of the specification)
# ==========================================================================

def find_possible_duplicate(user_id, expense_date, amount, label,
                            window_days=None):
    """
    Look for an expense by the same user, for the same amount, at the same
    shop, within +/- `window_days` days.

    `label` is the merchant name if we have one, otherwise the description.
    That single rule covers both receipts and typed messages.
    """
    if window_days is None:
        window_days = config.DUPLICATE_WINDOW_DAYS

    if isinstance(expense_date, datetime):
        expense_date = expense_date.date()
    if isinstance(expense_date, str):
        expense_date = datetime.strptime(expense_date, "%Y-%m-%d").date()

    start = expense_date - timedelta(days=window_days)
    end = expense_date + timedelta(days=window_days)
    label = (label or "").strip().lower()

    with get_cursor() as cursor:
        cursor.execute(
            """
            SELECT * FROM expenses
            WHERE user_id = %s
              AND date BETWEEN %s AND %s
              AND ABS(amount - %s) < 0.01
              AND LOWER(COALESCE(NULLIF(merchant, ''), description, '')) = %s
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id, start, end, float(amount), label),
        )
        return _clean(cursor.fetchone())


# ==========================================================================
#  7. pending_expenses  (the "do you want to add it again?" waiting room)
# ==========================================================================

def save_pending_expense(user_id, payload):
    """Park an expense as JSON until the user answers yes / no."""
    clear_pending_expense(user_id)  # only one question at a time
    with get_cursor(commit=True) as cursor:
        cursor.execute(
            "INSERT INTO pending_expenses (user_id, payload) VALUES (%s, %s)",
            (user_id, json.dumps(payload, default=str)),
        )
        return cursor.lastrowid


def get_pending_expense(user_id):
    """Return the parked expense as a dictionary, or None."""
    with get_cursor() as cursor:
        cursor.execute(
            "SELECT * FROM pending_expenses WHERE user_id = %s "
            "ORDER BY id DESC LIMIT 1",
            (user_id,),
        )
        row = cursor.fetchone()

    if row is None:
        return None
    try:
        return json.loads(row["payload"])
    except (ValueError, TypeError):
        return None


def clear_pending_expense(user_id):
    with get_cursor(commit=True) as cursor:
        cursor.execute("DELETE FROM pending_expenses WHERE user_id = %s", (user_id,))
    return True


# ==========================================================================
#  8. Command line helper:  python database.py --init
# ==========================================================================

if __name__ == "__main__":
    import sys

    if "--init" in sys.argv:
        try:
            count = init_database()
            print("Database '{}' is ready ({} SQL statements executed)."
                  .format(config.MYSQL_DATABASE, count))
        except DatabaseError as error:
            print("ERROR:", error)
            sys.exit(1)
    else:
        ok, message = check_connection()
        print("MySQL connection:", "OK" if ok else "FAILED", "-", message)
        if not ok:
            print("Tip: run  python database.py --init  to create the database.")
            sys.exit(1)
