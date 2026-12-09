"""
services/analytics.py
=====================
All the maths of the project: monthly reports, month-to-month comparison,
budget tracking, unusual-spending alerts, next-month estimates and the
written insights.

Only Pandas and NumPy are used, and every number is derived from rows
that are actually in MySQL. Nothing here invents a figure.

The four "intelligent" features and the plain formula behind each:

    comparison  ((current - previous) / previous) * 100
    budget      spent / budget * 100, alert at 80% and 100%
    anomaly     current > mean + 1.5 * standard deviation
    prediction  a straight line fitted through the last few months
"""

import numpy as np
import pandas as pd

import config
import database
from utils import date_utils

EXPENSE_COLUMNS = ["id", "date", "merchant", "description", "amount",
                   "category", "source"]


def _text(value):
    """
    Turn a database value into a safe string.

    A NULL merchant comes back from MySQL as None, but once the rows are
    inside a Pandas DataFrame it becomes NaN - and `NaN or ""` returns
    NaN, because NaN is truthy. That is how "nan" ended up printed in the
    middle of a report. This helper is the fix.
    """
    if value is None:
        return ""
    try:
        if isinstance(value, float) and np.isnan(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in ("nan", "none", "nat") else text


# ==========================================================================
#  1. Getting the data into Pandas
# ==========================================================================

def expenses_dataframe(user_id, start_date=None, end_date=None):
    """
    Pull rows out of MySQL and hand them to Pandas.

    Always returns a DataFrame with the same columns, even when the user
    has no expenses yet - that way every function below can assume the
    columns exist and never has to check for None.
    """
    rows = database.get_expenses(user_id, start_date, end_date)

    if not rows:
        empty = pd.DataFrame(columns=EXPENSE_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        empty["amount"] = empty["amount"].astype(float)
        return empty

    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["amount"] = frame["amount"].astype(float)
    return frame


def items_dataframe(user_id, start_date=None, end_date=None):
    """The same, but for the individual lines of receipts."""
    rows = database.get_expense_items(user_id, start_date, end_date)
    if not rows:
        return pd.DataFrame(columns=["id", "expense_id", "item_name",
                                     "amount", "category", "date", "merchant"])
    frame = pd.DataFrame(rows)
    frame["amount"] = frame["amount"].astype(float)
    return frame


def month_frame(user_id, year, month):
    """Just one calendar month of expenses."""
    start, end = date_utils.month_bounds(year, month)
    return expenses_dataframe(user_id, start, end)


# ==========================================================================
#  2. Monthly summary  (specification section 10)
# ==========================================================================

def monthly_summary(user_id, year=None, month=None, reference=None):
    """
    Everything the monthly report needs, in one dictionary.
    """
    reference = reference or date_utils.today()
    year = year or reference.year
    month = month or reference.month

    frame = month_frame(user_id, year, month)

    summary = {
        "year": year,
        "month": month,
        "label": date_utils.month_label(year, month),
        "total": 0.0,
        "transactions": 0,
        "by_category": {},
        "top_category": None,
        "top_category_amount": 0.0,
        "biggest_expense": None,
        "average_daily": 0.0,
        "days_elapsed": date_utils.days_elapsed_in_month(year, month, reference),
        "is_current_month": (year, month) == (reference.year, reference.month),
        "has_data": False,
    }

    if frame.empty:
        return summary

    summary["has_data"] = True
    summary["total"] = round(float(frame["amount"].sum()), 2)
    summary["transactions"] = int(len(frame))

    # Category-wise total, biggest first.
    by_category = (frame.groupby("category")["amount"].sum()
                        .sort_values(ascending=False))
    summary["by_category"] = {category: round(float(value), 2)
                              for category, value in by_category.items()}

    if len(by_category):
        summary["top_category"] = str(by_category.index[0])
        summary["top_category_amount"] = round(float(by_category.iloc[0]), 2)

    # The single largest transaction.
    biggest_row = frame.loc[frame["amount"].idxmax()]
    summary["biggest_expense"] = {
        "amount": round(float(biggest_row["amount"]), 2),
        "category": str(biggest_row["category"]),
        "description": _text(biggest_row.get("description")),
        "merchant": _text(biggest_row.get("merchant")),
        "date": biggest_row["date"].date(),
    }

    # Average per DAY, not per transaction. For a month still running we
    # divide by the days so far, otherwise the average looks artificially
    # small on the 3rd of the month.
    days = max(summary["days_elapsed"], 1)
    summary["average_daily"] = round(summary["total"] / days, 2)

    return summary


# ==========================================================================
#  3. Month-to-month comparison  (specification section 11)
# ==========================================================================

def percentage_change(current, previous):
    """
    ((current - previous) / previous) * 100

    Returns None when the previous value is zero, because dividing by
    zero is undefined - "infinite % increase" is not a useful sentence to
    send a user.
    """
    if previous is None or previous == 0:
        return None
    return round(((float(current) - float(previous)) / float(previous)) * 100, 2)


def compare_with_previous(user_id, year=None, month=None, reference=None):
    """
    Compare a month with the one before it, overall and per category.
    """
    reference = reference or date_utils.today()
    year = year or reference.year
    month = month or reference.month

    previous_year, previous_month = date_utils.previous_month(year, month)

    current = monthly_summary(user_id, year, month, reference)
    previous = monthly_summary(user_id, previous_year, previous_month, reference)

    categories = set(current["by_category"]) | set(previous["by_category"])
    per_category = []
    for category in categories:
        now = current["by_category"].get(category, 0.0)
        before = previous["by_category"].get(category, 0.0)
        per_category.append({
            "category": category,
            "current": now,
            "previous": before,
            "change": round(now - before, 2),
            "percent": percentage_change(now, before),
        })

    per_category.sort(key=lambda row: abs(row["change"]), reverse=True)

    return {
        "current_label": current["label"],
        "previous_label": previous["label"],
        "current_total": current["total"],
        "previous_total": previous["total"],
        "change": round(current["total"] - previous["total"], 2),
        "percent": percentage_change(current["total"], previous["total"]),
        "categories": per_category,
        "has_previous": previous["has_data"],
    }


# ==========================================================================
#  4. Budget tracking  (specification section 14)
# ==========================================================================

def budget_status(user, year=None, month=None, reference=None):
    """
    How much of the monthly budget is gone.
    `user` is the dictionary returned by database.get_or_create_user().
    """
    reference = reference or date_utils.today()
    year = year or reference.year
    month = month or reference.month

    budget = float(user.get("monthly_budget") or 0.0)
    summary = monthly_summary(user["id"], year, month, reference)
    spent = summary["total"]

    status = {
        "has_budget": budget > 0,
        "budget": round(budget, 2),
        "spent": round(spent, 2),
        "remaining": round(budget - spent, 2),
        "percent_used": round((spent / budget) * 100, 2) if budget > 0 else None,
        "label": summary["label"],
        "days_left": 0,
    }

    if status["has_budget"] and status["percent_used"] is not None:
        days_in_month = date_utils.month_bounds(year, month)[1].day
        status["days_left"] = max(days_in_month - summary["days_elapsed"], 0)
        if status["days_left"] > 0 and status["remaining"] > 0:
            status["safe_daily_spend"] = round(
                status["remaining"] / status["days_left"], 2)

    return status


def check_budget_alert(user, reference=None):
    """
    Should we warn the user right now?

    Returns the alert text, or None. The level we last warned about is
    stored on the users row so the same warning is not repeated after
    every single expense - only when a NEW threshold is crossed.
    """
    reference = reference or date_utils.today()
    status = budget_status(user, reference.year, reference.month, reference)

    if not status["has_budget"] or status["percent_used"] is None:
        return None

    percent = status["percent_used"]
    month_key = date_utils.month_key(reference)

    # A new month resets the warnings.
    already_sent = user.get("alert_level_sent") or 0
    if user.get("alert_month") != month_key:
        already_sent = 0

    crossed = [level for level in config.BUDGET_ALERT_LEVELS
               if percent >= level and level > already_sent]
    if not crossed:
        return None

    level = max(crossed)
    database.update_budget_alert(user["id"], month_key, level)

    if percent >= 100:
        return (
            "🚨 Budget Exceeded\n"
            "You have crossed your monthly budget.\n\n"
            "Budget: {}\nSpent: {}\nOver by: {}"
        ).format(config.money_short(status["budget"]),
                 config.money_short(status["spent"]),
                 config.money_short(abs(status["remaining"])))

    return (
        "⚠️ Budget Alert\n"
        "You have used {:.0f}% of your monthly budget.\n\n"
        "Budget: {}\nSpent: {}\nRemaining: {}"
    ).format(percent,
             config.money_short(status["budget"]),
             config.money_short(status["spent"]),
             config.money_short(status["remaining"]))


# ==========================================================================
#  5. Monthly history (used by anomalies and prediction)
# ==========================================================================

def monthly_totals(user_id, months_back=6, reference=None, include_current=False):
    """
    Total spending for each of the last `months_back` COMPLETED months.

    Returns a list of dictionaries, oldest first:
        [{"year": 2026, "month": 6, "label": "June 2026", "total": 21000.0}, ...]

    The month that is still running is left out by default - half a month
    of data would drag every average down and make the trend meaningless.
    """
    reference = reference or date_utils.today()
    frame = expenses_dataframe(user_id)

    results = []
    last_offset = 0 if include_current else 1
    for step in range(months_back, last_offset - 1, -1):
        year, month = date_utils.shift_month(reference.year, reference.month, -step)
        if not include_current and (year, month) == (reference.year, reference.month):
            continue

        if frame.empty:
            total = 0.0
        else:
            mask = ((frame["date"].dt.year == year)
                    & (frame["date"].dt.month == month))
            total = round(float(frame.loc[mask, "amount"].sum()), 2)

        results.append({"year": year, "month": month,
                        "label": date_utils.month_label(year, month),
                        "total": total})

    return results


def active_months(user_id, reference=None, exclude_current=True):
    """
    Months in which the user recorded at least one expense.

    Used by the anomaly check: a month where the user did not use the bot
    at all must not be counted as "spent zero on food".
    """
    reference = reference or date_utils.today()
    frame = expenses_dataframe(user_id)
    if frame.empty:
        return []

    keys = sorted({(int(row.year), int(row.month))
                   for row in frame["date"].dt.to_period("M").dt.to_timestamp()})
    if exclude_current:
        keys = [key for key in keys
                if key != (reference.year, reference.month)]
    return keys


def category_history(user_id, category, reference=None, exclude_current=True):
    """
    What the user spent on ONE category in each active month.
    Returns [(year, month, total), ...] oldest first.
    """
    frame = expenses_dataframe(user_id)
    if frame.empty:
        return []

    history = []
    for year, month in active_months(user_id, reference, exclude_current):
        mask = ((frame["date"].dt.year == year)
                & (frame["date"].dt.month == month)
                & (frame["category"] == category))
        history.append((year, month, round(float(frame.loc[mask, "amount"].sum()), 2)))
    return history


# ==========================================================================
#  6. Unusual spending detection  (specification section 12)
# ==========================================================================

def detect_anomalies(user_id, year=None, month=None, reference=None):
    """
    Find categories where this month is unusually high.

    The rule, in one line:

        flag it when   current  >  average + 1.5 x standard deviation

    Standard deviation is the natural measure of "how much this number
    normally jumps around". If your food bill is always 3,400-3,600 the
    deviation is small, so 4,200 is genuinely odd. If it swings between
    2,000 and 6,000 every month, 4,200 is perfectly normal. A fixed
    percentage rule cannot tell those two situations apart - this can.

    Two extra guards stop silly alerts:
        * at least ANOMALY_MIN_MONTHS months of history
        * the gap must be at least ANOMALY_MIN_DIFFERENCE rupees
    """
    reference = reference or date_utils.today()
    year = year or reference.year
    month = month or reference.month

    current = monthly_summary(user_id, year, month, reference)
    if not current["has_data"]:
        return []

    anomalies = []

    for category, current_amount in current["by_category"].items():
        history = category_history(user_id, category, reference)
        values = [total for _, _, total in history]

        if len(values) < config.ANOMALY_MIN_MONTHS:
            continue

        average = float(np.mean(values))
        # ddof=1 is the SAMPLE standard deviation, the right one when the
        # numbers are a sample of the user's habits rather than the whole
        # population. With a single month it is undefined, hence the check.
        deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

        if deviation > 0:
            threshold = average + config.ANOMALY_STD_MULTIPLIER * deviation
        else:
            # Every past month was identical - use a flat 30% margin.
            threshold = average * 1.3

        difference = current_amount - average
        percent = percentage_change(current_amount, average)

        if current_amount <= threshold:
            continue
        if difference < config.ANOMALY_MIN_DIFFERENCE:
            continue
        if percent is not None and percent < config.ANOMALY_MIN_PERCENT:
            continue

        anomalies.append({
            "category": category,
            "current": round(current_amount, 2),
            "average": round(average, 2),
            "std": round(deviation, 2),
            "threshold": round(threshold, 2),
            "difference": round(difference, 2),
            "percent": percent,
            "months_used": len(values),
            "usual_low": round(max(average - deviation, 0), 2),
            "usual_high": round(average + deviation, 2),
        })

    anomalies.sort(key=lambda row: row["difference"], reverse=True)
    return anomalies


def format_anomaly_alert(anomaly):
    """Turn one anomaly dictionary into the WhatsApp warning."""
    return (
        "⚠️ Spending Alert\n"
        "Your {} spending this month is significantly higher than usual.\n\n"
        "Current: {}\n"
        "Usual average: {}\n"
        "Usual range: {} - {}\n\n"
        "(based on your last {} months)"
    ).format(anomaly["category"].lower(),
             config.money_short(anomaly["current"]),
             config.money_short(anomaly["average"]),
             config.money_short(anomaly["usual_low"]),
             config.money_short(anomaly["usual_high"]),
             anomaly["months_used"])


# ==========================================================================
#  7. Next month estimate  (specification section 13)
# ==========================================================================

def predict_next_month(user_id, reference=None):
    """
    A simple, honest estimate of next month's total.

    Method:
        3 or more completed months -> fit a straight line through them
                                      (numpy.polyfit, degree 1) and read
                                      off the next point
        2 months                   -> average of the two
        1 month                    -> repeat that month
        0 months                   -> project the current month's daily
                                      rate over a full month

    The straight-line answer is then clamped to between 0.6x and 1.6x of
    the recent average, so three rising months can never predict an
    absurd number.

    This is an ESTIMATE and the bot always says so.
    """
    reference = reference or date_utils.today()
    history = [row for row in monthly_totals(user_id, months_back=6,
                                             reference=reference)
               if row["total"] > 0]

    next_year, next_month = date_utils.shift_month(
        reference.year, reference.month, 1)

    result = {
        "label": date_utils.month_label(next_year, next_month),
        "estimate": None,
        "method": None,
        "history": history,
        "months_used": len(history),
    }

    if len(history) >= 3:
        recent = history[-6:]
        x = np.arange(len(recent), dtype=float)
        y = np.array([row["total"] for row in recent], dtype=float)

        slope, intercept = np.polyfit(x, y, 1)      # least-squares line
        raw = float(slope * len(recent) + intercept)

        average = float(np.mean(y[-3:]))
        estimate = min(max(raw, average * 0.6), average * 1.6)

        # An estimate with paise in it pretends to a precision it does not
        # have, so round it to the nearest 10 rupees.
        result.update({
            "estimate": float(round(max(estimate, 0.0) / 10.0) * 10),
            "method": "trend",
            "slope": round(float(slope), 2),
            "recent_average": round(average, 2),
        })

    elif len(history) == 2:
        estimate = (history[0]["total"] + history[1]["total"]) / 2
        result.update({"estimate": float(round(estimate / 10.0) * 10),
                       "method": "average"})

    elif len(history) == 1:
        result.update({"estimate": round(history[0]["total"], 2),
                       "method": "single_month"})

    else:
        current = monthly_summary(user_id, reference=reference)
        if current["has_data"]:
            days_in_month = date_utils.month_bounds(
                reference.year, reference.month)[1].day
            estimate = current["average_daily"] * days_in_month
            result.update({"estimate": float(round(estimate / 10.0) * 10),
                           "method": "run_rate"})

    return result


def current_month_projection(user_id, reference=None):
    """
    Where the CURRENT month is heading if the user keeps up this pace.
    (daily average so far) x (days in the month)
    """
    reference = reference or date_utils.today()
    summary = monthly_summary(user_id, reference=reference)
    if not summary["has_data"]:
        return None
    days_in_month = date_utils.month_bounds(reference.year, reference.month)[1].day
    return round(summary["average_daily"] * days_in_month, 2)


# ==========================================================================
#  8. Written insights  (specification section 17)
# ==========================================================================

def generate_insights(user_id, user=None, reference=None, limit=5):
    """
    Short sentences about the user's month. Every one of them is produced
    from a number that came out of the database - there is no template
    that fires without data behind it.
    """
    reference = reference or date_utils.today()
    summary = monthly_summary(user_id, reference=reference)

    if not summary["has_data"]:
        return ["No expenses recorded this month yet. "
                "Send me something like: Spent ₹450 on dinner"]

    insights = []

    # 1. Biggest category, and how big a slice it is.
    if summary["top_category"]:
        share = (summary["top_category_amount"] / summary["total"]) * 100
        insights.append(
            "{} {} was your highest spending category this month ({} — {:.0f}% of the total).".format(
                config.CATEGORY_EMOJI.get(summary["top_category"], "💡"),
                summary["top_category"],
                config.money_short(summary["top_category_amount"]),
                share)
        )

    # 2. The category that moved the most since last month.
    comparison = compare_with_previous(user_id, reference=reference)
    if comparison["has_previous"]:
        movers = [row for row in comparison["categories"]
                  if row["percent"] is not None and abs(row["percent"]) >= 15
                  and abs(row["change"]) >= 200]
        if movers:
            mover = movers[0]
            arrow = "📈" if mover["percent"] > 0 else "📉"
            word = "increased" if mover["percent"] > 0 else "decreased"
            insights.append(
                "{} Your {} expenses {} by {:.2f}% compared with {}.".format(
                    arrow, mover["category"], word, abs(mover["percent"]),
                    comparison["previous_label"].split()[0])
            )

    # 3. Daily average.
    insights.append("💰 Your average daily spending was {}.".format(
        config.money_short(summary["average_daily"])))

    # 4. Budget usage.
    if user:
        status = budget_status(user, reference=reference)
        if status["has_budget"] and status["percent_used"] is not None:
            if status["percent_used"] >= 80:
                insights.append(
                    "⚠️ You have already used {:.0f}% of your monthly budget.".format(
                        status["percent_used"]))
            else:
                insights.append(
                    "✅ You have used {:.0f}% of your budget, {} still available.".format(
                        status["percent_used"],
                        config.money_short(status["remaining"])))

    # 5. Item-level insight: which shop dominates the top category.
    start, end = date_utils.month_bounds(reference.year, reference.month)
    frame = expenses_dataframe(user_id, start, end)
    if summary["top_category"] and not frame.empty:
        top_rows = frame[frame["category"] == summary["top_category"]]
        named = top_rows[top_rows["merchant"].notna()
                         & (top_rows["merchant"].astype(str).str.strip() != "")]
        if len(named) >= 2:
            by_merchant = named.groupby("merchant")["amount"].sum() \
                               .sort_values(ascending=False)
            share = (float(by_merchant.iloc[0]) /
                     float(top_rows["amount"].sum())) * 100
            if share >= 30:
                insights.append(
                    "🏪 {} alone makes up {:.0f}% of your {} spending.".format(
                        by_merchant.index[0], share, summary["top_category"]))

    # 6. Biggest single expense.
    biggest = summary["biggest_expense"]
    if biggest and biggest["amount"] >= summary["total"] * 0.2:
        label = biggest["merchant"] or biggest["description"] or biggest["category"]
        insights.append(
            "🔍 One expense — {} at {} — was {:.0f}% of everything you spent.".format(
                config.money_short(biggest["amount"]), label,
                (biggest["amount"] / summary["total"]) * 100))

    return insights[:limit]


# ==========================================================================
#  9. The monthly report text  (specification section 16)
# ==========================================================================

def format_monthly_report(user_id, year=None, month=None, user=None,
                          reference=None):
    """Build the full WhatsApp report for one month."""
    reference = reference or date_utils.today()
    year = year or reference.year
    month = month or reference.month

    summary = monthly_summary(user_id, year, month, reference)

    if not summary["has_data"]:
        return "📊 {}\n\nNo expenses recorded for this month yet.".format(
            summary["label"].upper())

    lines = ["📊 {} EXPENSE SUMMARY".format(summary["label"].upper()), ""]
    lines.append("Total Spending: {}".format(config.money_short(summary["total"])))
    lines.append("Transactions: {}".format(summary["transactions"]))
    lines.append("")

    for category, amount in summary["by_category"].items():
        share = (amount / summary["total"]) * 100
        lines.append("{} {}: {}  ({:.0f}%)".format(
            config.CATEGORY_EMOJI.get(category, "•"), category,
            config.money_short(amount), share))

    lines.append("")
    lines.append("Highest Spending: {}".format(summary["top_category"]))

    biggest = summary["biggest_expense"]
    if biggest:
        label = biggest["merchant"] or biggest["description"] or biggest["category"]
        lines.append("Biggest Expense: {} ({})".format(
            config.money_short(biggest["amount"]), label))

    lines.append("Average Daily Spending: {}".format(
        config.money_short(summary["average_daily"])))

    # Comparison with the previous month.
    comparison = compare_with_previous(user_id, year, month, reference)
    if comparison["has_previous"] and comparison["percent"] is not None:
        sign = "+" if comparison["percent"] >= 0 else ""
        lines.append("Compared with {}: {}{:.2f}%".format(
            comparison["previous_label"].split()[0], sign, comparison["percent"]))

    # Budget line.
    if user:
        status = budget_status(user, year, month, reference)
        if status["has_budget"]:
            lines.append("")
            lines.append("Budget: {} | Spent: {} | Left: {}".format(
                config.money_short(status["budget"]),
                config.money_short(status["spent"]),
                config.money_short(status["remaining"])))

    return "\n".join(lines)
