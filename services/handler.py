"""
services/handler.py
===================
The brain of the bot: one message in, one or more replies out.

    handle_message(sender, text=...)        -> ["✅ Expense Recorded ..."]
    handle_message(sender, image_path=...)  -> ["✅ Expense Recorded ..."]

Everything above this file is transport (Flask, the Cloud API) and
everything below it is a specialist (OCR, NLP, ML, MySQL, Pandas). Keeping
the routing in one place means the WhatsApp webhook and the offline
simulator run the exact same code path - so if it works in the simulator
it works on WhatsApp.

Replies are returned as a LIST because one message can legitimately
produce several: the confirmation, then a budget warning, then an unusual
spending alert.
"""

import json
import os
from datetime import datetime

import config
import database
from services import analytics, classifier, nlp, ocr
from utils import date_utils

HELP_TEXT = (
    "👋 I am your expense assistant. Here is what I can do:\n\n"
    "📝 *Record an expense*\n"
    "   Spent ₹450 on dinner\n"
    "   Paid ₹800 electricity bill\n"
    "   Bought groceries for ₹1200 yesterday\n\n"
    "📸 *Send a receipt photo*\n"
    "   I read it with OCR and store every item\n\n"
    "💰 *Set a budget*\n"
    "   My monthly budget is ₹25000\n\n"
    "❓ *Ask me things*\n"
    "   How much did I spend this month?\n"
    "   How much did I spend on food?\n"
    "   Where did I spend the most?\n"
    "   What was my biggest expense?\n"
    "   How much did I spend at ABC Supermarket?\n"
    "   Show my August expenses\n"
    "   How much money do I have left?\n"
    "   Predict next month\n"
    "   Give me insights\n"
    "   Show recent expenses\n"
    "   Delete last"
)


# ==========================================================================
#  1. Formatting the replies
# ==========================================================================

def _format_expense_confirmation(expense, items=None, item_totals=None):
    """The '✅ Expense Recorded' message."""
    lines = ["✅ Expense Recorded"]

    if expense.get("merchant"):
        lines.append("🏪 {}".format(expense["merchant"]))

    lines.append("💰 {}".format(config.money_short(expense["amount"])))
    lines.append("📂 {} {}".format(
        config.CATEGORY_EMOJI.get(expense["category"], ""), expense["category"]
    ).strip())

    if expense.get("description") and not expense.get("merchant"):
        lines.append("📝 {}".format(expense["description"]))

    lines.append("📅 {}".format(date_utils.friendly_date(expense["date"])))

    if items:
        lines.append("")
        lines.append("Items:")
        for item in items[:15]:
            lines.append("• {} - {}".format(
                item["item_name"], config.money_short(item["amount"])))
        if len(items) > 15:
            lines.append("• ...and {} more".format(len(items) - 15))

    # Only worth showing when the receipt spans more than one category.
    if item_totals and len(item_totals) > 1:
        lines.append("")
        lines.append("Category split:")
        for category, amount in item_totals.items():
            lines.append("  {} {}: {}".format(
                config.CATEGORY_EMOJI.get(category, "•"), category,
                config.money_short(amount)))

    return "\n".join(lines)


def _format_duplicate_question(existing, new_expense):
    label = (existing.get("merchant") or existing.get("description")
             or existing.get("category"))
    return (
        "⚠️ This expense may already be recorded.\n\n"
        "{}\n{}\n{}\n\n"
        "Do you want to add it again? Reply *yes* or *no*."
    ).format(label,
             config.money_short(existing["amount"]),
             date_utils.format_date(existing["date"]))


# ==========================================================================
#  2. Saving an expense (shared by text and receipts)
# ==========================================================================

def _save_expense(user, payload):
    """
    Write one expense (and its items) to MySQL, then work out whether a
    budget warning or an unusual-spending alert should follow.
    Returns a list of reply messages.
    """
    expense_date = payload["date"]
    if isinstance(expense_date, str):
        expense_date = datetime.strptime(expense_date[:10], "%Y-%m-%d").date()

    expense_id = database.insert_expense(
        user_id=user["id"],
        expense_date=expense_date,
        amount=payload["amount"],
        category=payload["category"],
        description=payload.get("description"),
        merchant=payload.get("merchant"),
        source=payload.get("source", "text"),
        receipt_image=payload.get("receipt_image"),
    )

    items = payload.get("items") or []
    if items:
        database.insert_expense_items(expense_id, items)

    payload = dict(payload)
    payload["date"] = expense_date

    replies = [_format_expense_confirmation(
        payload, items, payload.get("item_totals"))]

    # ---- budget alert -------------------------------------------------
    # Re-read the user row so alert_level_sent is up to date.
    fresh_user = database.get_user(user["id"]) or user
    alert = analytics.check_budget_alert(fresh_user, reference=expense_date)
    if alert:
        replies.append(alert)

    # ---- unusual spending alert ---------------------------------------
    # Only fire when THIS expense is what pushed the category over the
    # line, so the same warning is not repeated all month.
    today = date_utils.today()
    if (expense_date.year, expense_date.month) == (today.year, today.month):
        for anomaly in analytics.detect_anomalies(user["id"]):
            if anomaly["category"] != payload["category"]:
                continue
            before = anomaly["current"] - payload["amount"]
            if before <= anomaly["threshold"]:
                replies.append(analytics.format_anomaly_alert(anomaly))
            break

    return replies


def _record_with_duplicate_check(user, payload):
    """
    Look for an identical expense first (section 19 of the spec).
    If one exists we do NOT save; we park the expense and ask the user.
    """
    label = payload.get("merchant") or payload.get("description") or ""

    existing = database.find_possible_duplicate(
        user_id=user["id"],
        expense_date=payload["date"],
        amount=payload["amount"],
        label=label,
    )

    if existing:
        database.save_pending_expense(user["id"], payload)
        return [_format_duplicate_question(existing, payload)]

    return _save_expense(user, payload)


# ==========================================================================
#  3. A photo arrived
# ==========================================================================

def handle_receipt(user, image_path, reference=None):
    """OCR -> regex -> ML -> MySQL, with a clear refusal when unsure."""
    reference = reference or date_utils.today()

    if not image_path or not os.path.exists(image_path):
        return [ocr.OCR_FAILURE_MESSAGE]

    result = ocr.process_receipt(image_path, reference)

    if not result.get("ok"):
        # Never store a guess. Ask for a better photo instead.
        print("[handler] OCR rejected the image: {}".format(result.get("reason")))
        return [result.get("message", ocr.OCR_FAILURE_MESSAGE)]

    # Item-level categories first, receipt-level as the fallback.
    receipt_text = "{} {}".format(
        result.get("merchant") or "",
        " ".join(item["item_name"] for item in result.get("items", [])),
    ).strip()

    whole_receipt = classifier.classify_expense(receipt_text)
    items = classifier.classify_items(result.get("items", []),
                                      fallback_category=whole_receipt["category"])
    item_totals = classifier.totals_by_category(items)
    category = (classifier.dominant_category(items, whole_receipt["category"])
                if items else whole_receipt["category"])

    payload = {
        "date": result["date"],
        "amount": result["total"],
        "category": category,
        "merchant": result.get("merchant"),
        "description": result.get("merchant") or "Receipt",
        "source": "receipt",
        "receipt_image": os.path.basename(image_path),
        "items": [{"item_name": item["item_name"], "amount": item["amount"],
                   "category": item["category"]} for item in items],
        "item_totals": item_totals,
    }

    return _record_with_duplicate_check(user, payload)


# ==========================================================================
#  4. Text messages: questions and expenses
# ==========================================================================

def _answer_month_total(user, month_reference):
    year, month = month_reference
    summary = analytics.monthly_summary(user["id"], year, month)

    if not summary["has_data"]:
        return "You have no expenses recorded for {}.".format(summary["label"])

    reply = "You spent {} in {} across {} transaction{}.".format(
        config.money_short(summary["total"]), summary["label"],
        summary["transactions"], "" if summary["transactions"] == 1 else "s")

    comparison = analytics.compare_with_previous(user["id"], year, month)
    if comparison["has_previous"] and comparison["percent"] is not None:
        arrow = "📈" if comparison["percent"] >= 0 else "📉"
        word = "more" if comparison["percent"] >= 0 else "less"
        reply += "\n{} That is {:.2f}% {} than {}.".format(
            arrow, abs(comparison["percent"]), word,
            comparison["previous_label"].split()[0])

    return reply


def _answer_category_summary(user, category, month_reference):
    year, month = month_reference
    summary = analytics.monthly_summary(user["id"], year, month)
    amount = summary["by_category"].get(category, 0.0)

    if amount == 0:
        return "You have not recorded any {} expenses in {}.".format(
            category, summary["label"])

    share = (amount / summary["total"]) * 100 if summary["total"] else 0
    reply = "{} You spent {} on {} in {} ({:.0f}% of the month).".format(
        config.CATEGORY_EMOJI.get(category, ""), config.money_short(amount),
        category, summary["label"], share)

    comparison = analytics.compare_with_previous(user["id"], year, month)
    for row in comparison["categories"]:
        if row["category"] == category and row["percent"] is not None:
            arrow = "📈" if row["percent"] >= 0 else "📉"
            word = "increased" if row["percent"] >= 0 else "decreased"
            reply += "\n{} Your {} spending {} by {:.2f}% compared with {}.".format(
                arrow, category.lower(), word, abs(row["percent"]),
                comparison["previous_label"].split()[0])
            break

    return reply


def _answer_top_category(user, month_reference):
    year, month = month_reference
    summary = analytics.monthly_summary(user["id"], year, month)

    if not summary["has_data"]:
        return "You have no expenses recorded for {}.".format(summary["label"])

    lines = ["🏆 Your highest spending category in {} was {} ({}).".format(
        summary["label"], summary["top_category"],
        config.money_short(summary["top_category_amount"]))]

    lines.append("")
    for index, (category, amount) in enumerate(summary["by_category"].items()):
        if index >= 5:
            break
        lines.append("{}. {} {}: {}".format(
            index + 1, config.CATEGORY_EMOJI.get(category, "•"), category,
            config.money_short(amount)))

    return "\n".join(lines)


def _answer_biggest_expense(user, month_reference):
    year, month = month_reference
    start, end = date_utils.month_bounds(year, month)
    expense = database.get_biggest_expense(user["id"], start, end)

    if not expense:
        return "You have no expenses recorded for {}.".format(
            date_utils.month_label(year, month))

    label = expense.get("merchant") or expense.get("description") or "expense"
    return ("🔍 Your biggest expense in {} was {}\n\n"
            "{}\n{} {}\n📅 {}").format(
        date_utils.month_label(year, month),
        config.money_short(expense["amount"]),
        label,
        config.CATEGORY_EMOJI.get(expense["category"], "📂"),
        expense["category"],
        date_utils.format_date(expense["date"]))


def _answer_merchant(user, merchant, month_reference):
    result = database.get_merchant_total(user["id"], merchant)

    if not result or not result["transactions"]:
        return "I could not find any expenses matching \"{}\".".format(merchant)

    return "🏪 You spent {} at {} across {} transaction{}.".format(
        config.money_short(result["total"]), merchant.title(),
        int(result["transactions"]),
        "" if result["transactions"] == 1 else "s")


def _answer_budget_status(user):
    status = analytics.budget_status(user)

    if not status["has_budget"]:
        return ("You have not set a monthly budget yet.\n"
                "Send me: My monthly budget is ₹25000")

    lines = [
        "💰 Budget for {}".format(status["label"]),
        "",
        "Budget: {}".format(config.money_short(status["budget"])),
        "Spent: {}".format(config.money_short(status["spent"])),
        "Remaining: {}".format(config.money_short(status["remaining"])),
        "Used: {:.0f}%".format(status["percent_used"]),
    ]

    if status["remaining"] < 0:
        lines.append("\n🚨 You are over budget by {}.".format(
            config.money_short(abs(status["remaining"]))))
    elif status.get("safe_daily_spend"):
        lines.append("\nYou can spend about {} per day for the remaining {} days.".format(
            config.money_short(status["safe_daily_spend"]), status["days_left"]))

    return "\n".join(lines)


def _answer_prediction(user):
    prediction = analytics.predict_next_month(user["id"])

    if prediction["estimate"] is None:
        return ("I need at least one full month of expenses before I can "
                "estimate your next month.")

    explanation = {
        "trend": "based on the trend across your last {} months".format(
            prediction["months_used"]),
        "average": "the average of your last 2 months",
        "single_month": "the same as your only completed month so far",
        "run_rate": "your daily spending so far, spread over a full month",
    }.get(prediction["method"], "your spending history")

    lines = ["📈 Estimated {} spending: {}".format(
        prediction["label"], config.money_short(prediction["estimate"]))]
    lines.append("")

    if prediction["history"]:
        for row in prediction["history"][-4:]:
            lines.append("  {}: {}".format(
                row["label"].split()[0], config.money_short(row["total"])))
        lines.append("")

    lines.append("This is {} — an estimate, not a guarantee.".format(explanation))

    projection = analytics.current_month_projection(user["id"])
    if projection:
        lines.append("At your current pace this month will end around {}.".format(
            config.money_short(projection)))

    return "\n".join(lines)


def _answer_recent(user, limit=8):
    rows = database.get_recent_expenses(user["id"], limit)

    if not rows:
        return "You have not recorded any expenses yet."

    lines = ["🧾 Your last {} expenses:".format(len(rows)), ""]
    for row in rows:
        label = row.get("merchant") or row.get("description") or row["category"]
        lines.append("{} {} — {} ({})".format(
            date_utils.format_date(row["date"]),
            config.money_short(row["amount"]),
            label[:28],
            row["category"]))
    return "\n".join(lines)


def _answer_delete_last(user):
    rows = database.get_recent_expenses(user["id"], 1)
    if not rows:
        return "There is nothing to delete."

    last = rows[0]
    database.delete_expense(user["id"], last["id"])
    label = last.get("merchant") or last.get("description") or last["category"]
    return "🗑 Deleted: {} — {} ({})".format(
        config.money_short(last["amount"]), label,
        date_utils.format_date(last["date"]))


def _set_budget(user, amount):
    database.set_monthly_budget(user["id"], amount)
    status = analytics.budget_status(database.get_user(user["id"]))
    return ("✅ Monthly budget set to {}.\n\n"
            "Spent so far this month: {}\nRemaining: {}").format(
        config.money_short(amount),
        config.money_short(status["spent"]),
        config.money_short(status["remaining"]))


def handle_text(user, text, reference=None):
    """Work out what the message means and answer it."""
    reference = reference or date_utils.today()
    intent = nlp.detect_intent(text)
    name = intent["intent"]

    # ---- answers to the duplicate question -----------------------------
    pending = database.get_pending_expense(user["id"])

    if name == "CONFIRM_YES":
        if not pending:
            return ["There is nothing waiting for a yes or no right now."]
        database.clear_pending_expense(user["id"])
        return _save_expense(user, pending)

    if name == "CONFIRM_NO":
        database.clear_pending_expense(user["id"])
        if not pending:
            return ["Okay."]
        return ["👍 Not added. The original expense is still recorded."]

    # A new message means the old question is no longer relevant.
    if pending:
        database.clear_pending_expense(user["id"])

    # ---- everything else -----------------------------------------------
    if name == "GREETING":
        greeting = "Hello{}! 👋".format(
            " " + user["name"].split()[0] if user.get("name") else "")
        return [greeting + "\n\n" + HELP_TEXT]

    if name == "HELP":
        return [HELP_TEXT]

    if name == "SET_BUDGET":
        return [_set_budget(user, intent["amount"])]

    if name == "BUDGET_STATUS":
        return [_answer_budget_status(user)]

    if name == "MONTH_TOTAL":
        return [_answer_month_total(user, intent["month"])]

    if name == "CATEGORY_SUMMARY":
        return [_answer_category_summary(user, intent["category"], intent["month"])]

    if name == "TOP_CATEGORY":
        return [_answer_top_category(user, intent["month"])]

    if name == "BIGGEST_EXPENSE":
        return [_answer_biggest_expense(user, intent["month"])]

    if name == "MERCHANT_SUMMARY":
        return [_answer_merchant(user, intent["merchant"], intent["month"])]

    if name == "MONTH_REPORT":
        year, month = intent["month"]
        return [analytics.format_monthly_report(user["id"], year, month, user)]

    if name == "PREDICTION":
        return [_answer_prediction(user)]

    if name == "INSIGHTS":
        insights = analytics.generate_insights(user["id"], user)
        return ["💡 Insights for this month\n\n" + "\n\n".join(insights)]

    if name == "RECENT":
        return [_answer_recent(user)]

    if name == "DELETE_LAST":
        return [_answer_delete_last(user)]

    if name == "EXPENSE_NO_AMOUNT":
        return ["I could not find an amount in that message.\n\n"
                "Try: Spent ₹450 on dinner"]

    # ---- a new expense --------------------------------------------------
    if name == "ADD_EXPENSE":
        parsed = nlp.parse_expense_message(text, reference)

        if not parsed["ok"]:
            if parsed["reason"] == "invalid_amount":
                return ["That amount does not look right. "
                        "Please send something like: Spent ₹450 on dinner"]
            return ["I could not find an amount in that message.\n\n"
                    "Try: Spent ₹450 on dinner"]

        prediction = classifier.classify_expense(parsed["clean_text"]
                                                 or parsed["description"])

        payload = {
            "date": parsed["date"],
            "amount": parsed["amount"],
            "category": prediction["category"],
            "description": parsed["description"],
            "merchant": None,
            "source": "text",
            "receipt_image": None,
            "items": [],
        }
        return _record_with_duplicate_check(user, payload)

    # ---- nothing matched -------------------------------------------------
    return ["🤔 I did not understand that.\n\n" + HELP_TEXT]


# ==========================================================================
#  5. The single entry point
# ==========================================================================

def handle_message(sender, text=None, image_path=None, profile_name=None,
                   reference=None):
    """
    Called by the Flask webhook and by tests/simulate.py.
    Returns a list of reply strings.
    """
    try:
        user = database.get_or_create_user(sender, profile_name)
    except database.DatabaseError as error:
        print("[handler] database error:", error)
        return ["⚠️ I could not reach the database right now. "
                "Please try again in a moment."]

    try:
        if image_path:
            return handle_receipt(user, image_path, reference)
        if text and text.strip():
            return handle_text(user, text, reference)
        return ["Send me an expense or a receipt photo. Type *help* to see "
                "what I can do."]

    except database.DatabaseError as error:
        print("[handler] database error:", error)
        return ["⚠️ Something went wrong while saving that. "
                "Please try again in a moment."]
    except Exception as error:                       # last line of defence
        print("[handler] unexpected error:", repr(error))
        return ["⚠️ Sorry, something went wrong while processing that "
                "message. Please try again."]
