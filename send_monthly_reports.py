"""
send_monthly_reports.py
=======================
Sends every user their report for the month that just ended
(specification section 16).

Flask only runs when a message arrives, so it cannot wake itself up on
the 1st of the month. Rather than add a scheduling library (and a
background thread that can silently die), this is a plain script that the
operating system runs for us:

    Windows : Task Scheduler -> Create Basic Task -> Monthly -> day 1
              Program : C:\\path\\to\\venv\\Scripts\\python.exe
              Argument: send_monthly_reports.py
              Start in: C:\\path\\to\\whatsapp-expense-tracker

    Mac/Linux : crontab -e
              0 9 1 * * cd /path/to/project && venv/bin/python send_monthly_reports.py

Run it by hand any time to test:

    python send_monthly_reports.py                 last month, everyone
    python send_monthly_reports.py --month 2026-07 a specific month
    python send_monthly_reports.py --dry-run       print, do not send
    python send_monthly_reports.py --user 919000000001
"""

import sys

import config
import database
from services import analytics, whatsapp
from utils import date_utils


def build_report_for(user, year, month):
    """The monthly summary plus the insights, as one WhatsApp message."""
    report = analytics.format_monthly_report(user["id"], year, month, user)

    summary = analytics.monthly_summary(user["id"], year, month)
    if not summary["has_data"]:
        return None

    reference = date_utils.month_bounds(year, month)[1]
    insights = analytics.generate_insights(user["id"], user,
                                           reference=reference, limit=3)
    if insights:
        report += "\n\n💡 Insights\n" + "\n".join(insights)

    prediction = analytics.predict_next_month(user["id"], reference=reference)
    if prediction["estimate"]:
        report += "\n\n📈 Estimated {} spending: {}\n(an estimate, not a guarantee)".format(
            prediction["label"], config.money_short(prediction["estimate"]))

    return report


def main():
    arguments = sys.argv[1:]
    dry_run = "--dry-run" in arguments

    today = date_utils.today()
    year, month = date_utils.previous_month(today.year, today.month)

    if "--month" in arguments:
        value = arguments[arguments.index("--month") + 1]
        year, month = int(value.split("-")[0]), int(value.split("-")[1])

    only_number = None
    if "--user" in arguments:
        only_number = arguments[arguments.index("--user") + 1]

    ok, message = database.check_connection()
    if not ok:
        print("MySQL is not reachable: {}".format(message))
        return 1

    users = database.get_all_users()
    if only_number:
        users = [user for user in users
                 if user["whatsapp_number"] == only_number]

    print("Monthly report for {} - {} user(s){}".format(
        date_utils.month_label(year, month), len(users),
        " [DRY RUN]" if dry_run else ""))
    print("-" * 60)

    sent = skipped = 0
    for user in users:
        report = build_report_for(user, year, month)

        if report is None:
            print("{:<16} no expenses that month, skipped".format(
                user["whatsapp_number"]))
            skipped += 1
            continue

        if dry_run:
            print("\n>>> {}\n{}\n".format(user["whatsapp_number"], report))
        else:
            whatsapp.send_text(user["whatsapp_number"], report)
            print("{:<16} report sent".format(user["whatsapp_number"]))
        sent += 1

    print("-" * 60)
    print("{} sent, {} skipped.".format(sent, skipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
