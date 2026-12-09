"""
tests/test_analytics_and_handler.py
===================================
End-to-end tests that DO use MySQL.

Everything is created under one throw-away phone number and deleted again
in tearDownClass, so your real data is never touched. If MySQL is not
running the whole file is skipped instead of failing.

    python -m unittest tests.test_analytics_and_handler
"""

import os
import sys
import unittest
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import database  # noqa: E402
from services import analytics, handler, whatsapp  # noqa: E402
from utils import date_utils  # noqa: E402

TEST_NUMBER = "919999000001"
DATABASE_OK = database.check_connection()[0]


def wipe(user_id):
    with database.get_cursor(commit=True) as cursor:
        cursor.execute("DELETE FROM expenses WHERE user_id = %s", (user_id,))
        cursor.execute("DELETE FROM pending_expenses WHERE user_id = %s",
                       (user_id,))


# ==========================================================================
#  Pure maths - no database needed
# ==========================================================================

class TestFormulas(unittest.TestCase):

    def test_percentage_change_from_the_specification(self):
        """July food 5200 -> August food 6800 is a 30.77% increase."""
        self.assertEqual(analytics.percentage_change(6800, 5200), 30.77)

    def test_percentage_change_downwards(self):
        self.assertEqual(analytics.percentage_change(50, 100), -100.0 / 2)

    def test_dividing_by_zero_returns_none(self):
        self.assertIsNone(analytics.percentage_change(500, 0))
        self.assertIsNone(analytics.percentage_change(500, None))


@unittest.skipUnless(DATABASE_OK, "MySQL is not reachable")
class TestAnalytics(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.user = database.get_or_create_user(TEST_NUMBER, "Unit Test")
        wipe(cls.user["id"])
        cls.today = date_utils.today()

        # A steady history, then one very expensive month for Food.
        # months -3, -2, -1 : Food 3500 / 3600 / 3400 and Groceries 5000 each
        for offset, food in ((-3, 3500), (-2, 3600), (-1, 3400)):
            year, month = date_utils.shift_month(cls.today.year,
                                                 cls.today.month, offset)
            first = date(year, month, 5)
            database.insert_expense(cls.user["id"], first, food, "Food",
                                    description="Dinner")
            database.insert_expense(cls.user["id"], first, 5000, "Groceries",
                                    description="Monthly groceries",
                                    merchant="ABC Supermarket")

        # This month: Food is far above the usual 3,500.
        database.insert_expense(cls.user["id"], cls.today, 6200, "Food",
                                description="Restaurant bills")
        database.insert_expense(cls.user["id"], cls.today, 5100, "Groceries",
                                description="Groceries",
                                merchant="ABC Supermarket")

        database.set_monthly_budget(cls.user["id"], 12000)
        cls.user = database.get_user(cls.user["id"])

    @classmethod
    def tearDownClass(cls):
        wipe(cls.user["id"])

    def test_monthly_summary(self):
        summary = analytics.monthly_summary(self.user["id"])
        self.assertTrue(summary["has_data"])
        self.assertEqual(summary["total"], 11300.0)
        self.assertEqual(summary["transactions"], 2)
        self.assertEqual(summary["top_category"], "Food")
        self.assertEqual(summary["by_category"]["Food"], 6200.0)
        self.assertEqual(summary["biggest_expense"]["amount"], 6200.0)

    def test_summary_of_an_empty_month(self):
        year, month = date_utils.shift_month(self.today.year,
                                             self.today.month, -11)
        summary = analytics.monthly_summary(self.user["id"], year, month)
        self.assertFalse(summary["has_data"])
        self.assertEqual(summary["total"], 0.0)

    def test_comparison_with_the_previous_month(self):
        comparison = analytics.compare_with_previous(self.user["id"])
        self.assertTrue(comparison["has_previous"])
        self.assertEqual(comparison["previous_total"], 8400.0)   # 3400 + 5000
        self.assertEqual(comparison["current_total"], 11300.0)

        food = next(row for row in comparison["categories"]
                    if row["category"] == "Food")
        self.assertEqual(food["previous"], 3400.0)
        self.assertEqual(food["current"], 6200.0)
        self.assertEqual(food["percent"],
                         analytics.percentage_change(6200, 3400))

    def test_budget_status(self):
        status = analytics.budget_status(self.user)
        self.assertTrue(status["has_budget"])
        self.assertEqual(status["budget"], 12000.0)
        self.assertEqual(status["spent"], 11300.0)
        self.assertEqual(status["remaining"], 700.0)
        self.assertAlmostEqual(status["percent_used"], 94.17, places=1)

    def test_anomaly_detection_finds_the_food_spike(self):
        """6,200 against a usual 3,500 must be flagged (section 12)."""
        anomalies = analytics.detect_anomalies(self.user["id"])
        categories = [row["category"] for row in anomalies]

        self.assertIn("Food", categories)
        food = next(row for row in anomalies if row["category"] == "Food")
        self.assertEqual(food["current"], 6200.0)
        self.assertEqual(food["average"], 3500.0)
        self.assertGreater(food["current"], food["threshold"])
        self.assertEqual(food["months_used"], 3)

        # Groceries went 5000 -> 5100, which is normal. It must NOT fire.
        self.assertNotIn("Groceries", categories)

    def test_anomaly_alert_text(self):
        food = next(row for row in analytics.detect_anomalies(self.user["id"])
                    if row["category"] == "Food")
        message = analytics.format_anomaly_alert(food)
        self.assertIn("Spending Alert", message)
        self.assertIn("6,200", message)
        self.assertIn("3,500", message)

    def test_prediction(self):
        prediction = analytics.predict_next_month(self.user["id"])
        self.assertIsNotNone(prediction["estimate"])
        self.assertEqual(prediction["months_used"], 3)
        self.assertEqual(prediction["method"], "trend")
        # 8,500 / 8,600 / 8,400 a month - anything wild would be a bug.
        self.assertGreater(prediction["estimate"], 4000)
        self.assertLess(prediction["estimate"], 15000)

    def test_insights_are_all_backed_by_data(self):
        insights = analytics.generate_insights(self.user["id"], self.user)
        self.assertTrue(insights)
        joined = " ".join(insights)
        self.assertIn("Food", joined)

    def test_monthly_report_text(self):
        report = analytics.format_monthly_report(
            self.user["id"], user=self.user)
        self.assertIn("EXPENSE SUMMARY", report)
        self.assertIn("Total Spending", report)
        self.assertIn("Food", report)
        self.assertNotIn("nan", report.lower())


# ==========================================================================
#  The whole pipeline, message in -> reply out
# ==========================================================================

@unittest.skipUnless(DATABASE_OK, "MySQL is not reachable")
class TestHandler(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.user = database.get_or_create_user(TEST_NUMBER, "Unit Test")

    def setUp(self):
        wipe(self.user["id"])
        database.set_monthly_budget(self.user["id"], 0)

    @classmethod
    def tearDownClass(cls):
        wipe(cls.user["id"])

    def send(self, text=None, image_path=None):
        return handler.handle_message(TEST_NUMBER, text=text,
                                      image_path=image_path)

    # -- recording ---------------------------------------------------------

    def test_text_expense_is_recorded(self):
        replies = self.send("Spent 450 on dinner")
        self.assertIn("Expense Recorded", replies[0])
        self.assertIn("450", replies[0])
        self.assertIn("Food", replies[0])

        rows = database.get_expenses(self.user["id"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["amount"], 450.0)
        self.assertEqual(rows[0]["category"], "Food")
        self.assertEqual(rows[0]["source"], "text")

    def test_yesterday_is_stored_as_yesterday(self):
        self.send("Spent 500 on shopping yesterday")
        rows = database.get_expenses(self.user["id"])
        self.assertEqual(rows[0]["date"], date_utils.today() - timedelta(days=1))

    def test_message_without_an_amount(self):
        replies = self.send("I went out for dinner")
        self.assertIn("could not find an amount", replies[0])
        self.assertEqual(database.get_expenses(self.user["id"]), [])

    def test_invalid_message(self):
        replies = self.send("asdfgh qwerty")
        self.assertIn("did not understand", replies[0])

    # -- duplicates (section 19) -------------------------------------------

    def test_duplicate_is_questioned_not_saved(self):
        self.send("Paid 850 at ABC Store")
        replies = self.send("Paid 850 at ABC Store")

        self.assertIn("may already be recorded", replies[0])
        self.assertEqual(len(database.get_expenses(self.user["id"])), 1)

        # Saying "yes" adds it after all.
        replies = self.send("yes")
        self.assertIn("Expense Recorded", replies[0])
        self.assertEqual(len(database.get_expenses(self.user["id"])), 2)

    def test_saying_no_to_a_duplicate(self):
        self.send("Paid 850 at ABC Store")
        self.send("Paid 850 at ABC Store")
        replies = self.send("no")
        self.assertIn("Not added", replies[0])
        self.assertEqual(len(database.get_expenses(self.user["id"])), 1)

    # -- budget (section 14) ------------------------------------------------

    def test_setting_a_budget_and_crossing_80_percent(self):
        replies = self.send("My monthly budget is 1000")
        self.assertIn("budget set", replies[0].lower())

        replies = self.send("Spent 850 on dinner")
        joined = " ".join(replies)
        self.assertIn("Budget Alert", joined)
        self.assertIn("85%", joined)

        # The same 80% warning must not be repeated on the next expense.
        replies = self.send("Spent 10 on tea")
        self.assertNotIn("Budget Alert", " ".join(replies))

    def test_crossing_100_percent(self):
        self.send("My monthly budget is 1000")
        self.send("Spent 1200 on shopping")
        replies = self.send("Spent 50 on tea")
        # 80 and 100 were both crossed by the first expense, so only the
        # exceeded warning should have been produced.
        self.assertNotIn("Budget Alert", " ".join(replies))

    # -- questions (section 15) --------------------------------------------

    def test_questions_answer_from_real_data(self):
        self.send("Spent 450 on dinner")
        self.send("Bought groceries for 1200")
        self.send("Paid 800 electricity bill")

        self.assertIn("2,450", self.send("How much did I spend this month?")[0])
        self.assertIn("450", self.send("How much did I spend on food?")[0])
        self.assertIn("Groceries", self.send("Where did I spend the most?")[0])
        self.assertIn("1,200", self.send("What was my biggest expense?")[0])
        self.assertIn("EXPENSE SUMMARY", self.send("Show my expenses")[0])
        self.assertIn("not set a monthly budget",
                      self.send("How much money do I have left?")[0])

    def test_delete_last(self):
        self.send("Spent 450 on dinner")
        replies = self.send("delete last")
        self.assertIn("Deleted", replies[0])
        self.assertEqual(database.get_expenses(self.user["id"]), [])

    # -- receipts -----------------------------------------------------------

    @unittest.skipUnless(os.path.exists(
        os.path.join(config.BASE_DIR, "samples", "receipt_simple.png")),
        "sample receipts not generated")
    def test_receipt_is_recorded_with_its_items(self):
        replies = self.send(image_path=os.path.join(
            config.BASE_DIR, "samples", "receipt_simple.png"))

        self.assertIn("Expense Recorded", replies[0])
        self.assertIn("840", replies[0])
        self.assertIn("Rice", replies[0])

        rows = database.get_expenses(self.user["id"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["amount"], 840.0)
        self.assertEqual(rows[0]["source"], "receipt")

        full = database.get_expense(rows[0]["id"])
        self.assertEqual(len(full["items"]), 3)

    @unittest.skipUnless(os.path.exists(
        os.path.join(config.BASE_DIR, "samples", "receipt_blurry.png")),
        "sample receipts not generated")
    def test_unreadable_receipt_stores_nothing(self):
        replies = self.send(image_path=os.path.join(
            config.BASE_DIR, "samples", "receipt_blurry.png"))
        self.assertIn("couldn't clearly read", replies[0])
        self.assertEqual(database.get_expenses(self.user["id"]), [])

    def test_missing_image_file(self):
        replies = self.send(image_path="/no/such/file.png")
        self.assertIn("couldn't clearly read", replies[0])


# ==========================================================================
#  Failure handling (section 24)
# ==========================================================================

class TestFailures(unittest.TestCase):

    def test_database_failure_gives_a_friendly_reply(self):
        original = database.get_or_create_user

        def broken(*args, **kwargs):
            raise database.DatabaseError("simulated outage")

        database.get_or_create_user = broken
        try:
            replies = handler.handle_message(TEST_NUMBER, text="Spent 100 on tea")
            self.assertIn("could not reach the database", replies[0])
        finally:
            database.get_or_create_user = original

    def test_whatsapp_api_failure_does_not_raise(self):
        """A dead Cloud API must not crash the webhook."""
        import requests

        original_post = requests.post
        original_token = config.WHATSAPP_ACCESS_TOKEN
        original_id = config.WHATSAPP_PHONE_NUMBER_ID

        def broken(*args, **kwargs):
            raise requests.RequestException("simulated network failure")

        requests.post = broken
        config.WHATSAPP_ACCESS_TOKEN = "a_real_looking_token"
        config.WHATSAPP_PHONE_NUMBER_ID = "111222333444555"
        try:
            self.assertFalse(whatsapp.send_text("919999000001", "hello"))
        finally:
            requests.post = original_post
            config.WHATSAPP_ACCESS_TOKEN = original_token
            config.WHATSAPP_PHONE_NUMBER_ID = original_id

    def test_webhook_payload_parsing_is_defensive(self):
        self.assertEqual(whatsapp.parse_incoming({}), [])
        self.assertEqual(whatsapp.parse_incoming(None), [])
        self.assertEqual(whatsapp.parse_incoming({"entry": [{}]}), [])

        # A delivery receipt is not a message.
        payload = {"entry": [{"changes": [{"value": {"statuses": [{}]}}]}]}
        self.assertEqual(whatsapp.parse_incoming(payload), [])

    def test_webhook_payload_parsing_of_a_real_message(self):
        payload = {
            "entry": [{
                "changes": [{
                    "value": {
                        "contacts": [{"wa_id": "919000000001",
                                      "profile": {"name": "Aditya"}}],
                        "messages": [{
                            "id": "wamid.TEST",
                            "from": "919000000001",
                            "type": "text",
                            "text": {"body": "Spent 450 on dinner"},
                        }],
                    }
                }]
            }]
        }
        messages = whatsapp.parse_incoming(payload)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["from"], "919000000001")
        self.assertEqual(messages[0]["text"], "Spent 450 on dinner")
        self.assertEqual(messages[0]["profile_name"], "Aditya")

    def test_webhook_verification(self):
        body, status = whatsapp.verify_webhook(
            "subscribe", config.WHATSAPP_VERIFY_TOKEN, "12345")
        self.assertEqual((body, status), ("12345", 200))

        body, status = whatsapp.verify_webhook("subscribe", "wrong", "12345")
        self.assertEqual(status, 403)


if __name__ == "__main__":
    unittest.main(verbosity=2)
