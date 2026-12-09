"""
tests/test_nlp_and_ml.py
========================
Tests for services/nlp.py (understanding messages) and
services/classifier.py (predicting the category).

    python -m unittest tests.test_nlp_and_ml
"""

import os
import sys
import unittest
from unittest.mock import patch
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from services import classifier, nlp  # noqa: E402

REFERENCE = date(2026, 8, 26)


class TestExpenseParsing(unittest.TestCase):

    def test_the_specification_example(self):
        """'Spent ₹450 on dinner yesterday' -> 450 / Dinner / yesterday."""
        parsed = nlp.parse_expense_message("Spent ₹450 on dinner yesterday",
                                           REFERENCE)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["amount"], 450.0)
        self.assertEqual(parsed["description"], "Dinner")
        self.assertEqual(parsed["date"], date(2026, 8, 25))
        self.assertEqual(parsed["currency"], "INR")

    def test_descriptions(self):
        cases = [
            ("Paid ₹800 electricity bill", "Electricity Bill"),
            ("Bought groceries for ₹1200", "Groceries"),
            ("I spent 300 on petrol", "Petrol"),
            ("Spent ₹200 for auto", "Auto"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    nlp.parse_expense_message(text, REFERENCE)["description"],
                    expected)

    def test_message_with_no_amount_is_refused(self):
        parsed = nlp.parse_expense_message("hello there", REFERENCE)
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["reason"], "no_amount")

    def test_absurd_amount_is_refused(self):
        """A typo like 45000000 for a cup of tea must not reach the database."""
        parsed = nlp.parse_expense_message("spent 45000000 on tea", REFERENCE)
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["reason"], "invalid_amount")

    def test_a_very_long_number_is_treated_as_a_phone_number(self):
        parsed = nlp.parse_expense_message("call me on 99999999999", REFERENCE)
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["reason"], "no_amount")

    def test_expense_wording_without_an_amount(self):
        self.assertEqual(nlp.detect_intent("I went out for dinner")["intent"],
                         "EXPENSE_NO_AMOUNT")
        self.assertEqual(nlp.detect_intent("paid the electricity bill")["intent"],
                         "EXPENSE_NO_AMOUNT")

    def test_preprocess_removes_money_and_filler(self):
        self.assertEqual(nlp.preprocess("Spent Rs 450 on dinner yesterday"),
                         "dinner")
        self.assertEqual(nlp.preprocess("Paid ₹800 electricity bill"),
                         "electricity bill")

    def test_preprocess_of_empty_text(self):
        self.assertEqual(nlp.preprocess(""), "")
        self.assertEqual(nlp.preprocess(None), "")


class TestIntentDetection(unittest.TestCase):
    """The questions listed in section 15 of the specification."""

    def test_all_specification_questions(self):
        cases = [
            ("How much did I spend this month?", "MONTH_TOTAL"),
            ("How much did I spend on food?", "CATEGORY_SUMMARY"),
            ("Where did I spend the most?", "TOP_CATEGORY"),
            ("What was my biggest expense?", "BIGGEST_EXPENSE"),
            ("How much did I spend at ABC Supermarket?", "MERCHANT_SUMMARY"),
            ("Show my August expenses.", "MONTH_REPORT"),
            ("How much money do I have left?", "BUDGET_STATUS"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(nlp.detect_intent(text)["intent"], expected)

    def test_category_is_identified(self):
        intent = nlp.detect_intent("How much did I spend on food?")
        self.assertEqual(intent["category"], "Food")

        with patch('utils.date_utils.today', return_value=REFERENCE):
            intent = nlp.detect_intent('how much on petrol last month')
        self.assertEqual(intent["category"], "Transportation")
        self.assertEqual(intent["month"][1], 7)

    def test_merchant_is_extracted(self):
        intent = nlp.detect_intent("How much did I spend at ABC Supermarket?")
        self.assertEqual(intent["merchant"], "ABC Supermarket")

    def test_a_category_word_after_at_is_not_a_shop(self):
        self.assertEqual(
            nlp.detect_intent("how much did i spend at restaurants")["intent"],
            "CATEGORY_SUMMARY")

    def test_budget_message_is_not_an_expense(self):
        intent = nlp.detect_intent("My monthly budget is ₹25,000")
        self.assertEqual(intent["intent"], "SET_BUDGET")
        self.assertEqual(intent["amount"], 25000.0)

    def test_expense_and_confirmations(self):
        self.assertEqual(nlp.detect_intent("Spent ₹450 on dinner")["intent"],
                         "ADD_EXPENSE")
        self.assertEqual(nlp.detect_intent("yes")["intent"], "CONFIRM_YES")
        self.assertEqual(nlp.detect_intent("no")["intent"], "CONFIRM_NO")
        self.assertEqual(nlp.detect_intent("hi")["intent"], "GREETING")
        self.assertEqual(nlp.detect_intent("help")["intent"], "HELP")

    def test_nonsense_is_unknown(self):
        self.assertEqual(nlp.detect_intent("asdfgh qwerty")["intent"], "UNKNOWN")
        self.assertEqual(nlp.detect_intent("")["intent"], "UNKNOWN")


@unittest.skipUnless(classifier.is_model_available(),
                     "model not trained - run: python ml/train_model.py")
class TestClassifier(unittest.TestCase):

    def test_the_training_examples_from_the_specification(self):
        cases = [
            ("pizza for dinner", "Food"),
            ("restaurant lunch", "Food"),
            ("bought vegetables", "Groceries"),
            ("milk and rice", "Groceries"),
            ("petrol for bike", "Transportation"),
            ("uber ride", "Transportation"),
            ("bought new shoes", "Shopping"),
            ("amazon headphones", "Shopping"),
            ("paracetamol tablets", "Healthcare"),
            ("electricity bill", "Bills"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    classifier.classify_expense(text)["category"], expected)

    def test_prediction_always_returns_a_valid_category(self):
        for text in ["zzzz qqqq", "", "12345", "asdfgh"]:
            with self.subTest(text=text):
                result = classifier.classify_expense(text)
                self.assertIn(result["category"], config.CATEGORIES)

    def test_confidence_is_a_probability(self):
        result = classifier.classify_expense("pizza for dinner")
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertEqual(result["source"], "model")

    def test_item_level_categories(self):
        """Section 8: a supermarket bill is split, not lumped together."""
        items = [
            {"item_name": "Rice", "amount": 650.0},
            {"item_name": "Milk", "amount": 70.0},
            {"item_name": "Shampoo", "amount": 180.0},
            {"item_name": "Toothpaste", "amount": 100.0},
        ]
        classified = classifier.classify_items(items)
        totals = classifier.totals_by_category(classified)

        self.assertEqual(totals.get("Groceries"), 720.0)
        self.assertEqual(totals.get("Personal Care"), 280.0)
        self.assertEqual(classifier.dominant_category(classified), "Groceries")

    def test_unknown_item_falls_back_to_the_receipt_category(self):
        items = [
            {"item_name": "Paneer Butter Masala", "amount": 320.0},
            {"item_name": "qwertyuiop", "amount": 80.0},
        ]
        classified = classifier.classify_items(items)
        self.assertEqual(classified[1]["category"], "Food")
        self.assertEqual(classified[1]["category_source"], "receipt_fallback")

    def test_empty_item_list(self):
        self.assertEqual(classifier.classify_items([]), [])
        self.assertEqual(classifier.totals_by_category([]), {})


class TestClassifierWithoutModel(unittest.TestCase):
    """The bot must still work if nobody has run train_model.py yet."""

    def test_keyword_fallback(self):
        original = classifier.predict_with_model
        classifier.predict_with_model = lambda text: (None, 0.0)
        try:
            result = classifier.classify_expense("electricity bill payment")
            self.assertEqual(result["category"], "Bills")
            self.assertEqual(result["source"], "keyword")

            result = classifier.classify_expense("zzzz qqqq")
            self.assertEqual(result["category"], config.DEFAULT_CATEGORY)
            self.assertEqual(result["source"], "default")
        finally:
            classifier.predict_with_model = original


if __name__ == "__main__":
    unittest.main(verbosity=2)
