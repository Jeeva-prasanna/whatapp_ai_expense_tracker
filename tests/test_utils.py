"""
tests/test_utils.py
===================
Tests for utils/regex_utils.py and utils/date_utils.py.

These need no database and no internet, so they run anywhere:

    python -m unittest tests.test_utils
"""

import os
import sys
import unittest
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import date_utils, regex_utils  # noqa: E402


class TestAmountExtraction(unittest.TestCase):
    """The six test messages from section 24 of the specification."""

    def test_specification_examples(self):
        cases = [
            ("Spent ₹250 on lunch", 250.0),
            ("Spent ₹500 on petrol", 500.0),
            ("Bought groceries for ₹1200", 1200.0),
            ("Paid ₹800 electricity bill", 800.0),
            ("Spent ₹450 on dinner yesterday", 450.0),
            ("Bought shoes for ₹2000", 2000.0),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(regex_utils.extract_amount(text), expected)

    def test_currency_written_in_different_ways(self):
        self.assertEqual(regex_utils.extract_amount("Rs. 99 coffee"), 99.0)
        self.assertEqual(regex_utils.extract_amount("INR 1500 rent"), 1500.0)
        self.assertEqual(regex_utils.extract_amount("450/- dinner"), 450.0)
        self.assertEqual(regex_utils.extract_amount("320 rupees for movie"), 320.0)
        self.assertEqual(regex_utils.extract_amount("I spent 300 on petrol"), 300.0)

    def test_grouped_and_decimal_numbers(self):
        self.assertEqual(regex_utils.extract_amount("paid 1,250.50"), 1250.50)
        self.assertEqual(regex_utils.extract_amount("rent ₹1,20,000"), 120000.0)

    def test_k_shorthand(self):
        self.assertEqual(regex_utils.extract_amount("spent 2k on shopping"), 2000.0)
        self.assertEqual(regex_utils.extract_amount("spent 1.5k on shoes"), 1500.0)

    def test_a_date_is_not_an_amount(self):
        """The classic bug: 26/08/2026 must not become an expense of 26."""
        self.assertEqual(
            regex_utils.extract_amount("paid 1250 at ABC store on 24/08/2026"),
            1250.0,
        )

    def test_a_time_is_not_an_amount(self):
        self.assertEqual(
            regex_utils.extract_amount("dinner at 8:30 pm cost 600"), 600.0)

    def test_message_with_no_money_returns_none(self):
        self.assertIsNone(regex_utils.extract_amount("hello there"))
        self.assertIsNone(regex_utils.extract_amount(""))
        self.assertIsNone(regex_utils.extract_amount(None))

    def test_clean_amount(self):
        self.assertEqual(regex_utils.clean_amount("1,250.50"), 1250.50)
        self.assertEqual(regex_utils.clean_amount("₹840"), 840.0)
        self.assertIsNone(regex_utils.clean_amount("abc"))


class TestReceiptLines(unittest.TestCase):

    def test_simple_item_line(self):
        self.assertEqual(regex_utils.parse_receipt_line("Rice        650.00"),
                         ("Rice", 650.0))

    def test_numbered_item_line(self):
        self.assertEqual(regex_utils.parse_receipt_line("2. Milk 500ml  70"),
                         ("Milk", 70.0))

    def test_quantity_is_stripped(self):
        self.assertEqual(
            regex_utils.parse_receipt_line("Butter Naan  2 x 60   120.00"),
            ("Butter Naan", 120.0))

    def test_line_without_a_price_is_rejected(self):
        self.assertIsNone(regex_utils.parse_receipt_line("Thank you, visit again"))

    def test_ocr_spacing_inside_numbers_is_repaired(self):
        self.assertEqual(regex_utils.normalize_ocr_line("Total 1000 . 00"),
                         "Total 1000.00")
        self.assertEqual(regex_utils.parse_receipt_line("Total 1000 . 00")[1],
                         1000.0)

    def test_total_detection(self):
        lines = ["Rice 650.00", "Milk 70.00", "Sub Total 720.00",
                 "CGST 2.5% 18.00", "Grand Total 738.00", "CASH 800.00"]
        amount, index = regex_utils.extract_total(lines)
        self.assertEqual(amount, 738.0)
        self.assertEqual(index, 4)

    def test_subtotal_is_not_the_total(self):
        self.assertFalse(regex_utils.is_total_line("Sub Total 720.00"))
        self.assertTrue(regex_utils.is_total_line("Total 840.00"))

    def test_item_count_line_is_not_a_price(self):
        self.assertTrue(regex_utils.is_count_line("Total Items : 3"))

    def test_tax_and_discount_lines(self):
        self.assertTrue(regex_utils.is_tax_line("CGST 2.5%  12.50"))
        self.assertTrue(regex_utils.is_discount_line("Discount  50.00"))

    def test_whole_word_matching(self):
        """'Tablets' contains 'table' but is a product, not a noise line."""
        self.assertFalse(regex_utils.is_noise_line("Vitamin C Tablets 220.00"))
        self.assertTrue(regex_utils.is_noise_line("Table No 4"))

    def test_merchant_from_the_top_of_the_bill(self):
        lines = ["ABC Supermarket", "Main Road", "Date: 26-08-2026",
                 "Rice 650.00"]
        self.assertEqual(regex_utils.extract_merchant(lines), "Abc Supermarket")

    def test_ocr_digit_repair(self):
        self.assertEqual(regex_utils.fix_ocr_digits("l20"), "120")
        self.assertEqual(regex_utils.fix_ocr_digits("8O0"), "800")
        self.assertEqual(regex_utils.fix_ocr_digits("Soap"), "Soap")


class TestDates(unittest.TestCase):

    REFERENCE = date(2026, 8, 26)      # a Wednesday

    def test_relative_words(self):
        self.assertEqual(date_utils.extract_date("spent 100 today", self.REFERENCE),
                         date(2026, 8, 26))
        self.assertEqual(date_utils.extract_date("spent 100 yesterday", self.REFERENCE),
                         date(2026, 8, 25))
        self.assertEqual(
            date_utils.extract_date("day before yesterday", self.REFERENCE),
            date(2026, 8, 24))
        self.assertEqual(date_utils.extract_date("3 days ago", self.REFERENCE),
                         date(2026, 8, 23))

    def test_last_weekday(self):
        self.assertEqual(date_utils.extract_date("last monday", self.REFERENCE),
                         date(2026, 8, 24))

    def test_numeric_dates_are_day_first(self):
        """05/08/2026 is 5 August in India, not 8 May."""
        self.assertEqual(
            date_utils.parse_explicit_date("bill dated 05/08/2026"),
            date(2026, 8, 5))

    def test_written_dates(self):
        self.assertEqual(date_utils.parse_explicit_date("26 Aug 2026"),
                         date(2026, 8, 26))
        self.assertEqual(date_utils.parse_explicit_date("Aug 26, 2026"),
                         date(2026, 8, 26))
        self.assertEqual(date_utils.parse_explicit_date("2026-08-26"),
                         date(2026, 8, 26))
        self.assertEqual(date_utils.parse_explicit_date("Date: 26-08-2026"),
                         date(2026, 8, 26))

    def test_impossible_date_is_rejected(self):
        self.assertIsNone(date_utils.parse_explicit_date("45/45/2026"))

    def test_no_date_falls_back_to_today(self):
        self.assertEqual(date_utils.extract_date("spent 100 on tea", self.REFERENCE),
                         self.REFERENCE)

    def test_month_helpers(self):
        self.assertEqual(date_utils.month_bounds(2026, 2),
                         (date(2026, 2, 1), date(2026, 2, 28)))
        self.assertEqual(date_utils.previous_month(2026, 1), (2025, 12))
        self.assertEqual(date_utils.shift_month(2026, 8, 1), (2026, 9))
        self.assertEqual(date_utils.shift_month(2026, 8, -9), (2025, 11))
        self.assertEqual(date_utils.month_key(date(2026, 8, 26)), "2026-08")
        self.assertEqual(date_utils.month_label(2026, 8), "August 2026")

    def test_month_reference_in_a_question(self):
        self.assertEqual(
            date_utils.parse_month_reference("show my august expenses",
                                             self.REFERENCE), (2026, 8))
        self.assertEqual(
            date_utils.parse_month_reference("how much last month",
                                             self.REFERENCE), (2026, 7))
        self.assertEqual(
            date_utils.parse_month_reference("spending in december",
                                             self.REFERENCE), (2025, 12))

    def test_friendly_date(self):
        self.assertEqual(date_utils.friendly_date(date(2026, 8, 26), self.REFERENCE),
                         "Today")
        self.assertEqual(date_utils.friendly_date(date(2026, 8, 25), self.REFERENCE),
                         "Yesterday")
        self.assertEqual(date_utils.friendly_date(date(2026, 8, 20), self.REFERENCE),
                         "20 Aug 2026")


if __name__ == "__main__":
    unittest.main(verbosity=2)
