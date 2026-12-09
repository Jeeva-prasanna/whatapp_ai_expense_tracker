"""
tests/test_ocr.py
=================
Tests for services/ocr.py against the generated sample receipts.

Section 24 of the specification asks for receipts with multiple items,
a total, tax, a discount and different layouts - plus an OCR failure.
There is one sample image for each of those.

    python -m unittest tests.test_ocr

The whole class is skipped automatically if Tesseract is not installed.
"""

import os
import sys
import unittest
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from services import ocr  # noqa: E402

SAMPLES = os.path.join(config.BASE_DIR, "samples")
TESSERACT_OK = ocr.check_tesseract()[0]


def sample(name):
    return os.path.join(SAMPLES, name)


def ensure_samples():
    """Draw the sample receipts if they are not there yet."""
    if os.path.exists(sample("receipt_simple.png")):
        return
    from tests import make_sample_receipts
    for file_name, lines in make_sample_receipts.RECEIPTS.items():
        blur = 6.0 if "blurry" in file_name else 0.0
        size = 22 if "layout2" in file_name or "tax" in file_name else 26
        make_sample_receipts.draw_receipt(file_name, lines,
                                          font_size=size, blur=blur)


@unittest.skipUnless(TESSERACT_OK, "Tesseract is not installed on this machine")
class TestReceiptReading(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        ensure_samples()

    def test_simple_receipt(self):
        """The exact example from section 3 of the specification."""
        result = ocr.process_receipt(sample("receipt_simple.png"))

        self.assertTrue(result["ok"])
        self.assertEqual(result["merchant"], "Abc Supermarket")
        self.assertEqual(result["date"], date(2026, 8, 26))
        self.assertEqual(result["total"], 840.0)
        self.assertEqual(result["total_source"], "printed")

        names = [item["item_name"] for item in result["items"]]
        amounts = [item["amount"] for item in result["items"]]
        self.assertEqual(names, ["Rice", "Milk", "Biscuits"])
        self.assertEqual(amounts, [650.0, 70.0, 120.0])
        self.assertEqual(sum(amounts), result["total"])

    def test_receipt_with_mixed_categories(self):
        result = ocr.process_receipt(sample("receipt_mixed.png"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["total"], 1000.0)
        self.assertEqual(len(result["items"]), 4)

    def test_receipt_with_tax_and_discount(self):
        result = ocr.process_receipt(sample("receipt_tax_discount.png"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["total"], 525.0)      # the GRAND total
        self.assertEqual(result["tax"], 25.0)         # CGST 12.50 + SGST 12.50
        self.assertEqual(result["discount"], 50.0)
        # Payment lines below the total must not become items.
        self.assertNotIn("Card Payment",
                         [item["item_name"] for item in result["items"]])

    def test_different_layout(self):
        result = ocr.process_receipt(sample("receipt_layout2.png"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["total"], 400.0)
        self.assertEqual(len(result["items"]), 3)
        # "Total Items : 3" is a count, it must not become an 3-rupee item.
        self.assertNotIn(3.0, [item["amount"] for item in result["items"]])

    def test_unreadable_receipt_is_refused(self):
        """We must never silently store a guess (section 4)."""
        result = ocr.process_receipt(sample("receipt_blurry.png"))
        self.assertFalse(result["ok"])
        self.assertIn(result["reason"], ("no_text", "low_confidence", "no_total"))
        self.assertIn("couldn't clearly read", result["message"])

    def test_missing_file(self):
        result = ocr.process_receipt(sample("does_not_exist.png"))
        self.assertFalse(result["ok"])


class TestReceiptTextParsing(unittest.TestCase):
    """Parsing the text does not need Tesseract, so this always runs."""

    def test_total_is_calculated_when_the_bill_has_none(self):
        text = "Corner Shop\nPen 20.00\nNotebook 60.00\n"
        parsed = ocr.parse_receipt_text(text, date(2026, 8, 26))
        self.assertEqual(parsed["total"], 80.0)
        self.assertEqual(parsed["total_source"], "calculated")

    def test_items_are_dropped_when_they_disagree_with_the_total(self):
        """A column of quantities read as prices must not be trusted."""
        text = "Shop\nItem A 5000.00\nItem B 6000.00\nTotal 200.00\n"
        parsed = ocr.parse_receipt_text(text, date(2026, 8, 26))
        self.assertEqual(parsed["total"], 200.0)
        self.assertFalse(parsed["items_reliable"])
        self.assertEqual(parsed["items"], [])

    def test_receipt_with_no_amounts_has_no_total(self):
        parsed = ocr.parse_receipt_text("Hello\nThank you\n", date(2026, 8, 26))
        self.assertIsNone(parsed["total"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
