"""
tests/make_sample_receipts.py
=============================
Draws a handful of fake receipt images into the samples/ folder so you can
test the OCR pipeline (and demo the project) without owning a printer.

Run:  python tests/make_sample_receipts.py
"""

import os
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

SAMPLES_DIR = os.path.join(config.BASE_DIR, "samples")

# A monospaced font makes the columns line up like a real till roll.
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf",                        # Windows
    r"C:\Windows\Fonts\cour.ttf",                           # Windows
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",  # Linux
    "/System/Library/Fonts/Menlo.ttc",                      # macOS
]


def _font(size):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_receipt(file_name, lines, width=760, font_size=26, blur=0.0):
    """Render a list of text lines onto a white 'paper' image."""
    font = _font(font_size)
    line_height = font_size + 12
    height = line_height * len(lines) + 90

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    y = 45
    for line in lines:
        draw.text((40, y), line, fill="black", font=font)
        y += line_height

    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))

    os.makedirs(SAMPLES_DIR, exist_ok=True)
    path = os.path.join(SAMPLES_DIR, file_name)
    image.save(path)
    return path


RECEIPTS = {
    # 1. The exact example from the project specification.
    "receipt_simple.png": [
        "ABC Supermarket",
        "Main Road, Bengaluru",
        "Date: 26-08-2026",
        "--------------------------",
        "Rice                650.00",
        "Milk                 70.00",
        "Biscuits            120.00",
        "--------------------------",
        "Total               840.00",
        "Thank you, visit again",
    ],

    # 2. Mixed categories - proves item-level classification works.
    "receipt_mixed.png": [
        "Green Mart",
        "Date: 24-08-2026",
        "--------------------------",
        "Rice 5kg            650.00",
        "Milk 1L              70.00",
        "Shampoo             180.00",
        "Toothpaste          100.00",
        "--------------------------",
        "Total              1000.00",
        "CASH               1000.00",
    ],

    # 3. Restaurant bill with tax and a discount.
    "receipt_tax_discount.png": [
        "Spice Garden Restaurant",
        "GSTIN: 29ABCDE1234F1Z5",
        "Bill No: 4471   Date: 22/08/2026",
        "==========================",
        "Paneer Butter Masala 320.00",
        "Butter Naan  2 x 60  120.00",
        "Cold Coffee         110.00",
        "--------------------------",
        "Sub Total           550.00",
        "Discount             50.00",
        "CGST 2.5%            12.50",
        "SGST 2.5%            12.50",
        "--------------------------",
        "Grand Total         525.00",
        "Card Payment        525.00",
    ],

    # 4. A different layout: numbered lines, right-aligned prices.
    "receipt_layout2.png": [
        "MEDPLUS PHARMACY",
        "Invoice 88231",
        "Date : 20/08/2026",
        "1. Paracetamol 500mg     45.00",
        "2. Cough Syrup          135.00",
        "3. Vitamin C Tablets    220.00",
        "Total Items : 3",
        "Net Payable             400.00",
    ],

    # 5. Deliberately unreadable - tests the failure path.
    "receipt_blurry.png": [
        "SOME SHOP",
        "Item A   120.00",
        "Total    120.00",
    ],
}


if __name__ == "__main__":
    for name, lines in RECEIPTS.items():
        blur = 6.0 if "blurry" in name else 0.0
        size = 22 if "layout2" in name or "tax" in name else 26
        path = draw_receipt(name, lines, font_size=size, blur=blur)
        print("wrote", path)
