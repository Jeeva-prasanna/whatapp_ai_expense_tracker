"""
services/ocr.py
===============
Reads a photograph of a bill and turns it into structured data.

    photo  ->  Tesseract OCR  ->  raw text  ->  regex  ->  {merchant, date,
                                                            items, total}

We do NOT train an OCR model. Tesseract is an existing, well tested
engine; our job is only to (a) clean the image so Tesseract has an easy
time, and (b) make sense of the lines of text it gives back.

The golden rule of this file: **if we are not sure, we say so.**
A wrong expense silently saved is far worse than asking the user to
retake the photo, so process_receipt() returns ok=False whenever the
text is too short, the confidence is too low, or no total can be found.
"""

import os

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

import config
from utils import date_utils, regex_utils

# --------------------------------------------------------------------------
#  Tell pytesseract where the Tesseract program is.
#  On Windows it is NOT on the PATH, which is the single most common
#  "it works on my friend's laptop" error in this kind of project.
# --------------------------------------------------------------------------
try:
    import pytesseract

    if config.TESSERACT_CMD and os.path.exists(config.TESSERACT_CMD):
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
    PYTESSERACT_AVAILABLE = True
except ImportError:                                   # pragma: no cover
    pytesseract = None
    PYTESSERACT_AVAILABLE = False


# The message the bot sends when a receipt cannot be trusted.
OCR_FAILURE_MESSAGE = (
    "⚠️ I couldn't clearly read this receipt.\n"
    "Please send a clearer image or enter the expense manually.\n\n"
    "Example: Spent ₹450 on dinner"
)


def check_tesseract():
    """Used by /health and by the setup instructions. -> (ok, message)"""
    if not PYTESSERACT_AVAILABLE:
        return False, "pytesseract is not installed"
    try:
        return True, "tesseract {}".format(pytesseract.get_tesseract_version())
    except Exception as error:
        return False, ("Tesseract program not found. Install it and set "
                       "TESSERACT_CMD in .env. ({})".format(error))


# ==========================================================================
#  1. Image clean-up
# ==========================================================================

def preprocess_image(image_path):
    """
    Make a phone photo easier for Tesseract.

    Four cheap steps, all from Pillow (no OpenCV needed):
        1. grayscale          - colour tells us nothing about letters
        2. upscale small images - Tesseract likes text about 30px tall
        3. autocontrast + sharpen - fixes dim indoor lighting
        4. threshold to pure black/white - removes paper texture
    """
    image = Image.open(image_path)

    if image.mode != "L":
        image = image.convert("L")

    # Upscale until the short side is at least 1000 pixels.
    width, height = image.size
    shortest = min(width, height)
    if shortest < 1000:
        factor = min(3.0, 1000.0 / max(shortest, 1))
        image = image.resize((int(width * factor), int(height * factor)),
                             Image.LANCZOS)

    image = ImageOps.autocontrast(image, cutoff=2)
    image = ImageEnhance.Sharpness(image).enhance(1.6)
    image = image.filter(ImageFilter.MedianFilter(size=3))

    # Simple global threshold: anything darker than 160 becomes black.
    image = image.point(lambda pixel: 0 if pixel < 160 else 255, mode="1")
    return image


# ==========================================================================
#  2. Running Tesseract
# ==========================================================================

# --psm tells Tesseract how the page is laid out.
#   6 = one uniform block of text        (works for flat, cropped bills)
#   4 = a single column of variable text (works for long till rolls)
# We run both and keep whichever result Tesseract was more confident about.
PSM_MODES = (6, 4)


def _average_confidence(data):
    """Mean per-word confidence (0-100) from Tesseract's detailed output."""
    scores = []
    for word, confidence in zip(data.get("text", []), data.get("conf", [])):
        if not str(word).strip():
            continue
        try:
            value = float(confidence)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            scores.append(value)
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def read_text(image_path, preprocess=True):
    """
    Run Tesseract and return (text, confidence).
    Confidence is the average per-word score, 0-100.
    """
    if not PYTESSERACT_AVAILABLE:
        return "", 0.0

    try:
        image = preprocess_image(image_path) if preprocess else Image.open(image_path)
    except Exception as error:
        print("[ocr] could not open image:", error)
        return "", 0.0

    best_text, best_confidence = "", -1.0

    for psm in PSM_MODES:
        options = "--oem 3 --psm {}".format(psm)
        try:
            data = pytesseract.image_to_data(
                image, config=options, output_type=pytesseract.Output.DICT
            )
            text = pytesseract.image_to_string(image, config=options)
        except Exception as error:
            print("[ocr] tesseract failed (psm {}): {}".format(psm, error))
            continue

        confidence = _average_confidence(data)
        # Prefer the run that is both confident AND produced real text.
        if confidence > best_confidence and len(text.strip()) >= 5:
            best_text, best_confidence = text, confidence

    return best_text, max(best_confidence, 0.0)


# ==========================================================================
#  3. Making sense of the text
# ==========================================================================

def parse_receipt_text(text, reference_date=None):
    """
    Turn the raw OCR text into a dictionary:

        {"merchant": "ABC Supermarket",
         "date": date(2026, 8, 26),
         "items": [{"item_name": "Rice", "amount": 650.0}, ...],
         "subtotal": 840.0, "tax": 0.0, "discount": 0.0,
         "total": 840.0, "total_source": "printed"}
    """
    # Clean each line once: Tesseract likes to put spaces inside numbers
    # ("1000 . 00"), which would otherwise ruin every amount we read.
    lines = [regex_utils.normalize_ocr_line(line.strip())
             for line in (text or "").splitlines() if line.strip()]

    merchant = regex_utils.extract_merchant(lines)
    receipt_date = date_utils.parse_explicit_date(text, reference_date) \
        or (reference_date or date_utils.today())

    total, total_index = regex_utils.extract_total(lines)

    # Where does the item list stop? Everything after the total line is
    # payment information ("CASH 1000", "CHANGE 160"), not shopping.
    stop_index = total_index if total_index is not None else len(lines)

    items, tax, discount = [], 0.0, 0.0

    for line in lines[:stop_index]:
        # "Total Items : 3" is a count, not a price.
        if regex_utils.is_count_line(line):
            continue

        if regex_utils.is_tax_line(line):
            numbers = regex_utils.NUMBER_IN_LINE_RE.findall(line)
            if numbers:
                value = regex_utils.clean_amount(numbers[-1])
                if value:
                    tax += value
            continue

        if regex_utils.is_discount_line(line):
            numbers = regex_utils.NUMBER_IN_LINE_RE.findall(line)
            if numbers:
                value = regex_utils.clean_amount(numbers[-1])
                if value:
                    discount += value
            continue

        if regex_utils.is_subtotal_line(line) or regex_utils.is_total_line(line):
            continue
        if regex_utils.is_noise_line(line):
            continue

        parsed = regex_utils.parse_receipt_line(line)
        if parsed:
            name, amount = parsed
            items.append({"item_name": name, "amount": round(amount, 2)})

    items_sum = round(sum(item["amount"] for item in items), 2)

    total_source = "printed"
    if total is None or total <= 0:
        # No "Total" line on the bill: add the items up ourselves.
        if items_sum > 0:
            total = round(items_sum + tax - discount, 2)
            total_source = "calculated"
        else:
            total = None

    # Sanity check: if the item lines add up to far more than the printed
    # total, our line parsing went wrong (a column of quantities read as
    # prices, for example). Keep the printed total, throw the items away.
    items_reliable = True
    if total and items_sum > 0:
        if items_sum > total * 1.6 or items_sum < total * 0.4:
            items_reliable = False

    return {
        "merchant": merchant,
        "date": receipt_date,
        "items": items if items_reliable else [],
        "items_sum": items_sum,
        "items_reliable": items_reliable,
        "tax": round(tax, 2),
        "discount": round(discount, 2),
        "total": round(total, 2) if total else None,
        "total_source": total_source,
        "line_count": len(lines),
    }


# ==========================================================================
#  4. The one function the rest of the project calls
# ==========================================================================

def process_receipt(image_path, reference_date=None):
    """
    Full pipeline for one photo.

    Returns {"ok": True, ...parsed fields...}
    or      {"ok": False, "reason": "...", "message": OCR_FAILURE_MESSAGE}
    """
    available, message = check_tesseract()
    if not available:
        return {"ok": False, "reason": "tesseract_missing", "detail": message,
                "message": OCR_FAILURE_MESSAGE}

    text, confidence = read_text(image_path)

    # Guard 1 - almost nothing was read at all.
    if len(text.strip()) < config.OCR_MIN_TEXT_LENGTH:
        return {"ok": False, "reason": "no_text", "confidence": confidence,
                "raw_text": text, "message": OCR_FAILURE_MESSAGE}

    # Guard 2 - letters were read, but Tesseract itself was unsure.
    if confidence < config.OCR_MIN_CONFIDENCE:
        return {"ok": False, "reason": "low_confidence", "confidence": confidence,
                "raw_text": text, "message": OCR_FAILURE_MESSAGE}

    parsed = parse_receipt_text(text, reference_date)

    # Guard 3 - readable text, but no amount anywhere. Nothing to store.
    if not parsed.get("total"):
        parsed.update({"ok": False, "reason": "no_total",
                       "confidence": confidence, "raw_text": text,
                       "message": OCR_FAILURE_MESSAGE})
        return parsed

    parsed.update({"ok": True, "confidence": round(confidence, 1),
                   "raw_text": text})
    return parsed
