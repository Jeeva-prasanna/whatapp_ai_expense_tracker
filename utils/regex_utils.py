"""
utils/regex_utils.py
====================
All the regular expressions of the project, in one place.

Two groups of helpers:

A. MONEY - pull the rupee amount out of a sentence
       "Spent Rs 450 on dinner"  ->  450.0

B. RECEIPT LINES - understand one printed line of a bill
       "Rice        650.00"      ->  ("Rice", 650.0)
       "Total       840.00"      ->  this is the total line
       "CGST 2.5%     21.00"     ->  this is a tax line, skip it

Why regex and not an LLM? Because these formats are *predictable*.
A regex is instant, free, offline and 100% explainable - and if it is
wrong you can point at the exact character that made it wrong.
"""

import re

from utils import date_utils

# ==========================================================================
#  A.  MONEY
# ==========================================================================

# A number the way people actually write rupees:
#     450        1200        1,250        1,20,000        99.50
# The first branch understands both the Indian grouping (1,20,000)
# and the Western one (120,000).
AMOUNT_BODY = r"\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?"

# Anything that means "rupees" written BEFORE the number.
CURRENCY_BEFORE_RE = re.compile(
    r"(?:₹|rs\.?|inr|rupees?)\s*(" + AMOUNT_BODY + r")",
    re.IGNORECASE,
)

# ...or written AFTER the number:  "450 rupees", "450/-", "450 Rs"
CURRENCY_AFTER_RE = re.compile(
    r"(" + AMOUNT_BODY + r")\s*(?:₹|rs\b\.?|inr\b|rupees?\b|/-)",
    re.IGNORECASE,
)

# "spent 2k on shoes"
THOUSANDS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*k\b", re.IGNORECASE)

# A verb that is usually followed by the amount.
KEYWORD_AMOUNT_RE = re.compile(
    r"\b(?:spent|spend|paid|pay|bought|cost|costs|costing|worth|price|"
    r"amount|total|bill|charged|for|of)\b\D{0,12}?(" + AMOUNT_BODY + r")",
    re.IGNORECASE,
)

# Last resort: any bare number left in the sentence.
BARE_AMOUNT_RE = re.compile(r"(" + AMOUNT_BODY + r")")

# Things that look like numbers but are NOT money, masked before we search.
TIME_RE = re.compile(r"\b\d{1,2}[:.]\d{2}\s*(?:am|pm|hrs)?\b", re.IGNORECASE)
PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*%")
LONG_NUMBER_RE = re.compile(r"\b\d{11,}\b")          # phone numbers, GSTIN
QUANTITY_RE = re.compile(r"\b\d+\s*(?:x|nos?|pcs?|kg|gm?|ml|ltr?|l)\b",
                         re.IGNORECASE)

CURRENCY_SYMBOLS = {
    "₹": "INR", "rs": "INR", "inr": "INR", "rupee": "INR", "rupees": "INR",
    "$": "USD", "usd": "USD",
    "€": "EUR", "eur": "EUR",
    "£": "GBP", "gbp": "GBP",
}


def clean_amount(raw):
    """
    '1,250.50' -> 1250.5     'Rs 840'  -> 840.0
    Returns None if there is no usable number.
    """
    if raw is None:
        return None
    text = str(raw)
    text = re.sub(r"[^\d.,]", "", text)      # keep digits, dot and comma
    text = text.replace(",", "")             # 1,20,000 -> 120000
    if text in ("", ".", ".."):
        return None
    # A stray trailing dot ("840.") would break float().
    text = text.rstrip(".")
    try:
        return float(text)
    except ValueError:
        return None


def _mask(text, patterns):
    """
    Replace every match of `patterns` with spaces.

    Spaces (not deletion) keep the string the same length, so positions
    found afterwards still line up with the original text.
    """
    masked = text
    for pattern in patterns:
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def mask_non_money(text):
    """Blank out dates, times, percentages, quantities and long numbers."""
    masked = _mask(text or "", [TIME_RE, PERCENT_RE, LONG_NUMBER_RE, QUANTITY_RE])

    # Dates are handled by date_utils so both files agree on what a date is.
    characters = list(masked)
    for start, end in date_utils.find_date_spans(masked):
        for index in range(start, min(end, len(characters))):
            characters[index] = " "
    return "".join(characters)


def extract_amount(text):
    """
    The main money function. Returns a float, or None.

    It tries five strategies in order of how *sure* each one is:

        1. Rs / INR / rupee symbol written before the number   (surest)
        2. the same written after the number
        3. a "2k" style shorthand
        4. a number that follows spent / paid / for / bought
        5. any number at all                                   (last resort)
    """
    if not text:
        return None

    searchable = mask_non_money(text)

    for pattern in (CURRENCY_BEFORE_RE, CURRENCY_AFTER_RE):
        match = pattern.search(searchable)
        if match:
            value = clean_amount(match.group(1))
            if value:
                return value

    match = THOUSANDS_RE.search(searchable)
    if match:
        value = clean_amount(match.group(1))
        if value:
            return value * 1000

    for pattern in (KEYWORD_AMOUNT_RE, BARE_AMOUNT_RE):
        match = pattern.search(searchable)
        if match:
            value = clean_amount(match.group(1))
            if value:
                return value

    return None


def extract_all_amounts(text):
    """Every money-looking number in a string (used when parsing receipts)."""
    searchable = mask_non_money(text)
    values = []
    for match in BARE_AMOUNT_RE.finditer(searchable):
        value = clean_amount(match.group(1))
        if value is not None:
            values.append(value)
    return values


def detect_currency(text):
    """Which currency the user typed. Defaults to INR."""
    lowered = (text or "").lower()
    for token, code in CURRENCY_SYMBOLS.items():
        if token in lowered:
            return code
    return "INR"


def strip_amounts(text):
    """
    Remove the money part of a sentence so only the words are left.
    "Spent Rs 450 on dinner" -> "Spent  on dinner"
    Used to build a clean description for the ML model.
    """
    cleaned = text or ""
    for pattern in (CURRENCY_BEFORE_RE, CURRENCY_AFTER_RE, THOUSANDS_RE):
        cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(r"(?:₹|\brs\b\.?|\binr\b|\brupees?\b|/-)", " ",
                     cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d[\d,]*(?:\.\d{1,2})?\b", " ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


# ==========================================================================
#  B.  RECEIPT LINES
# ==========================================================================

# Words that mark the grand total, most specific first.
TOTAL_KEYWORDS = [
    "grand total", "net payable", "amount payable", "net amount",
    "total amount", "bill amount", "total payable", "net total",
    "total", "amount", "payable",
]

# "Total" lines that are NOT the money total.
NOT_TOTAL_KEYWORDS = [
    "sub total", "subtotal", "total qty", "total quantity", "total items",
    "total item", "total nos", "no of items", "items total qty",
]

TAX_KEYWORDS = [
    "gst", "cgst", "sgst", "igst", "vat", "tax", "cess",
    "service charge", "service chrg", "svc charge", "round off", "roundoff",
    "rounding", "packing charge", "delivery charge",
]

DISCOUNT_KEYWORDS = [
    "discount", "disc.", "disc ", "savings", "you saved", "saved",
    "offer", "coupon", "promo", "less",
]

# Lines that are shop admin, not products.
NOISE_KEYWORDS = [
    "invoice", "bill no", "bill number", "receipt no", "gstin", "gst no",
    "tin no", "cashier", "counter", "terminal", "auth code", "ref no",
    "thank", "visit again", "welcome", "customer copy", "www.", ".com",
    "phone", "tel:", "mob:", "mobile", "date", "time", "table",
    "cash", "card", "change", "balance", "tender", "upi", "paytm",
    "qty", "rate", "description", "particulars", "hsn", "mrp", "s.no",
    "item name", "amount", "address", "pin code", "signature",
]

# A leading list number:  "1. Rice"  /  "2) Milk"
LEADING_INDEX_RE = re.compile(r"^\s*\d{1,2}\s*[.)\-]\s+")

# Quantity written just before the price:  "Rice 2 x 325", "Milk 1L"
QUANTITY_TAIL_RE = re.compile(
    r"[\s@x*×]*(?:x\s*)?\d+(?:\.\d+)?\s*"
    r"(?:x|×|@|kgs?|gms?|gm|g|ml|ltrs?|ltr|lt|l|nos?|pcs?|pkt|pack)?"
    r"[\s@x*×]*$",
    re.IGNORECASE,
)

# Tesseract often puts spaces around the decimal point: "1000 . 00".
SPACED_THOUSAND_RE = re.compile(r"(\d)\s*,\s*(\d{2,3})\b")
SPACED_DECIMAL_RE = re.compile(r"(\d)\s*\.\s*(\d{1,2})\b")


def normalize_ocr_line(line):
    """
    Repair the spacing mistakes Tesseract makes inside numbers.

        "Total 1000 . 00"   ->  "Total 1000.00"
        "Rice  1, 250 . 50" ->  "Rice  1,250.50"

    Without this the last number on the line would be read as "00",
    and the bill total would come out as zero.
    """
    if not line:
        return line
    fixed = SPACED_THOUSAND_RE.sub(r"\1,\2", line)
    fixed = SPACED_DECIMAL_RE.sub(r"\1.\2", fixed)
    return fixed


def is_count_line(line):
    """'Total Items : 3' - a quantity line, never a price line."""
    return _contains(line, NOT_TOTAL_KEYWORDS)

# Any number, used to find the price at the end of a line.
NUMBER_IN_LINE_RE = re.compile(r"\d[\d,]*(?:\.\d{1,2})?")

# Characters Tesseract commonly confuses with digits.
OCR_DIGIT_FIXES = {"O": "0", "o": "0", "D": "0", "Q": "0",
                   "l": "1", "I": "1", "|": "1",
                   "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2"}


def fix_ocr_digits(token):
    """
    Repair a price that OCR mangled: 'l20' -> '120', '8O0' -> '800'.

    Only applied when the token is mostly digits already, so real words
    like "Soap" are never touched.
    """
    if not token:
        return token
    digits = sum(1 for character in token if character.isdigit())
    if digits == 0 or digits < len(token.replace(".", "").replace(",", "")) / 2:
        return token
    return "".join(OCR_DIGIT_FIXES.get(character, character) for character in token)


def _contains(line, keywords):
    """
    Does the line contain any of these keywords as a WHOLE word?

    Whole-word matching matters more than it looks: a plain substring
    test made "Vitamin C Tablets" a noise line, because "Tablets"
    contains the word "table". The lookarounds below stop that, while
    still allowing keywords that end in punctuation such as "www." or
    "tel:".
    """
    lowered = line.lower()
    for keyword in keywords:
        if not keyword:
            continue
        prefix = r"(?<![a-z0-9])" if keyword[0].isalnum() else ""
        suffix = r"(?![a-z0-9])" if keyword[-1].isalnum() else ""
        if re.search(prefix + re.escape(keyword) + suffix, lowered):
            return True
    return False


def is_total_line(line):
    """True when this line holds the grand total of the bill."""
    lowered = " " + line.lower().strip() + " "
    if _contains(lowered, NOT_TOTAL_KEYWORDS):
        return False
    if _contains(lowered, TAX_KEYWORDS):
        return False
    return any(keyword in lowered for keyword in TOTAL_KEYWORDS)


def is_subtotal_line(line):
    lowered = line.lower()
    return "sub total" in lowered or "subtotal" in lowered


def is_tax_line(line):
    return _contains(line, TAX_KEYWORDS)


def is_discount_line(line):
    return _contains(line, DISCOUNT_KEYWORDS)


def is_noise_line(line):
    """Shop address, GSTIN, 'thank you', payment mode... - not a product."""
    stripped = line.strip()
    if len(stripped) < 3:
        return True
    letters = sum(1 for character in stripped if character.isalpha())
    if letters < 2:                      # a line of just digits or dashes
        return True
    return _contains(stripped, NOISE_KEYWORDS)


def parse_receipt_line(line):
    """
    Turn one printed line into (item_name, amount).

    Rule: the price is the LAST number on the line, everything before it
    is the name. That single rule copes with all of these:

        Rice              650.00
        2. Milk 500ml      70
        Biscuits  2 x 60  120.00
    """
    if not line:
        return None

    working = normalize_ocr_line(LEADING_INDEX_RE.sub("", line.strip()))
    matches = list(NUMBER_IN_LINE_RE.finditer(working))
    if not matches:
        return None

    last = matches[-1]
    amount = clean_amount(fix_ocr_digits(last.group(0)))
    if amount is None or amount <= 0:
        return None

    name = working[: last.start()]
    # Strip trailing quantities repeatedly: "Butter Naan  2 x 60" needs two
    # passes ("60" first, then "2 x").
    for _ in range(3):
        shortened = QUANTITY_TAIL_RE.sub("", name)
        if shortened == name:
            break
        name = shortened
    name = re.sub(r"(?:₹|\brs\b\.?|\binr\b)", " ", name, flags=re.IGNORECASE)
    name = name.strip(" .:-–—*|\t")
    name = re.sub(r"\s{2,}", " ", name)

    letters = sum(1 for character in name if character.isalpha())
    if letters < 2:
        return None

    return name, amount


def extract_total(lines):
    """
    Find the grand total of a bill.

    Preference order: an explicit "Grand total" line, then any "Total"
    line, then "Sub total".

    Returns (amount, line_index) so the caller knows WHERE the total was
    printed - everything below it is payment information, not shopping.
    Returns (None, None) when the bill has no readable total.
    """
    best = (None, None)

    for index, raw_line in enumerate(lines):
        line = normalize_ocr_line(raw_line)
        if not is_total_line(line):
            continue
        numbers = NUMBER_IN_LINE_RE.findall(line)
        if not numbers:
            continue
        amount = clean_amount(fix_ocr_digits(numbers[-1]))
        if amount is None or amount <= 0:
            continue
        lowered = line.lower()
        # A "grand total" beats a plain "total" further up the bill.
        if "grand total" in lowered or "net payable" in lowered:
            return amount, index
        best = (amount, index)

    if best[0] is not None:
        return best

    for index, raw_line in enumerate(lines):
        line = normalize_ocr_line(raw_line)
        if is_subtotal_line(line):
            numbers = NUMBER_IN_LINE_RE.findall(line)
            if numbers:
                amount = clean_amount(fix_ocr_digits(numbers[-1]))
                if amount:
                    return amount, index

    return None, None


def extract_merchant(lines):
    """
    Guess the shop name.

    Almost every printed bill puts the shop name in the first two or
    three lines, so we take the first line near the top that reads like a
    name: mostly letters, no price, not a "tax invoice" heading.
    """
    for line in lines[:6]:
        stripped = line.strip(" *-=_|\t")
        if len(stripped) < 3 or len(stripped) > 60:
            continue
        lowered = stripped.lower()
        if any(word in lowered for word in
               ("invoice", "receipt", "bill", "gstin", "welcome", "date",
                "estimate", "cash memo", "customer")):
            continue
        letters = sum(1 for character in stripped if character.isalpha())
        digits = sum(1 for character in stripped if character.isdigit())
        if letters >= 3 and letters > digits:
            return re.sub(r"\s{2,}", " ", stripped).title()
    return None
