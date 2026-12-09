"""
config.py
=========
One single place where every setting of the project lives.

Nothing sensitive is written inside this file. Secrets (WhatsApp token,
MySQL password, ...) are read from a ".env" file that sits next to this
file and is NEVER committed to git. See ".env.example" for the template.

Every other module imports its settings from here, so if you need to
change a value you change it in exactly one place.
"""

import os

from dotenv import load_dotenv

# --------------------------------------------------------------------------
# Load the .env file
# --------------------------------------------------------------------------
# BASE_DIR is the folder that contains this file (the project root).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# load_dotenv reads .env and pushes every KEY=VALUE line into os.environ.
load_dotenv(os.path.join(BASE_DIR, ".env"))


def _text(name, default=""):
    """Read a text setting from the environment."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip()


def _number(name, default):
    """Read a numeric setting from the environment (falls back if invalid)."""
    raw = _text(name)
    if raw == "":
        return default
    try:
        return type(default)(raw)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------
# 1. WhatsApp Cloud API
# --------------------------------------------------------------------------
WHATSAPP_ACCESS_TOKEN = _text("WHATSAPP_ACCESS_TOKEN")
WHATSAPP_PHONE_NUMBER_ID = _text("WHATSAPP_PHONE_NUMBER_ID")
WHATSAPP_VERIFY_TOKEN = _text("WHATSAPP_VERIFY_TOKEN", "my_verify_token")

# Version of Meta's Graph API that the Cloud API lives behind.
WHATSAPP_API_VERSION = _text("WHATSAPP_API_VERSION", "v21.0")
GRAPH_API_BASE = "https://graph.facebook.com/" + WHATSAPP_API_VERSION

# --------------------------------------------------------------------------
# 2. MySQL
# --------------------------------------------------------------------------
MYSQL_HOST = _text("MYSQL_HOST", "localhost")
MYSQL_PORT = _number("MYSQL_PORT", 3306)
MYSQL_USER = _text("MYSQL_USER", "root")
MYSQL_PASSWORD = _text("MYSQL_PASSWORD", "")
MYSQL_DATABASE = _text("MYSQL_DATABASE", "expense_tracker")

# --------------------------------------------------------------------------
# 3. Tesseract OCR
# --------------------------------------------------------------------------
# On Windows the Tesseract program is NOT on the PATH after installation,
# so pytesseract has to be told exactly where the .exe lives.
# Change TESSERACT_CMD in .env if you installed it somewhere else.
TESSERACT_CMD = _text(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
)

# --------------------------------------------------------------------------
# 4. Folders and files
# --------------------------------------------------------------------------
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ML_FOLDER = os.path.join(BASE_DIR, "ml")
MODEL_PATH = os.path.join(ML_FOLDER, "expense_classifier.pkl")
TRAINING_DATA_PATH = os.path.join(ML_FOLDER, "training_data.csv")
HOLDOUT_DATA_PATH = os.path.join(ML_FOLDER, "holdout_examples.csv")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --------------------------------------------------------------------------
# 5. Flask
# --------------------------------------------------------------------------
FLASK_HOST = _text("FLASK_HOST", "0.0.0.0")
FLASK_PORT = _number("FLASK_PORT", 5000)
FLASK_DEBUG = _text("FLASK_DEBUG", "True").lower() in ("1", "true", "yes")

# --------------------------------------------------------------------------
# 6. Business rules  (the "knobs" of the assistant)
# --------------------------------------------------------------------------
CURRENCY_SYMBOL = "\u20b9"  # the Indian Rupee sign

# The 11 categories the ML model is allowed to predict.
CATEGORIES = [
    "Food",
    "Groceries",
    "Transportation",
    "Shopping",
    "Entertainment",
    "Healthcare",
    "Education",
    "Bills",
    "Travel",
    "Personal Care",
    "Other",
]

DEFAULT_CATEGORY = "Other"

# Small emoji next to each category, only used to make WhatsApp replies
# pleasant to read.
CATEGORY_EMOJI = {
    "Food": "\U0001f354",           # burger
    "Groceries": "\U0001f6d2",      # trolley
    "Transportation": "\U0001f695",  # taxi
    "Shopping": "\U0001f6cd",       # shopping bags
    "Entertainment": "\U0001f3ac",  # clapper board
    "Healthcare": "\U0001f48a",     # pill
    "Education": "\U0001f4da",      # books
    "Bills": "\U0001f4a1",          # light bulb
    "Travel": "\u2708",             # aeroplane
    "Personal Care": "\U0001f9f4",  # lotion bottle
    "Other": "\U0001f4e6",          # package
}

# If Logistic Regression is less sure than this about a prediction we do
# not trust it and fall back to a safer answer.
CLASSIFIER_CONFIDENCE_THRESHOLD = _number("CLASSIFIER_CONFIDENCE_THRESHOLD", 0.35)

# An individual receipt line needs a slightly higher bar, because item
# names are short and noisy ("MILK 500ML").
ITEM_CONFIDENCE_THRESHOLD = _number("ITEM_CONFIDENCE_THRESHOLD", 0.40)

# Budget alerts are sent when the user crosses these percentages.
BUDGET_ALERT_LEVELS = [80, 100]

# Anomaly detection: flag a category when
#     this month > average + (ANOMALY_STD_MULTIPLIER x standard deviation)
ANOMALY_STD_MULTIPLIER = _number("ANOMALY_STD_MULTIPLIER", 1.5)
# ... but only if we have at least this many completed months of history,
ANOMALY_MIN_MONTHS = _number("ANOMALY_MIN_MONTHS", 2)
# ... and only if the rupee difference is actually worth mentioning,
ANOMALY_MIN_DIFFERENCE = _number("ANOMALY_MIN_DIFFERENCE", 500.0)
# ... and only if it is a meaningful jump in percentage terms too.
# (Without this, a very steady category gets flagged for a 15% wobble,
#  because its standard deviation is tiny.)
ANOMALY_MIN_PERCENT = _number("ANOMALY_MIN_PERCENT", 20.0)

# Duplicate detection: same amount + same merchant within this many days.
DUPLICATE_WINDOW_DAYS = _number("DUPLICATE_WINDOW_DAYS", 1)

# A receipt whose OCR text is shorter than this is treated as unreadable.
OCR_MIN_TEXT_LENGTH = _number("OCR_MIN_TEXT_LENGTH", 15)
# Average per-word confidence (0-100) below which we ask for a better photo.
OCR_MIN_CONFIDENCE = _number("OCR_MIN_CONFIDENCE", 45.0)

# Largest single expense we accept from a text message. Protects the
# database from typos like "spent 45000000 on tea".
MAX_EXPENSE_AMOUNT = _number("MAX_EXPENSE_AMOUNT", 10_000_000.0)


def money(amount):
    """
    Format a number the way the bot shows it on WhatsApp.

    >>> money(24650)
    '\u20b924,650.00'
    >>> money(-2369)
    '-\u20b92,369.00'
    """
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        amount = 0.0
    sign = "-" if amount < 0 else ""
    return "{}{}{:,.2f}".format(sign, CURRENCY_SYMBOL, abs(amount))


def money_short(amount):
    """Same as money() but hides ".00" for whole rupee values."""
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        amount = 0.0
    if abs(amount - round(amount)) < 0.005:
        sign = "-" if amount < 0 else ""
        return "{}{}{:,.0f}".format(sign, CURRENCY_SYMBOL, abs(round(amount)))
    return money(amount)
