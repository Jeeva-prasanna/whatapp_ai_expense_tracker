"""
check_setup.py
==============
Run this FIRST, and any time something stops working.

It checks all seven things that have to be right before the bot can run,
and tells you the exact command to fix whichever one is broken:

    1. Python version
    2. the eleven pip packages
    3. the .env file
    4. MySQL connection + the four tables
    5. Tesseract OCR
    6. NLTK data (punkt + stopwords)
    7. the trained ML model

    python check_setup.py
"""

import importlib
import os
import sys

PASS = "[ OK ]"
FAIL = "[FAIL]"
WARN = "[WARN]"

problems = []


def report(status, title, detail="", fix=""):
    print("{} {:<26} {}".format(status, title, detail))
    if status == FAIL and fix:
        print("       fix: {}".format(fix))
        problems.append(title)


print("=" * 68)
print("  SETUP CHECK - WhatsApp Expense Assistant")
print("=" * 68)

# -- 1. Python -------------------------------------------------------------
version = sys.version_info
if version >= (3, 9):
    report(PASS, "Python", "{}.{}.{}".format(*version[:3]))
else:
    report(FAIL, "Python", "{}.{}.{}".format(*version[:3]),
           "install Python 3.9 or newer from python.org")

# -- 2. Packages -----------------------------------------------------------
PACKAGES = [
    ("flask", "Flask"),
    ("requests", "requests"),
    ("dotenv", "python-dotenv"),
    ("mysql.connector", "mysql-connector-python"),
    ("pytesseract", "pytesseract"),
    ("PIL", "Pillow"),
    ("nltk", "nltk"),
    ("sklearn", "scikit-learn"),
    ("joblib", "joblib"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
]

missing = []
for module_name, package_name in PACKAGES:
    try:
        importlib.import_module(module_name)
    except ImportError:
        missing.append(package_name)

if missing:
    report(FAIL, "Python packages", "missing: " + ", ".join(missing),
           "pip install -r requirements.txt")
else:
    report(PASS, "Python packages", "all {} installed".format(len(PACKAGES)))

# Everything below needs the packages, so stop here if they are missing.
if missing:
    print("\nInstall the packages first, then run this again.")
    sys.exit(1)

import config  # noqa: E402

# -- 3. .env ---------------------------------------------------------------
env_path = os.path.join(config.BASE_DIR, ".env")
if not os.path.exists(env_path):
    report(FAIL, ".env file", "not found",
           "copy .env.example .env   (then edit it)")
else:
    report(PASS, ".env file", "found")

# -- 4. MySQL --------------------------------------------------------------
import database  # noqa: E402

database_ok, database_message = database.check_connection()
if not database_ok:
    report(FAIL, "MySQL connection", database_message,
           "check MYSQL_* in .env, then: python database.py --init")
else:
    with database.get_cursor() as cursor:
        cursor.execute("SHOW TABLES")
        tables = {list(row.values())[0] for row in cursor.fetchall()}

    expected = {"users", "expenses", "expense_items", "pending_expenses"}
    if expected.issubset(tables):
        report(PASS, "MySQL tables", "{} tables in '{}'".format(
            len(expected), config.MYSQL_DATABASE))
    else:
        report(FAIL, "MySQL tables",
               "missing: " + ", ".join(sorted(expected - tables)),
               "python database.py --init")

# -- 5. Tesseract ----------------------------------------------------------
from services import ocr  # noqa: E402

tesseract_ok, tesseract_message = ocr.check_tesseract()
if tesseract_ok:
    report(PASS, "Tesseract OCR", tesseract_message)
else:
    report(FAIL, "Tesseract OCR", tesseract_message,
           r"install it, then set TESSERACT_CMD in .env "
           r"(Windows default: C:\Program Files\Tesseract-OCR\tesseract.exe)")

# -- 6. NLTK data ----------------------------------------------------------
from services import nlp  # noqa: E402

tokens = nlp.tokenize("Spent 450 on dinner yesterday")
stopword_count = len(nlp.get_stopwords())

if nlp._load_nltk():
    report(PASS, "NLTK data", "punkt + stopwords ({} words)".format(stopword_count))
else:
    report(WARN, "NLTK data",
           "could not be downloaded - using the built-in fallback list")
    print("       (the bot still works; to fix it run:")
    print("        python -c \"import nltk; nltk.download('punkt'); "
          "nltk.download('punkt_tab'); nltk.download('stopwords')\")")

# -- 7. ML model -----------------------------------------------------------
from services import classifier  # noqa: E402

if classifier.is_model_available():
    metrics = classifier.get_metrics()
    report(PASS, "ML model", "test acc {} | real-world acc {} | {} rows".format(
        metrics.get("test_accuracy"), metrics.get("holdout_accuracy"),
        metrics.get("training_rows")))
else:
    report(FAIL, "ML model", "not trained yet",
           "python ml/build_training_data.py  &&  python ml/train_model.py")

# -- 8. WhatsApp credentials (a warning, not an error) ---------------------
from services import whatsapp  # noqa: E402

if whatsapp.is_configured():
    report(PASS, "WhatsApp Cloud API", "credentials found - live mode")
else:
    report(WARN, "WhatsApp Cloud API",
           "not configured - offline mode (replies print in the terminal)")

# -- summary ---------------------------------------------------------------
print("=" * 68)
if problems:
    print("  {} problem(s) to fix: {}".format(len(problems), ", ".join(problems)))
    sys.exit(1)

print("  Everything is ready.")
print("  Try:  python tests/simulate.py --demo")
print("  Then: python app.py")
print("=" * 68)
