"""
utils/date_utils.py
===================
Everything about dates lives here.

Two different jobs:

1.  Understand the date a *user* typed:
        "yesterday", "26/08/2026", "on 5th Aug", "3 days ago"
2.  Understand the date printed on a *receipt*:
        "Date: 26-08-2026", "26 Aug 2026", "2026-08-26"

...plus the small calendar helpers the monthly reports need
(first/last day of a month, previous month, month names).

IMPORTANT: we read numeric dates in the Indian style, day first.
So 05/08/2026 means 5 August 2026, not 8 May 2026.
"""

import calendar
import re
from datetime import date, datetime, timedelta

# --------------------------------------------------------------------------
#  Month names -> month number
# --------------------------------------------------------------------------
MONTH_NUMBERS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

MONTH_WORDS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"

WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}

# --------------------------------------------------------------------------
#  The four date shapes we recognise
# --------------------------------------------------------------------------
# 2026-08-26  (ISO, the way MySQL stores dates)
ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")

# 26 Aug 2026 / 5th August / 26-Aug-2026
DAY_MONTH_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?[\s\-/]*(" + MONTH_WORDS + r")[a-z]*\.?"
    r"(?:[\s\-/,]*(\d{2,4}))?\b",
    re.IGNORECASE,
)

# Aug 26 2026 / August 26th, 2026
MONTH_DAY_RE = re.compile(
    r"\b(" + MONTH_WORDS + r")[a-z]*\.?[\s\-/]*(\d{1,2})(?:st|nd|rd|th)?"
    r"(?:[\s,]*(\d{2,4}))?\b",
    re.IGNORECASE,
)

# 26/08/2026, 26-08-26, 26.08.2026
NUMERIC_DATE_RE = re.compile(
    r"\b(\d{1,2})[/\-.](\d{1,2})(?:[/\-.](\d{2,4}))?\b"
)

DAYS_AGO_RE = re.compile(r"\b(\d{1,3})\s*days?\s*(?:ago|back|before)\b", re.IGNORECASE)


def today():
    """Today's date. Wrapped in a function so tests can patch it easily."""
    return date.today()


def _expand_year(year_text, default_year=None):
    """'26' -> 2026, '2026' -> 2026, missing -> current year."""
    if default_year is None:
        default_year = today().year
    if not year_text:
        return default_year
    year = int(year_text)
    if year < 100:
        year += 2000
    return year


def _safe_date(year, month, day):
    """Build a date, or return None if the numbers are impossible."""
    try:
        return date(year, month, day)
    except ValueError:
        return None


# ==========================================================================
#  1. Relative dates typed by the user
# ==========================================================================

def parse_relative_date(text, reference=None):
    """
    Understand words like 'yesterday' or 'last friday'.
    Returns a date, or None if no relative word was found.
    """
    if reference is None:
        reference = today()
    lowered = (text or "").lower()

    if "day before yesterday" in lowered:
        return reference - timedelta(days=2)
    if "yesterday" in lowered or "last night" in lowered or "yday" in lowered:
        return reference - timedelta(days=1)
    if "today" in lowered or "tonight" in lowered or "just now" in lowered:
        return reference
    if "tomorrow" in lowered:
        return reference + timedelta(days=1)

    match = DAYS_AGO_RE.search(lowered)
    if match:
        return reference - timedelta(days=int(match.group(1)))

    # "last monday" / "on friday" -> the most recent day with that name
    for name, weekday_number in WEEKDAYS.items():
        if re.search(r"\b(?:last|on|this|past)\s+" + name + r"\b", lowered):
            days_back = (reference.weekday() - weekday_number) % 7
            if days_back == 0:
                days_back = 7
            return reference - timedelta(days=days_back)

    return None


# ==========================================================================
#  2. Written-out dates (user messages AND receipts)
# ==========================================================================

def parse_explicit_date(text, reference=None):
    """
    Find a real printed date such as 26/08/2026 or 26 Aug 2026.
    Returns a date, or None.
    """
    if reference is None:
        reference = today()
    if not text:
        return None

    # (a) ISO first - it is unambiguous.
    match = ISO_DATE_RE.search(text)
    if match:
        found = _safe_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if found:
            return found

    # (b) "26 Aug 2026"
    match = DAY_MONTH_RE.search(text)
    if match:
        month = MONTH_NUMBERS.get(match.group(2).lower()[:3])
        found = _safe_date(_expand_year(match.group(3), reference.year),
                           month, int(match.group(1)))
        if found:
            return found

    # (c) "Aug 26 2026"
    match = MONTH_DAY_RE.search(text)
    if match:
        month = MONTH_NUMBERS.get(match.group(1).lower()[:3])
        found = _safe_date(_expand_year(match.group(3), reference.year),
                           month, int(match.group(2)))
        if found:
            return found

    # (d) 26/08/2026 - day first (Indian format)
    match = NUMERIC_DATE_RE.search(text)
    if match:
        first, second = int(match.group(1)), int(match.group(2))
        year = _expand_year(match.group(3), reference.year)

        found = _safe_date(year, second, first)          # dd/mm
        if found is None:
            found = _safe_date(year, first, second)      # fall back to mm/dd
        if found:
            return found

    return None


def find_date_spans(text):
    """
    Return the (start, end) positions of anything that looks like a date.

    regex_utils uses this to blank out dates *before* it hunts for money,
    so that "26/08/2026" is never mistaken for an expense of 26 rupees.
    """
    spans = []
    for pattern in (ISO_DATE_RE, DAY_MONTH_RE, MONTH_DAY_RE, NUMERIC_DATE_RE):
        for match in pattern.finditer(text or ""):
            spans.append((match.start(), match.end()))
    return spans


def extract_date(text, reference=None):
    """
    The one function the rest of the project calls.

    Order of preference:
        relative word  ->  printed date  ->  today
    """
    if reference is None:
        reference = today()

    relative = parse_relative_date(text, reference)
    if relative is not None:
        return relative

    explicit = parse_explicit_date(text, reference)
    if explicit is not None:
        return explicit

    return reference


# ==========================================================================
#  3. Month helpers used by the reports
# ==========================================================================

def month_bounds(year, month):
    """First and last day of a month, e.g. (2026-08-01, 2026-08-31)."""
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last_day)


def current_month_bounds(reference=None):
    reference = reference or today()
    return month_bounds(reference.year, reference.month)


def previous_month(year, month):
    """(2026, 8) -> (2026, 7);  (2026, 1) -> (2025, 12)"""
    if month == 1:
        return year - 1, 12
    return year, month - 1


def shift_month(year, month, delta):
    """Move `delta` months forward (positive) or backward (negative)."""
    index = year * 12 + (month - 1) + delta
    return index // 12, index % 12 + 1


def month_key(value):
    """A date -> '2026-08'. Handy as a dictionary key or a group-by key."""
    if isinstance(value, datetime):
        value = value.date()
    return "{:04d}-{:02d}".format(value.year, value.month)


def month_name(year, month):
    """(2026, 8) -> 'August'"""
    return calendar.month_name[month]


def month_label(year, month):
    """(2026, 8) -> 'August 2026'"""
    return "{} {}".format(calendar.month_name[month], year)


def parse_month_reference(text, reference=None):
    """
    Work out which month the user is asking about.

        "how much did I spend this month"   -> current month
        "show my august expenses"           -> August of this year
        "last month"                        -> previous month

    Returns (year, month). Defaults to the current month.
    """
    reference = reference or today()
    lowered = (text or "").lower()

    if "last month" in lowered or "previous month" in lowered:
        return previous_month(reference.year, reference.month)
    if "this month" in lowered or "current month" in lowered:
        return reference.year, reference.month

    for name, number in MONTH_NUMBERS.items():
        if len(name) < 3:
            continue
        if re.search(r"\b" + name + r"\b", lowered):
            year = reference.year
            # "show my december expenses" asked in August almost certainly
            # means last December, not a month that has not happened yet.
            if number > reference.month:
                year -= 1
            year_match = re.search(r"\b(20\d{2})\b", lowered)
            if year_match:
                year = int(year_match.group(1))
            return year, number

    return reference.year, reference.month


def days_elapsed_in_month(year, month, reference=None):
    """
    How many days of that month have already happened.
    For a month in the past this is the full length of the month;
    for the current month it is today's day number.
    """
    reference = reference or today()
    if (year, month) == (reference.year, reference.month):
        return reference.day
    return calendar.monthrange(year, month)[1]


def format_date(value):
    """A date -> '26 Aug 2026' (what the bot shows on WhatsApp)."""
    if value is None:
        return ""
    if isinstance(value, str):
        try:
            value = datetime.strptime(value[:10], "%Y-%m-%d").date()
        except ValueError:
            return value
    if isinstance(value, datetime):
        value = value.date()
    return value.strftime("%d %b %Y")


def friendly_date(value, reference=None):
    """Like format_date but says 'Today' / 'Yesterday' when it can."""
    reference = reference or today()
    if isinstance(value, datetime):
        value = value.date()
    if value == reference:
        return "Today"
    if value == reference - timedelta(days=1):
        return "Yesterday"
    return format_date(value)
