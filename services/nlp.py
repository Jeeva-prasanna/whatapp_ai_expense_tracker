"""
services/nlp.py
===============
The "language understanding" layer. It answers two questions:

1.  Is this message an EXPENSE or a QUESTION?
        "Spent 450 on dinner"          -> expense
        "How much did I spend on food" -> question (intent CATEGORY_SUMMARY)

2.  If it is an expense, what are the four facts inside it?
        amount, description, date, and the text we hand to the ML model.

Tools used (and nothing heavier):
    * NLTK  - tokenisation, stopword removal, lowercasing
    * regex - amounts and dates (see utils/regex_utils.py)
    * plain Python dictionaries - keyword based intent detection

There is deliberately NO large language model here. Every decision this
file makes can be traced to a keyword or a regular expression you can
point at on a slide.
"""

import re

import config
from utils import date_utils, regex_utils

# ==========================================================================
#  1. NLTK setup with a safety net
# ==========================================================================
#  NLTK needs two small data packs ('punkt' for the tokeniser, 'stopwords'
#  for the stopword list). We try to load them; if the machine has no
#  internet we fall back to a simple regex tokeniser and a built-in list,
#  so the bot keeps working instead of crashing.
# --------------------------------------------------------------------------

_NLTK_READY = False

FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "you", "your", "he", "him",
    "his", "she", "her", "it", "its", "they", "them", "their", "this",
    "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "a", "an",
    "the", "and", "but", "if", "or", "as", "of", "at", "by", "for", "with",
    "about", "into", "through", "to", "from", "in", "out", "on", "off",
    "then", "so", "than", "too", "very", "just", "now", "s", "t",
}


def _load_nltk():
    """Download the two data packs once, quietly."""
    global _NLTK_READY
    if _NLTK_READY:
        return True
    try:
        import nltk
        for pack, path in (("punkt", "tokenizers/punkt"),
                           ("punkt_tab", "tokenizers/punkt_tab"),
                           ("stopwords", "corpora/stopwords")):
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(pack, quiet=True)
        _NLTK_READY = True
    except Exception:                                   # no internet, etc.
        _NLTK_READY = False
    return _NLTK_READY


def get_stopwords():
    """English stopwords from NLTK, or our own list if NLTK is unavailable."""
    if _load_nltk():
        try:
            from nltk.corpus import stopwords
            return set(stopwords.words("english"))
        except Exception:
            pass
    return set(FALLBACK_STOPWORDS)


def tokenize(text):
    """Split a sentence into words using NLTK's word_tokenize."""
    text = (text or "").lower()
    if _load_nltk():
        try:
            from nltk.tokenize import word_tokenize
            return word_tokenize(text)
        except Exception:
            pass
    return re.findall(r"[a-z0-9']+", text)


# Words that carry no meaning for CATEGORY prediction. Removing them makes
# the TF-IDF vocabulary smaller and the model sharper.
EXPENSE_NOISE_WORDS = {
    "spent", "spend", "spending", "paid", "pay", "payment", "bought", "buy",
    "purchase", "purchased", "cost", "costs", "rs", "rupees", "rupee", "inr",
    "amount", "expense", "expenses", "today", "yesterday", "tomorrow",
    "morning", "evening", "night", "add", "record", "note", "please",
}


def preprocess(text, keep_noise=False):
    """
    Turn a raw sentence into the clean text the ML model is trained on.

        "Spent Rs 450 on dinner yesterday"  ->  "dinner"

    Steps: lowercase -> drop money -> tokenise (NLTK) -> drop punctuation,
    numbers, stopwords and expense filler -> join back together.

    train_model.py imports THIS function, so the training data and the
    live messages go through exactly the same cleaning. If they did not,
    the model would see different-looking text at prediction time and its
    accuracy would silently collapse.
    """
    if not text:
        return ""

    without_money = regex_utils.strip_amounts(str(text).lower())
    without_dates = RELATIVE_DATE_WORDS_RE.sub(" ", without_money)
    tokens = tokenize(without_dates)

    stop = get_stopwords()
    if not keep_noise:
        stop = stop | EXPENSE_NOISE_WORDS

    kept = []
    for token in tokens:
        token = token.strip(".,!?;:'\"()[]{}-/")
        if len(token) < 2:
            continue
        if not any(character.isalpha() for character in token):
            continue
        if token in stop:
            continue
        kept.append(token)

    return " ".join(kept)


# ==========================================================================
#  2. Pulling the description out of a message
# ==========================================================================

DESCRIPTION_FILLER = {
    "i", "we", "my", "me", "a", "an", "the", "of", "on", "for", "to", "in",
    "at", "from", "with", "by",
    "spent", "spend", "paid", "pay", "bought", "buy", "purchase",
    "purchased", "cost", "costs", "was", "is", "were", "and", "add",
    "record", "note", "please", "just", "today", "yesterday", "some",
    "got", "get", "did", "expense", "rs", "rupees", "inr",
}

RELATIVE_DATE_WORDS_RE = re.compile(
    r"\b(?:day before yesterday|yesterday|today|tomorrow|tonight|last night|"
    r"just now|\d{1,3}\s*days?\s*(?:ago|back)|"
    r"(?:last|this|on|past)\s+(?:mon|tues?|wed(?:nes)?|thur?s?|fri|sat(?:ur)?|sun)"
    r"(?:day)?)\b",
    re.IGNORECASE,
)


def extract_description(text):
    """
    A short human label for the expense.

        "Spent Rs 450 on dinner yesterday"  ->  "Dinner"
        "Paid Rs 800 electricity bill"      ->  "Electricity Bill"
        "Bought groceries for Rs 1200"      ->  "Groceries"
    """
    if not text:
        return "Expense"

    working = regex_utils.strip_amounts(text)
    working = RELATIVE_DATE_WORDS_RE.sub(" ", working)

    # Blank out printed dates such as 26/08/2026.
    characters = list(working)
    for start, end in date_utils.find_date_spans(working):
        for index in range(start, min(end, len(characters))):
            characters[index] = " "
    working = "".join(characters)

    working = re.sub(r"[^\w\s&'-]", " ", working)
    words = [word for word in working.split() if word]

    # Trim filler words from the FRONT and the BACK only. Words in the
    # middle are kept, so "milk and bread" survives intact.
    while words and words[0].lower() in DESCRIPTION_FILLER:
        words.pop(0)
    while words and words[-1].lower() in DESCRIPTION_FILLER:
        words.pop()

    if not words:
        return "Expense"

    description = " ".join(words[:8])
    return description.title() if description.islower() else description


# ==========================================================================
#  3. Reading an expense out of a text message
# ==========================================================================

def parse_expense_message(text, reference_date=None):
    """
    Turn "Spent Rs 450 on dinner yesterday" into a dictionary.

    Returns either
        {"ok": True, "amount": ..., "description": ..., "date": ...,
         "clean_text": ..., "currency": ...}
    or
        {"ok": False, "reason": "no_amount" / "invalid_amount"}
    """
    amount = regex_utils.extract_amount(text)

    if amount is None:
        return {"ok": False, "reason": "no_amount"}
    if amount <= 0 or amount > config.MAX_EXPENSE_AMOUNT:
        return {"ok": False, "reason": "invalid_amount", "amount": amount}

    return {
        "ok": True,
        "amount": round(float(amount), 2),
        "currency": regex_utils.detect_currency(text),
        "description": extract_description(text),
        "date": date_utils.extract_date(text, reference_date),
        "clean_text": preprocess(text),
        "raw_text": text,
    }


# ==========================================================================
#  4. Intent detection for questions  (specification section 15)
# ==========================================================================
#  A dictionary of category -> the words people use for it. This is how
#  "how much did I spend on petrol" becomes CATEGORY_SUMMARY/Transportation
#  without any machine learning at all.
# --------------------------------------------------------------------------

CATEGORY_KEYWORDS = {
    "Food": ["food", "restaurant", "restaurants", "dining", "dinner", "lunch",
             "breakfast", "snack", "snacks", "cafe", "coffee", "eating out",
             "zomato", "swiggy", "hotel food", "canteen"],
    "Groceries": ["grocery", "groceries", "supermarket", "kirana",
                  "vegetables", "provisions", "ration", "milk", "curd",
                  "bread", "eggs", "atta", "dal", "pulses", "fruits",
                  "cooking oil"],
    "Transportation": ["transport", "transportation", "petrol", "diesel",
                       "fuel", "uber", "ola", "cab", "cabs", "auto", "bus",
                       "metro", "taxi", "commute", "parking"],
    "Shopping": ["shopping", "clothes", "clothing", "shoes", "apparel",
                 "amazon", "flipkart", "myntra", "electronics", "gadgets"],
    "Entertainment": ["entertainment", "movie", "movies", "cinema", "netflix",
                      "spotify", "games", "gaming", "concert", "outing"],
    "Healthcare": ["health", "healthcare", "medical", "medicine", "medicines",
                   "doctor", "hospital", "pharmacy", "chemist", "clinic"],
    "Education": ["education", "tuition", "course", "courses", "college",
                  "school", "exam", "stationery", "textbook", "textbooks"],
    "Bills": ["bill", "bills", "electricity", "recharge", "internet",
              "broadband", "water bill", "gas bill", "rent", "utilities",
              "dth", "mobile bill", "postpaid"],
    "Travel": ["travel", "trip", "trips", "flight", "flights", "train",
               "vacation", "holiday", "hotel stay", "tourism"],
    "Personal Care": ["personal care", "salon", "haircut", "grooming",
                      "shampoo", "cosmetics", "skincare", "spa", "toiletries"],
}

QUESTION_MARKERS = (
    "how much", "how many", "what", "where", "which", "show", "list",
    "tell me", "give me", "total", "summary", "report", "did i", "do i",
    "have i", "my spending", "am i",
)

GREETING_WORDS = ("hi", "hii", "hello", "hey", "hlo", "start", "good morning",
                  "good evening", "good afternoon", "namaste")

YES_WORDS = ("yes", "y", "yeah", "yep", "yup", "ok", "okay", "sure",
             "add it", "add again", "confirm", "haan", "ha")
NO_WORDS = ("no", "n", "nope", "nah", "cancel", "don't", "dont", "skip",
            "nahi")

SET_BUDGET_RE = re.compile(
    r"\b(?:my\s+)?(?:monthly\s+)?budget\s*(?:is|of|=|:|to|for this month is)?\s*"
    r"(?:₹|rs\.?|inr)?\s*\d",
    re.IGNORECASE,
)

MERCHANT_RE = re.compile(
    r"\b(?:at|from)\s+([A-Za-z0-9&'.\- ]{2,40}?)"
    r"(?:\s+(?:this|last|in|during|on)\b.*)?[?.!]*$",
    re.IGNORECASE,
)


def _is_question(text):
    lowered = text.lower().strip()
    return lowered.endswith("?") or lowered.startswith(QUESTION_MARKERS) \
        or any(marker in lowered for marker in
               ("how much", "how many", "where did", "what was", "show me"))


def find_category_keyword(text):
    """Which of the 11 categories is this sentence talking about?"""
    lowered = " " + text.lower() + " "
    best_category, best_length = None, 0
    for category, keywords in CATEGORY_KEYWORDS.items():
        for keyword in keywords:
            if re.search(r"\b" + re.escape(keyword) + r"s?\b", lowered):
                if len(keyword) > best_length:
                    best_category, best_length = category, len(keyword)
    return best_category


def _is_only_category_word(phrase):
    """True if the phrase is nothing but a category keyword ('restaurants')."""
    cleaned = re.sub(r"[^a-z ]", "", (phrase or "").lower()).strip()
    if not cleaned:
        return True
    for keywords in CATEGORY_KEYWORDS.values():
        for keyword in keywords:
            if cleaned in (keyword, keyword + "s"):
                return True
    return False


def detect_intent(text):
    """
    Decide what the user wants. Returns a dictionary that always has an
    "intent" key, plus extra details when relevant.

    The order of the checks matters. The most specific patterns are tested
    first so that, for example, "my budget is 25000" is understood as
    SET_BUDGET and not as an expense of 25000 rupees.
    """
    raw = (text or "").strip()
    lowered = raw.lower()
    stripped = lowered.strip(" .!?")

    if not raw:
        return {"intent": "UNKNOWN"}

    # -- yes / no (answers to the duplicate question) ----------------------
    if stripped in YES_WORDS:
        return {"intent": "CONFIRM_YES"}
    if stripped in NO_WORDS:
        return {"intent": "CONFIRM_NO"}

    # -- greeting / help ---------------------------------------------------
    if stripped in GREETING_WORDS:
        return {"intent": "GREETING"}
    if stripped in ("help", "menu", "commands", "?", "options", "how to use"):
        return {"intent": "HELP"}

    # -- budget ------------------------------------------------------------
    if SET_BUDGET_RE.search(lowered) or lowered.startswith("set budget"):
        amount = regex_utils.extract_amount(raw)
        if amount:
            return {"intent": "SET_BUDGET", "amount": float(amount)}

    if any(phrase in lowered for phrase in
           ("money do i have left", "how much left", "how much is left",
            "budget left", "remaining budget", "budget status",
            "left in my budget", "budget remaining", "how much can i spend")):
        return {"intent": "BUDGET_STATUS"}

    # -- forecast ----------------------------------------------------------
    if any(word in lowered for word in
           ("predict", "prediction", "forecast", "estimate", "next month",
            "will i spend", "expected spending")):
        return {"intent": "PREDICTION"}

    # -- insights ----------------------------------------------------------
    if any(word in lowered for word in
           ("insight", "insights", "advice", "tips", "analyse", "analyze",
            "analysis", "how am i doing", "spending habits")):
        return {"intent": "INSIGHTS"}

    # -- undo --------------------------------------------------------------
    if any(phrase in lowered for phrase in
           ("delete last", "remove last", "undo", "delete the last",
            "cancel last")):
        return {"intent": "DELETE_LAST"}

    # -- biggest single expense -------------------------------------------
    if any(phrase in lowered for phrase in
           ("biggest expense", "largest expense", "highest expense",
            "most expensive", "biggest single", "highest single",
            "biggest purchase", "largest transaction")):
        return {"intent": "BIGGEST_EXPENSE",
                "month": date_utils.parse_month_reference(lowered)}

    # -- which category is the biggest -------------------------------------
    if any(phrase in lowered for phrase in
           ("where did i spend the most", "where do i spend the most",
            "highest category", "top category", "highest spending category",
            "most spent on", "where does my money go", "where is my money",
            "biggest category", "spend the most on")):
        return {"intent": "TOP_CATEGORY",
                "month": date_utils.parse_month_reference(lowered)}

    is_question = _is_question(lowered)
    category = find_category_keyword(lowered)

    # -- a particular shop --------------------------------------------------
    if is_question and re.search(r"\b(?:at|from)\s+\w", lowered):
        match = MERCHANT_RE.search(raw)
        if match:
            merchant = match.group(1).strip(" .?!")
            # "spend at restaurants" is a CATEGORY question, not a shop.
            # But "at ABC Supermarket" is a real shop even though the word
            # "supermarket" is a Groceries keyword - so we only reject the
            # match when the whole phrase IS the category word.
            if merchant and not _is_only_category_word(merchant):
                return {"intent": "MERCHANT_SUMMARY", "merchant": merchant,
                        "month": date_utils.parse_month_reference(lowered)}

    # -- a particular category ---------------------------------------------
    if is_question and category:
        return {"intent": "CATEGORY_SUMMARY", "category": category,
                "month": date_utils.parse_month_reference(lowered)}

    # -- recent transactions (checked before the report, because
    #    "show recent expenses" also contains the word "expenses") ---------
    if any(phrase in lowered for phrase in
           ("recent", "last expenses", "last few", "history",
            "show transactions", "list expenses", "latest expenses")):
        return {"intent": "RECENT"}

    # -- full monthly report -----------------------------------------------
    if any(word in lowered for word in ("report", "summary", "summarise",
                                        "summarize", "breakdown")) or \
            (is_question and "expenses" in lowered):
        return {"intent": "MONTH_REPORT",
                "month": date_utils.parse_month_reference(lowered)}

    # -- plain "how much did I spend" --------------------------------------
    if is_question and any(word in lowered for word in
                           ("spend", "spent", "spending", "total", "expense")):
        return {"intent": "MONTH_TOTAL",
                "month": date_utils.parse_month_reference(lowered)}

    # -- otherwise: does it contain money? Then it is a new expense. -------
    if regex_utils.extract_amount(raw) is not None:
        return {"intent": "ADD_EXPENSE"}

    # -- it LOOKS like an expense but has no number in it ------------------
    #    ("I went out for dinner", "paid the electricity bill")
    #    Telling the user the amount is missing is far more useful than
    #    printing the whole help menu at them.
    looks_like_spending = re.search(
        r"\b(spent|spend|paid|pay|bought|buy|purchased|purchase|cost|"
        r"costs|bill for|ordered)\b", lowered)
    if looks_like_spending or category:
        return {"intent": "EXPENSE_NO_AMOUNT"}

    return {"intent": "UNKNOWN"}
