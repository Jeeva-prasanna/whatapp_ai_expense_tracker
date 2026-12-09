"""
services/classifier.py
======================
Uses the trained model to answer one question:

    "pizza for dinner"  ->  which of the 11 categories is this?

There are three layers, in order of trust:

    1. The ML model (TF-IDF + Logistic Regression) - if it is confident.
    2. The keyword dictionary in services/nlp.py - if the model is not.
    3. "Other" - if neither has any idea.

Layer 2 is what makes the system reliable in a demo. A small model
trained on ~600 phrases will meet words it has never seen; rather than
guessing wildly it hands the decision to a dictionary a human wrote.
Every prediction records WHICH layer produced it, so you can always
explain a category on screen.
"""

import os

import joblib

import config
from services import nlp

# --------------------------------------------------------------------------
#  The model is loaded once and kept in memory. Loading a joblib file on
#  every WhatsApp message would add ~200 ms of pointless work.
# --------------------------------------------------------------------------
_BUNDLE = None
_LOAD_ATTEMPTED = False


def load_model(force_reload=False):
    """Load ml/expense_classifier.pkl. Returns None if it does not exist."""
    global _BUNDLE, _LOAD_ATTEMPTED

    if force_reload:
        _BUNDLE, _LOAD_ATTEMPTED = None, False

    if _LOAD_ATTEMPTED:
        return _BUNDLE

    _LOAD_ATTEMPTED = True

    if not os.path.exists(config.MODEL_PATH):
        print("[classifier] Model not found at {}".format(config.MODEL_PATH))
        print("[classifier] Run:  python ml/train_model.py")
        print("[classifier] Until then, categories come from keywords only.")
        return None

    try:
        loaded = joblib.load(config.MODEL_PATH)
    except Exception as error:
        print("[classifier] Could not load the model:", error)
        return None

    # train_model.py saves a dictionary, but accept a bare pipeline too.
    if isinstance(loaded, dict):
        _BUNDLE = loaded
    else:
        _BUNDLE = {"pipeline": loaded, "categories": config.CATEGORIES,
                   "metrics": {}, "trained_at": None}

    return _BUNDLE


def is_model_available():
    return load_model() is not None


def get_metrics():
    """The accuracy numbers recorded at training time (for /health)."""
    bundle = load_model()
    if not bundle:
        return {}
    return {"trained_at": bundle.get("trained_at"), **bundle.get("metrics", {})}


# ==========================================================================
#  1. Raw model prediction
# ==========================================================================

def predict_with_model(text):
    """
    Returns (category, confidence) straight from Logistic Regression,
    or (None, 0.0) when there is no model or no usable text.

    `confidence` is the probability the model assigns to its own answer:
    1.0 means certain, 1/11 = 0.09 means "no idea, all categories equal".
    """
    bundle = load_model()
    if not bundle:
        return None, 0.0

    clean = nlp.preprocess(text)
    if not clean.strip():
        return None, 0.0

    pipeline = bundle["pipeline"]
    try:
        probabilities = pipeline.predict_proba([clean])[0]
    except Exception as error:
        print("[classifier] prediction failed:", error)
        return None, 0.0

    classes = pipeline.named_steps["model"].classes_
    best_index = int(probabilities.argmax())
    return str(classes[best_index]), float(probabilities[best_index])


def top_predictions(text, count=3):
    """The model's `count` best guesses - useful for demos and debugging."""
    bundle = load_model()
    if not bundle:
        return []

    clean = nlp.preprocess(text)
    if not clean.strip():
        return []

    pipeline = bundle["pipeline"]
    probabilities = pipeline.predict_proba([clean])[0]
    classes = pipeline.named_steps["model"].classes_
    order = probabilities.argsort()[::-1][:count]
    return [(str(classes[index]), round(float(probabilities[index]), 4))
            for index in order]


# ==========================================================================
#  2. The function the rest of the project calls
# ==========================================================================

def classify_expense(text, threshold=None):
    """
    Decide the category of a whole expense.

    Returns:
        {"category": "Food", "confidence": 0.87, "source": "model"}

    `source` is one of:
        "model"   - Logistic Regression was confident enough
        "keyword" - the model was unsure, a keyword decided it
        "default" - nobody knew, so "Other"
    """
    if threshold is None:
        threshold = config.CLASSIFIER_CONFIDENCE_THRESHOLD

    category, confidence = predict_with_model(text)

    if category and confidence >= threshold:
        return {"category": category, "confidence": round(confidence, 4),
                "source": "model"}

    keyword_category = nlp.find_category_keyword(text or "")
    if keyword_category:
        return {"category": keyword_category, "confidence": round(confidence, 4),
                "source": "keyword"}

    if category:
        # The model's guess was weak, but a weak guess still beats nothing.
        return {"category": category, "confidence": round(confidence, 4),
                "source": "model_low"}

    return {"category": config.DEFAULT_CATEGORY, "confidence": 0.0,
            "source": "default"}


# ==========================================================================
#  3. Item-level classification  (specification section 8)
# ==========================================================================

def classify_item(item_name, fallback_category=None, threshold=None):
    """
    Categorise a single line of a receipt.

    The bar is set higher than for a full message (see
    ITEM_CONFIDENCE_THRESHOLD) because item names are short and often
    mangled by OCR - "TOOTHPST 100G" is not much to go on. If we cannot
    beat that bar we use the category of the receipt as a whole, exactly
    as the specification asks.
    """
    if threshold is None:
        threshold = config.ITEM_CONFIDENCE_THRESHOLD

    category, confidence = predict_with_model(item_name)

    if category and confidence >= threshold:
        return {"category": category, "confidence": round(confidence, 4),
                "source": "model"}

    keyword_category = nlp.find_category_keyword(item_name or "")
    if keyword_category:
        return {"category": keyword_category, "confidence": round(confidence, 4),
                "source": "keyword"}

    if fallback_category:
        return {"category": fallback_category, "confidence": round(confidence, 4),
                "source": "receipt_fallback"}

    if category:
        return {"category": category, "confidence": round(confidence, 4),
                "source": "model_low"}

    return {"category": config.DEFAULT_CATEGORY, "confidence": 0.0,
            "source": "default"}


def classify_items(items, fallback_category=None):
    """
    Categorise every line of a receipt, in TWO passes.

    Pass 1 - classify each item on its own, with no fallback allowed.
    Pass 2 - work out what the receipt is mostly about (by rupee value of
             the items we WERE sure about), then give that category to
             the leftovers.

    Two passes instead of one because the obvious single-pass version has
    a nasty failure: a bill of Rice + Milk + Shampoo + Toothpaste reads,
    as one blob of text, like Personal Care - so "Milk" would inherit
    "Personal Care". Deciding the receipt's identity from the confident
    items only (Rice 650 Groceries beats Shampoo 180 Personal Care) fixes
    it, and it is the rule the specification asks for: item level first,
    receipt level as the fallback.
    """
    items = items or []
    if not items:
        return []

    # ---- pass 1 : each item alone -------------------------------------
    first_pass = [classify_item(item.get("item_name", ""), None)
                  for item in items]

    # ---- decide the receipt's own category -----------------------------
    confident_totals = {}
    for item, result in zip(items, first_pass):
        if result["source"] in ("model", "keyword"):
            category = result["category"]
            confident_totals[category] = (
                confident_totals.get(category, 0.0)
                + float(item.get("amount", 0.0))
            )

    if confident_totals:
        receipt_category = max(confident_totals, key=confident_totals.get)
    else:
        receipt_category = fallback_category or config.DEFAULT_CATEGORY

    # ---- pass 2 : fill in the uncertain ones ---------------------------
    classified = []
    for item, result in zip(items, first_pass):
        enriched = dict(item)
        if result["source"] in ("model_low", "default"):
            enriched["category"] = receipt_category
            enriched["category_source"] = "receipt_fallback"
        else:
            enriched["category"] = result["category"]
            enriched["category_source"] = result["source"]
        enriched["category_confidence"] = result["confidence"]
        classified.append(enriched)

    return classified


def totals_by_category(items):
    """
    Add the item amounts up per category.

        Rice 650 + Milk 70   -> Groceries 720
        Shampoo 180 + Paste 100 -> Personal Care 280

    Returns a dictionary sorted from the biggest spend to the smallest.
    """
    totals = {}
    for item in items or []:
        category = item.get("category", config.DEFAULT_CATEGORY)
        totals[category] = round(
            totals.get(category, 0.0) + float(item.get("amount", 0.0)), 2
        )
    return dict(sorted(totals.items(), key=lambda pair: pair[1], reverse=True))


def dominant_category(items, fallback=None):
    """
    Which category does most of the money on this receipt belong to?
    That becomes the category of the expense row itself.
    """
    totals = totals_by_category(items)
    if not totals:
        return fallback or config.DEFAULT_CATEGORY
    return next(iter(totals))


# ==========================================================================
#  4. Command line demo:  python -m services.classifier "pizza for dinner"
# ==========================================================================

if __name__ == "__main__":
    import sys

    samples = sys.argv[1:] or [
        "pizza for dinner", "restaurant lunch", "bought vegetables",
        "milk and rice", "petrol for bike", "uber ride",
        "bought new shoes", "amazon headphones", "paracetamol tablets",
        "electricity bill",
    ]

    metrics = get_metrics()
    if metrics:
        print("Model trained at {} | test accuracy {} | holdout accuracy {}"
              .format(metrics.get("trained_at"),
                      metrics.get("test_accuracy"),
                      metrics.get("holdout_accuracy")))
    print("-" * 72)

    for sample in samples:
        result = classify_expense(sample)
        print("{:<32} -> {:<15} {:.3f}  ({})".format(
            sample[:32], result["category"], result["confidence"],
            result["source"]))
        print("{:<32}    top 3: {}".format("", top_predictions(sample)))
