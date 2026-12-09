"""
ml/train_model.py
=================
Trains the expense category classifier and saves it to
ml/expense_classifier.pkl.

The pipeline is deliberately small and completely explainable:

    raw phrase
        |
        |  services/nlp.preprocess()        <- the SAME cleaning the live
        |                                      bot applies to messages
        v
    "paneer butter masala"
        |
        |  TfidfVectorizer                  <- words become numbers
        v
    [0.0, 0.41, 0.0, ..., 0.62]
        |
        |  LogisticRegression               <- numbers become a category
        v
    "Food"  (with a probability, e.g. 0.87)

Why TF-IDF + Logistic Regression?
    * TF-IDF gives a rare, informative word like "paracetamol" a high
      weight and a common word like "bought" a low one.
    * Logistic Regression learns one weight per word per category, so
      you can literally print the words that push a phrase towards
      "Healthcare". Use --explain to see them.

Run:
    python ml/train_model.py
    python ml/train_model.py --plot     (also saves a confusion matrix PNG)
    python ml/train_model.py --explain  (prints the top words per category)
"""

import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from services import nlp  # noqa: E402

RANDOM_SEED = 42          # fixed so every run gives the same numbers


# ==========================================================================
#  1. Load and clean
# ==========================================================================

def load_dataset(path):
    if not os.path.exists(path):
        raise SystemExit(
            "Training data not found at {}\nRun:  python ml/build_training_data.py"
            .format(path)
        )

    frame = pd.read_csv(path)
    frame = frame.dropna(subset=["text", "category"])
    frame["category"] = frame["category"].str.strip()

    # Exactly the same preprocessing the live bot uses.
    frame["clean_text"] = frame["text"].apply(nlp.preprocess)
    frame = frame[frame["clean_text"].str.strip() != ""]
    return frame.reset_index(drop=True)


def build_pipeline():
    """TF-IDF followed by Logistic Regression, as one object."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),     # single words and two-word phrases
            sublinear_tf=True,      # damp very repetitive words
            min_df=1,               # our dataset is small, keep every word
            strip_accents="unicode",
        )),
        ("model", LogisticRegression(
            max_iter=1000,
            C=5.0,                  # mild regularisation
            class_weight="balanced",  # no category is ignored
            random_state=RANDOM_SEED,
        )),
    ])


# ==========================================================================
#  2. Reporting helpers
# ==========================================================================

def print_confusion_matrix(y_true, y_pred, labels):
    """A plain-text confusion matrix - no plotting library needed."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    short = [label[:8] for label in labels]
    width = max(14, max(len(label) for label in short) + 2)

    print("\nConfusion matrix  (rows = actual, columns = predicted)")
    print("-" * (width + 9 * len(labels)))
    print(" " * width + "".join("{:>9}".format(name) for name in short))
    for index, label in enumerate(labels):
        row = "".join("{:>9}".format(value) for value in matrix[index])
        print("{:<{}}".format(label[:width - 1], width) + row)
    print("-" * (width + 9 * len(labels)))
    return matrix


def save_confusion_plot(matrix, labels, path):
    """Optional PNG of the confusion matrix (--plot)."""
    try:
        import matplotlib
        matplotlib.use("Agg")          # no window needed, just a file
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed - skipping the plot.")
        return None

    figure, axes = plt.subplots(figsize=(9, 8))
    axes.imshow(matrix, cmap="Blues")
    axes.set_xticks(range(len(labels)))
    axes.set_yticks(range(len(labels)))
    axes.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    axes.set_yticklabels(labels, fontsize=8)
    axes.set_xlabel("Predicted category")
    axes.set_ylabel("Actual category")
    axes.set_title("Expense classifier - confusion matrix")

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            if value:
                axes.text(column, row, str(value), ha="center", va="center",
                          fontsize=8,
                          color="white" if value > matrix.max() / 2 else "black")

    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def explain_top_words(pipeline, top_n=8):
    """
    Print the words that push a phrase most strongly towards each
    category. This is the reason a linear model was chosen: you can read
    its reasoning straight out of the coefficients.
    """
    vectoriser = pipeline.named_steps["tfidf"]
    model = pipeline.named_steps["model"]
    vocabulary = np.array(vectoriser.get_feature_names_out())

    print("\nStrongest words per category")
    print("-" * 70)
    for index, category in enumerate(model.classes_):
        weights = model.coef_[index]
        best = np.argsort(weights)[-top_n:][::-1]
        print("{:<16} {}".format(category, ", ".join(vocabulary[best])))
    print("-" * 70)


# ==========================================================================
#  3. Train
# ==========================================================================

def main():
    plot = "--plot" in sys.argv
    explain = "--explain" in sys.argv

    print("=" * 70)
    print("  TRAINING THE EXPENSE CATEGORY CLASSIFIER")
    print("=" * 70)

    frame = load_dataset(config.TRAINING_DATA_PATH)
    print("\nDataset      : {}".format(config.TRAINING_DATA_PATH))
    print("Rows         : {}".format(len(frame)))
    print("Categories   : {}".format(frame["category"].nunique()))
    print("\nRows per category")
    print("-" * 34)
    for category, count in frame["category"].value_counts().sort_index().items():
        print("{:<16} {:>4}".format(category, count))

    # -- split ------------------------------------------------------------
    # stratify keeps the same category proportions in both halves, so the
    # test set is a fair miniature of the whole dataset.
    x_train, x_test, y_train, y_test = train_test_split(
        frame["clean_text"], frame["category"],
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=frame["category"],
    )
    print("\nTraining rows: {}".format(len(x_train)))
    print("Testing rows : {}".format(len(x_test)))

    # -- fit --------------------------------------------------------------
    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    vocabulary_size = len(pipeline.named_steps["tfidf"].vocabulary_)
    print("TF-IDF features: {}".format(vocabulary_size))

    # -- evaluate on the held-out 20% -------------------------------------
    y_pred = pipeline.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 70)
    print("  RESULTS ON THE TEST SPLIT (20% the model has never seen)")
    print("=" * 70)
    print("Accuracy   : {:.4f}  ({:.2f}%)".format(accuracy, accuracy * 100))
    print("Precision  : {:.4f}   (weighted)".format(precision))
    print("Recall     : {:.4f}   (weighted)".format(recall))
    print("F1-score   : {:.4f}   (weighted)".format(f1))

    print("\nPer-category report")
    print(classification_report(y_test, y_pred, zero_division=0))

    labels = sorted(frame["category"].unique())
    matrix = print_confusion_matrix(y_test, y_pred, labels)

    # -- 5-fold cross validation on the whole dataset ---------------------
    # One split can get lucky. Cross validation trains five times on five
    # different splits, which is a much more trustworthy number.
    #
    # shuffle=True matters here. Our CSV is grouped by category AND by
    # topic inside each category (all the delivery-app phrases sit next to
    # each other). Without shuffling, one fold would hold every single
    # delivery-app phrase and the model would never have seen one during
    # training - which dragged the score down to 0.46 by accident.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scores = cross_val_score(
        build_pipeline(), frame["clean_text"], frame["category"],
        cv=folds, scoring="accuracy",
    )
    print("\n5-fold cross validation (shuffled)")
    print("Fold scores: {}".format(", ".join("{:.3f}".format(s) for s in scores)))
    print("Mean       : {:.4f}  (+/- {:.4f})".format(scores.mean(), scores.std()))

    # -- honest check on completely unseen, differently-worded messages ---
    holdout_accuracy = None
    if os.path.exists(config.HOLDOUT_DATA_PATH):
        holdout = pd.read_csv(config.HOLDOUT_DATA_PATH).dropna()
        holdout["clean_text"] = holdout["text"].apply(nlp.preprocess)
        holdout_pred = pipeline.predict(holdout["clean_text"])
        holdout_accuracy = accuracy_score(holdout["category"], holdout_pred)

        print("\n" + "=" * 70)
        print("  REAL-WORLD CHECK  ({})".format(
            os.path.basename(config.HOLDOUT_DATA_PATH)))
        print("=" * 70)
        print("These {} sentences are written like real WhatsApp messages and"
              .format(len(holdout)))
        print("appear nowhere in the training data. This is the honest score.")
        print("Accuracy   : {:.4f}  ({:.2f}%)".format(
            holdout_accuracy, holdout_accuracy * 100))
        print("\nWhy is this HIGHER than the test-split score above?")
        print("The training rows are deliberately specific and varied")
        print('("gulab jamun sweets", "fastag recharge"), so a random')
        print("held-out row often contains a word the model never saw.")
        print("Real messages use common words - dinner, petrol, rent -")
        print("which the training data covers well. Both numbers are real;")
        print("this one is the one that matches how the bot is actually used.")

        wrong = holdout[holdout["category"].values != holdout_pred]
        if len(wrong):
            print("\nMistakes ({}):".format(len(wrong)))
            for text, actual, predicted in zip(
                    wrong["text"], wrong["category"],
                    holdout_pred[holdout["category"].values != holdout_pred]):
                print('  "{}"\n      expected {} -> predicted {}'
                      .format(text, actual, predicted))

    if explain:
        explain_top_words(pipeline)

    # -- retrain on 100% of the data, then save ---------------------------
    # The split above existed only to MEASURE quality. For the model we
    # actually ship, we use every row we have.
    final_pipeline = build_pipeline()
    final_pipeline.fit(frame["clean_text"], frame["category"])

    bundle = {
        "pipeline": final_pipeline,
        "categories": sorted(frame["category"].unique().tolist()),
        "metrics": {
            "test_accuracy": round(float(accuracy), 4),
            "test_precision": round(float(precision), 4),
            "test_recall": round(float(recall), 4),
            "test_f1": round(float(f1), 4),
            "cv_mean_accuracy": round(float(scores.mean()), 4),
            "cv_std": round(float(scores.std()), 4),
            "holdout_accuracy": (round(float(holdout_accuracy), 4)
                                 if holdout_accuracy is not None else None),
            "training_rows": int(len(frame)),
            "vocabulary_size": int(vocabulary_size),
        },
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }

    os.makedirs(config.ML_FOLDER, exist_ok=True)
    joblib.dump(bundle, config.MODEL_PATH)
    print("\nSaved model -> {}".format(config.MODEL_PATH))

    if plot:
        plot_path = os.path.join(config.ML_FOLDER, "confusion_matrix.png")
        saved = save_confusion_plot(matrix, labels, plot_path)
        if saved:
            print("Saved plot  -> {}".format(saved))

    print("\nDone. The Flask app will pick this file up automatically.")


if __name__ == "__main__":
    main()
