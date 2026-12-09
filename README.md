# AI-Powered WhatsApp Personal Expense & Financial Insights Assistant

[Experiment screenshots](experiments/)

A personal expense tracker that lives entirely inside WhatsApp.
No website. No mobile app. No dashboard. You send a message or a photo of
a bill, and the assistant reads it, understands it, categorises it with a
machine learning model, stores it in MySQL and answers questions about it.

```
You:  Spent ₹450 on dinner
Bot:  ✅ Expense Recorded
      💰 ₹450
      📂 🍔 Food
      📝 Dinner
      📅 Today
```

---

## Table of contents

1. [The problem](#1-the-problem)
2. [Architecture](#2-architecture)
3. [Technology used](#3-technology-used)
4. [Project structure](#4-project-structure)
5. [Setup - Windows (step by step)](#5-setup---windows-step-by-step)
6. [Setup - macOS and Linux](#6-setup---macos-and-linux)
7. [Running the project](#7-running-the-project)
8. [Connecting real WhatsApp](#8-connecting-real-whatsapp)
9. [How it was built, phase by phase](#9-how-it-was-built-phase-by-phase)
10. [The machine learning model](#10-the-machine-learning-model)
11. [The formulas behind the "intelligence"](#11-the-formulas-behind-the-intelligence)
12. [Database schema](#12-database-schema)
13. [Everything the bot understands](#13-everything-the-bot-understands)
14. [Testing](#14-testing)
15. [Troubleshooting](#15-troubleshooting)
16. [Interview questions and answers](#16-interview-questions-and-answers)
17. [Honest limitations](#17-honest-limitations)

---

## 1. The problem

People forget to record small daily expenses. ₹40 for chai, ₹60 for an
auto, ₹250 for lunch. At the end of the month the money is gone and
nobody knows where.

Every expense app has the same flaw: **it asks you to open it.** Opening
an app, tapping "add expense", choosing a category and typing an amount
is about 20 seconds of friction, and 20 seconds is enough for most people
to never do it.

This project removes the friction by putting the tracker where people
already are. WhatsApp is open on the phone anyway. You type one sentence,
or you photograph the bill you are already holding, and you are done.

**What the assistant does**

| You send | It does |
|---|---|
| `Spent ₹450 on dinner` | regex finds the amount, NLTK cleans the text, ML predicts "Food", MySQL stores it |
| a photo of a bill | Tesseract OCR reads it, regex finds merchant/date/items/total, each item gets its own category |
| `How much did I spend on food?` | keyword intent detection → SQL query → answer |
| nothing | it warns you at 80% of budget, flags unusual spending, and sends a monthly report |

---

## 2. Architecture

```
                              USER
                               |
                            WhatsApp
                               |
                    WhatsApp Cloud API (Meta)
                               |
                         Flask webhook                 app.py
                               |
                       message processing         services/handler.py
                               |
              +----------------+----------------+
              |                                 |
        text message                      receipt image
              |                                 |
      NLTK + Regex                        Tesseract OCR
   services/nlp.py                       services/ocr.py
   utils/regex_utils.py                          |
   utils/date_utils.py                     regex parsing
              |                                 |
              +----------------+----------------+
                               |
                      expense extraction
                    (amount, date, description)
                               |
                    ML category prediction        services/classifier.py
                    TF-IDF + LogisticRegression   ml/expense_classifier.pkl
                               |
                            MySQL                 database.py
                               |
                       Pandas analysis            services/analytics.py
                               |
              +----------------+----------------+
              |                |                |
          reports          alerts          prediction
              |                |                |
              +----------------+----------------+
                               |
                       WhatsApp Cloud API
                               |
                              USER
```

**One sentence per layer**

- **app.py** — Flask. Receives Meta's webhook, hands the message over, sends replies back. Nothing else.
- **services/handler.py** — the router. Decides "expense or question?" and calls the right specialist.
- **services/nlp.py** — NLTK + keyword rules. Extracts descriptions and detects what a question is asking.
- **utils/regex_utils.py** — every regular expression: amounts, currency, receipt lines, totals, tax, discount.
- **utils/date_utils.py** — "yesterday", "26/08/2026", "last monday", and all the month maths.
- **services/ocr.py** — Pillow cleans the photo, Tesseract reads it, regex structures it.
- **services/classifier.py** — loads the trained model and predicts a category, with a keyword fallback.
- **database.py** — every SQL query in the project, using mysql-connector-python.
- **services/analytics.py** — Pandas and NumPy: totals, comparisons, budget, anomalies, forecast, insights.
- **services/whatsapp.py** — the Cloud API: verify, parse, send, download media.

---

## 3. Technology used

| Layer | Choice | Why this one |
|---|---|---|
| Interface | WhatsApp Cloud API | zero friction, free sandbox, no app to install |
| Web server | Flask | ~15 lines for a webhook; nothing to configure |
| OCR | Tesseract + pytesseract | mature, offline, free; training an OCR model is a project of its own |
| NLP | NLTK + Python regex | receipts and expense messages are predictable formats |
| ML | TF-IDF + Logistic Regression (scikit-learn) | fast, tiny, and you can *read* what it learned |
| Database | MySQL + mysql-connector-python | plain SQL, no ORM hiding the queries |
| Analysis | Pandas, NumPy | group-by and standard deviation in one line each |
| Charts | Matplotlib (optional) | only for the confusion matrix image |

**Deliberately not used:** React, Angular, Vue, FastAPI, SQLAlchemy, Docker,
Kubernetes, XGBoost, LightGBM, any deep learning, Transformers, LSTM, any
LLM, Isolation Forest, Prophet, microservices.

Every one of those would have added a component that is hard to explain in
five minutes. The rule for this project was: **if I cannot explain it on a
whiteboard, it does not go in.**

---

## 4. Project structure

```
whatsapp-expense-tracker/
├── app.py                     Flask server: /webhook (GET+POST), /health
├── database.py                all MySQL access (no ORM)
├── config.py                  every setting, read from .env
├── database.sql               the schema
├── check_setup.py             verifies all 8 prerequisites
├── seed_demo_data.py          months of fake history for the demo
├── send_monthly_reports.py    end-of-month report (run by Task Scheduler)
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── services/
│   ├── whatsapp.py            Cloud API: verify, parse, send, download
│   ├── ocr.py                 Tesseract + receipt parsing
│   ├── nlp.py                 NLTK, description extraction, intent detection
│   ├── classifier.py          ML prediction + item-level categories
│   ├── analytics.py           Pandas reports, budget, anomalies, forecast
│   └── handler.py             the router (message in → replies out)
│
├── ml/
│   ├── build_training_data.py the hand-labelled dataset
│   ├── training_data.csv      599 labelled phrases, 11 categories
│   ├── holdout_examples.csv   66 realistic messages for an honest score
│   ├── train_model.py         train, evaluate, save
│   └── expense_classifier.pkl generated - not in git
│
├── utils/
│   ├── regex_utils.py         money + receipt line regex
│   └── date_utils.py          dates and month maths
│
├── tests/
│   ├── test_utils.py
│   ├── test_nlp_and_ml.py
│   ├── test_ocr.py
│   ├── test_analytics_and_handler.py
│   ├── make_sample_receipts.py  draws the sample bills
│   └── simulate.py              offline WhatsApp simulator
│
├── samples/                   generated receipt images
└── uploads/                   receipt photos received from WhatsApp
```

`services/handler.py` is the only file not named in the original plan. It
holds the routing logic that would otherwise have made `app.py` several
hundred lines long, and keeping it separate is what lets the offline
simulator run the exact same code path as the live webhook.

---

## 5. Setup - Windows (step by step)

### Step 1 — Install Python

Download Python 3.11 or newer from <https://www.python.org/downloads/>.

> **The one thing people get wrong:** on the first screen of the
> installer, tick **"Add python.exe to PATH"** before clicking Install.

Check it worked — open Command Prompt:

```cmd
python --version
```

You should see `Python 3.11.x` or newer.

### Step 2 — Get the project and make a virtual environment

```cmd
cd C:\Users\YourName\Desktop
cd whatsapp-expense-tracker

python -m venv venv
venv\Scripts\activate
```

Your prompt now starts with `(venv)`. That means the project's packages
will be installed in this folder instead of polluting your whole system.

> If PowerShell says *"running scripts is disabled"*, either use Command
> Prompt instead, or run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### Step 3 — Install the Python packages

```cmd
pip install -r requirements.txt
```

### Step 4 — Install MySQL

Easiest option: **XAMPP** (<https://www.apachefriends.org/>).
Install it, open the XAMPP Control Panel, click **Start** next to MySQL.
XAMPP's default MySQL user is `root` with an **empty** password.

Alternative: the official **MySQL Installer** from
<https://dev.mysql.com/downloads/installer/>. Choose "Server only", and
remember the root password you set.

### Step 5 — Install Tesseract OCR

Download the Windows installer from
<https://github.com/UB-Mannheim/tesseract/wiki> (the file is named
something like `tesseract-ocr-w64-setup-5.x.x.exe`).

Install it to the default location:

```
C:\Program Files\Tesseract-OCR\
```

> **This is the step that breaks most often.** Tesseract does **not** add
> itself to your PATH, so Python cannot find it. That is exactly why this
> project has a `TESSERACT_CMD` setting — Step 6 points pytesseract
> straight at the `.exe`.

### Step 6 — Create your .env file

```cmd
copy .env.example .env
notepad .env
```

Fill in at least the MySQL section:

```ini
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=            # leave empty for XAMPP
MYSQL_DATABASE=expense_tracker

TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

The WhatsApp values can wait — the project runs in **offline mode**
without them (replies print in your terminal instead of being sent).

`.env` is in `.gitignore` and must never be committed or shown in a demo.

### Step 7 — Create the database and tables

```cmd
python database.py --init
```

Expected output:

```
Database 'expense_tracker' is ready (6 SQL statements executed).
```

This runs `database.sql`, which creates `users`, `expenses`,
`expense_items` and `pending_expenses`. It is safe to run more than once.

### Step 8 — Train the ML model

```cmd
python ml/build_training_data.py
python ml/train_model.py
```

The second command prints the real accuracy, precision, recall, F1-score
and a confusion matrix, then saves `ml/expense_classifier.pkl`.
Add `--plot` to also save the confusion matrix as a PNG, or `--explain`
to print the strongest words the model learned for each category.

### Step 9 — Check everything

```cmd
python check_setup.py
```

Every line should say `[ OK ]` except WhatsApp, which will say `[WARN]`
until you add your Meta credentials.

### Step 10 — Try it without WhatsApp

```cmd
python tests/make_sample_receipts.py
python seed_demo_data.py
python tests/simulate.py --demo
```

You now have a full working demo with four months of history, receipt
reading, budget alerts, anomaly detection and forecasts — no Meta
account needed.

---

## 6. Setup - macOS and Linux

Same ten steps; only the installs differ.

**macOS (Homebrew)**

```bash
brew install python mysql tesseract
brew services start mysql

python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # set TESSERACT_CMD=/opt/homebrew/bin/tesseract
```

**Ubuntu / Debian**

```bash
sudo apt update
sudo apt install python3-venv python3-pip mysql-server tesseract-ocr

python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # set TESSERACT_CMD=/usr/bin/tesseract
```

Then continue from Step 7 above.

---

## 7. Running the project

| Command | What it does |
|---|---|
| `python check_setup.py` | verify all prerequisites |
| `python database.py --init` | create the database and tables |
| `python ml/train_model.py` | train and evaluate the classifier |
| `python tests/make_sample_receipts.py` | draw five sample bills into `samples/` |
| `python seed_demo_data.py --reset` | load ~4 months of demo history |
| `python tests/simulate.py` | chat with the bot in your terminal |
| `python tests/simulate.py --demo` | run the 24-step scripted demo |
| `python app.py` | start the Flask server |
| `python send_monthly_reports.py --dry-run` | preview the monthly report |
| `python -m unittest discover -s tests` | run all 90 tests |

**The simulator** is the fastest way to work on this project. It calls
`handler.handle_message()` — the same function the live webhook calls — so
anything that works there works on real WhatsApp.

```
python tests/simulate.py

👤 YOU: Spent 450 on dinner
👤 YOU: /receipt samples/receipt_simple.png
👤 YOU: How much did I spend on food?
👤 YOU: /quit
```

**The health check.** With `python app.py` running, open
<http://localhost:5000/health> in a browser:

```json
{
  "status": "ok",
  "mysql":     {"ok": true, "database": "expense_tracker"},
  "tesseract": {"ok": true, "detail": "tesseract 5.3.4"},
  "ml_model":  {"loaded": true, "test_accuracy": 0.6583, "holdout_accuracy": 0.8939},
  "whatsapp":  {"configured": false, "mode": "offline"}
}
```

---

## 8. Connecting real WhatsApp

1. Go to <https://developers.facebook.com/> → **My Apps** → **Create App**
   → type **Business** → add the **WhatsApp** product.
2. Under **WhatsApp → API Setup** you get a **temporary access token**
   (valid 24 hours) and a **Phone number ID**. Copy both into `.env`.
3. Add your own phone number under "To" and send yourself the test
   template message, so Meta allows the number.
4. Meta must reach your laptop over **HTTPS**, so open a tunnel:

   ```cmd
   ngrok http 5000
   ```

   Copy the `https://xxxx.ngrok-free.app` URL it prints.
5. In **WhatsApp → Configuration → Webhook**, click **Edit** and enter:

   - **Callback URL:** `https://xxxx.ngrok-free.app/webhook`
   - **Verify token:** exactly what you put in `WHATSAPP_VERIFY_TOKEN`

   Click **Verify and save**. Meta sends a `GET /webhook`; your terminal
   prints `[webhook] verification passed`.
6. Still on that page, click **Manage** and subscribe to the **messages**
   field. Without this, nothing arrives.
7. Message your business number from your phone. It should reply.

> The free tier's access token expires after 24 hours. For a longer-lived
> token, create a System User in Meta Business Settings and generate a
> permanent token. For a college demo, refreshing the temporary token
> right before the demo is usually simpler.

---

## 9. How it was built, phase by phase

Each phase was finished and tested before the next one started.

### Phase 1 — MySQL + Flask

**Created:** `config.py`, `database.py`, `database.sql`, `app.py`, `.env.example`

`config.py` reads every setting from `.env`; nothing is hard-coded.
`database.py` opens connections through a `with` block so they always
close, and passes user values as `%s` parameters so SQL injection is not
possible. `app.py` exposes `GET /webhook`, `POST /webhook` and `/health`.

**Test:**

```
python database.py --init
python app.py
curl "http://localhost:5000/webhook?hub.mode=subscribe&hub.verify_token=my_secret_verify_token_123&hub.challenge=98765"
→ 98765
```

### Phase 2 & 3 — Regex, dates, NLP

**Created:** `utils/regex_utils.py`, `utils/date_utils.py`, `services/nlp.py`

Amount extraction tries five strategies in order of confidence: currency
symbol before the number, currency after, `2k` shorthand, a number
following *spent/paid/for*, then any bare number.

Before it searches, it **blanks out** dates, times, percentages and long
numbers — otherwise `paid 1250 on 26/08/2026` would find "26" first.

**Test:**

```
>>> nlp.parse_expense_message("Spent ₹450 on dinner yesterday")
{'amount': 450.0, 'description': 'Dinner', 'date': date(2026, 8, 25),
 'clean_text': 'dinner'}
```

### Phase 4 — OCR

**Created:** `services/ocr.py`, `tests/make_sample_receipts.py`

Pillow converts the photo to grayscale, upscales it, boosts contrast,
removes noise and thresholds it to pure black and white. Tesseract then
runs twice (`--psm 6` and `--psm 4`) and the more confident result wins.

Regex then finds the merchant (first name-like line near the top), the
date, the grand total (preferring "Grand Total" over "Total" over
"Sub Total") and the item lines — where the rule is simply *"the price is
the last number on the line"*.

Three guards refuse the receipt rather than store a guess: too little
text, confidence below 45, or no total found.

**Test:** `python -m unittest tests.test_ocr` — five sample bills
including one deliberately blurred to prove the failure path works.

### Phase 5 — The ML classifier

**Created:** `ml/build_training_data.py`, `ml/training_data.csv`,
`ml/holdout_examples.csv`, `ml/train_model.py`, `services/classifier.py`

599 hand-labelled phrases across 11 categories → the same `nlp.preprocess()`
the live bot uses → TF-IDF (unigrams + bigrams) → Logistic Regression.

Item-level classification runs in **two passes**: classify each receipt
line alone, decide what the receipt is mostly about from the lines we were
confident about, then give that category to the leftovers.

**Test:**

```
Rice ₹650 → Groceries      Shampoo    ₹180 → Personal Care
Milk ₹70  → Groceries      Toothpaste ₹100 → Personal Care
Groceries = ₹720   |   Personal Care = ₹280
```

### Phase 6 — WhatsApp integration

**Created:** `services/whatsapp.py`, `services/handler.py`, final `app.py`

`parse_incoming()` flattens Meta's `entry → changes → value → messages`
JSON and ignores delivery receipts. `download_media()` does the two-request
dance Meta requires. `send_text()` splits messages over 4000 characters.

`app.py` remembers the last 200 message ids, because Meta re-sends a
message if the reply is slow — without that, one photo could be recorded
twice.

### Phases 7-10 — Analytics, budget, anomalies, prediction

**Created:** `services/analytics.py`

See [section 11](#11-the-formulas-behind-the-intelligence) for the four
formulas.

### Phase 11 — Natural language queries

Keyword intent detection in `nlp.detect_intent()`, 16 intents, checked in
order from most specific to least. No LLM anywhere.

### Phase 12 — Tests and integration

**Created:** four test files (90 tests), `tests/simulate.py`,
`seed_demo_data.py`, `send_monthly_reports.py`, `check_setup.py`, this README.

---

## 10. The machine learning model

### The pipeline

```
"Spent ₹450 on dinner yesterday"
        │  nlp.preprocess()   lowercase, drop money, drop dates,
        │                     NLTK tokenise, remove stopwords
        ▼
"dinner"
        │  TfidfVectorizer(ngram_range=(1,2))
        ▼
sparse vector over 1,242 features
        │  LogisticRegression(C=5, class_weight="balanced")
        ▼
"Food"  with probability 0.76
```

The same `preprocess()` function is used in training and at prediction
time. If they differed, the model would meet differently-shaped text in
production and its accuracy would quietly collapse.

### Real results

Produced by `python ml/train_model.py`. **These numbers are not made up —
re-run the command and you will get them again** (the random seed is fixed).

| Metric | Value |
|---|---|
| Training rows | 599 (11 categories) |
| TF-IDF features | 1,242 |
| **Test-split accuracy** (random 20%) | **65.8%** |
| Precision / Recall / F1 (weighted) | 0.74 / 0.66 / 0.65 |
| 5-fold cross validation | 0.618 ± 0.043 |
| **Real-message accuracy** (`holdout_examples.csv`) | **89.4%** |

### Why are there two accuracy numbers?

This is the most interesting question you can be asked about this project,
so here is the honest answer.

The training rows are deliberately **specific and varied** — "gulab jamun
sweets", "fastag recharge", "tatkal train ticket". When 20% of those rows
are held out at random, many of them contain a word the model has never
seen in any other row, and a bag-of-words model simply cannot classify a
word it has never met. Hence 65.8%.

`holdout_examples.csv` is 66 sentences written the way people actually
message — "filled petrol in my bike", "paid the electricity bill",
"watched a movie at the multiplex". Those use *common* words, which the
training data covers well. Hence 89.4%.

Both numbers are real. **89.4% is the one that describes how the bot
behaves**, because that is the kind of sentence users send. 65.8% is a
measure of how well the vocabulary generalises, and it is the number that
tells me the honest way to improve this model is **more labelled data**,
not a fancier algorithm.

### The safety net

A model trained on 599 phrases *will* meet words it has never seen. So
`classify_expense()` has three layers:

1. the model, **if** its probability ≥ 0.35
2. otherwise the hand-written keyword dictionary in `nlp.py`
3. otherwise `"Other"`

Every prediction records which layer produced it (`source: "model"` /
`"keyword"` / `"default"`), so a category can always be explained.

Item names get a higher bar (0.40), because `"TOOTHPST 100G"` is not much
to go on, and fall back to the receipt's own category.

### Why Logistic Regression and not something stronger?

- **It is readable.** `python ml/train_model.py --explain` prints the words
  with the largest weight for each category. You can literally show the
  examiner *why* the model said "Healthcare".
- **It is fast.** Training takes under two seconds; prediction is
  microseconds. No GPU, no waiting.
- **It fits the data.** With 599 rows, a gradient-boosted forest or a
  neural network would overfit and would not beat a linear model on
  sparse text features. Text classification with TF-IDF is close to a
  best case for linear models.

---

## 11. The formulas behind the "intelligence"

Nothing here is a black box. Four formulas, each one line.

### Month-to-month comparison

```
percentage change = ((current - previous) / previous) × 100
```

July food ₹5,200 → August food ₹6,800 gives **+30.77%**.
If `previous` is 0 the function returns `None` — "infinite % increase" is
not a useful sentence to send anybody.

### Budget alerts

```
percent used = spent / budget × 100      alert at 80% and again at 100%
```

The level already warned about is stored in `users.alert_level_sent`
together with `users.alert_month`, so the same warning is not repeated
after every expense, and a new month resets it.

### Unusual spending detection (no Isolation Forest)

```
flag when   current  >  average + 1.5 × standard deviation
```

Standard deviation is the natural measure of *how much a number normally
jumps around*.

- If your food bill is always ₹3,400–₹3,600 the deviation is small, so
  ₹4,200 is genuinely strange.
- If it swings between ₹2,000 and ₹6,000 every month, ₹4,200 is normal.

A fixed "20% more than usual" rule cannot tell those two situations
apart. This can. Three guards prevent silly alerts: at least 2 months of
history, a gap of at least ₹500, and at least a 20% jump.

Only months in which the user actually recorded something are counted, so
a month you did not use the bot is never read as "spent ₹0 on food".

### Next-month prediction (no LSTM, no Prophet)

With 3+ completed months, `numpy.polyfit(x, y, 1)` fits a straight line
through the monthly totals and reads off the next point. The answer is
then clamped to between 0.6× and 1.6× the recent average, so three rising
months can never predict something absurd.

Fewer months fall back to: the average of two, the single month, or the
current month's daily rate × days in the month.

The reply always says **"an estimate, not a guarantee"**.

---

## 12. Database schema

```sql
users              id, name, whatsapp_number (unique), monthly_budget,
                   alert_level_sent, alert_month, created_at

expenses           id, user_id → users, date, merchant, description,
                   amount, category, source ('text' | 'receipt'),
                   receipt_image, created_at
                   INDEX (user_id, date), INDEX (user_id, category)

expense_items      id, expense_id → expenses ON DELETE CASCADE,
                   item_name, amount, category

pending_expenses   id, user_id → users, payload (JSON), created_at
```

**Why `expense_items` is a separate table.** A receipt is one payment but
several products. Storing the lines separately is what lets a supermarket
bill be split into Groceries ₹720 and Personal Care ₹280 instead of being
dumped into one category.

**Why `pending_expenses` exists** (this is the fourth table, beyond the
three in the original plan). When the bot asks *"this may already be
recorded — add it again?"* it has to remember the half-finished expense
until you answer. Keeping it in a Python variable would lose it whenever
Flask restarts, and Flask restarts on every code change in debug mode.
One row in MySQL, deleted as soon as you answer.

**Why `utf8mb4`.** It is the only MySQL charset that can store the ₹ sign
and the emoji in the replies. Plain `utf8` in MySQL is 3-byte and will
throw an error on an emoji.

**Why no ORM.** Every query in this project is visible in `database.py`.
If someone asks "what SQL runs when a user asks about a merchant?", you
scroll to `get_merchant_total()` and read it out.

---

## 13. Everything the bot understands

**Recording**

```
Spent ₹450 on dinner              Rs. 99 coffee
I spent 300 on petrol             450/- dinner
Bought groceries for ₹1200        spent 2k on shopping
Paid ₹800 electricity bill        Spent ₹500 on shopping yesterday
Spent ₹200 for auto               paid 1250 at ABC store on 24/08/2026
[a photo of a receipt]
```

**Asking**

| Message | Intent |
|---|---|
| How much did I spend this month? | `MONTH_TOTAL` |
| How much did I spend on food? | `CATEGORY_SUMMARY` |
| Where did I spend the most? | `TOP_CATEGORY` |
| What was my biggest expense? | `BIGGEST_EXPENSE` |
| How much did I spend at ABC Supermarket? | `MERCHANT_SUMMARY` |
| Show my August expenses | `MONTH_REPORT` |
| How much money do I have left? | `BUDGET_STATUS` |
| My monthly budget is ₹25000 | `SET_BUDGET` |
| Predict next month | `PREDICTION` |
| Give me insights | `INSIGHTS` |
| Show recent expenses | `RECENT` |
| Delete last | `DELETE_LAST` |
| yes / no | `CONFIRM_YES` / `CONFIRM_NO` |
| hi / help | `GREETING` / `HELP` |
| I went out for dinner | `EXPENSE_NO_AMOUNT` |
| asdfgh | `UNKNOWN` |

The order of the checks matters. `"My monthly budget is ₹25,000"` contains
a number, so `SET_BUDGET` is tested **before** `ADD_EXPENSE`; otherwise the
bot would record ₹25,000 as an expense.

---

## 14. Testing

```cmd
python -m unittest discover -s tests
```

```
Ran 90 tests in 16.0s
OK
```

| File | Covers |
|---|---|
| `test_utils.py` | amounts, currencies, dates, receipt lines, totals, tax, discounts |
| `test_nlp_and_ml.py` | parsing, all 16 intents, the 10 specification training examples, item-level split |
| `test_ocr.py` | 5 receipt layouts, tax/discount, OCR failure, disagreeing item totals |
| `test_analytics_and_handler.py` | formulas, summaries, budget alerts, anomalies, forecast, end-to-end handling, failure cases |

**The failure cases from the specification are all tested:**
OCR failure, missing amount, unknown category, duplicate receipt, invalid
message, database failure (`get_or_create_user` patched to raise), and
WhatsApp API failure (`requests.post` patched to raise).

Tests that need MySQL use the throw-away number `919999000001` and delete
their data afterwards; if MySQL is not running they are skipped, not
failed. The OCR tests skip themselves if Tesseract is missing.

---

## 15. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `TesseractNotFoundError` | Tesseract is not on PATH. Set `TESSERACT_CMD` in `.env` to the full path of `tesseract.exe`. |
| `Access denied for user 'root'@'localhost'` | Wrong `MYSQL_PASSWORD` in `.env`. XAMPP's default is empty. |
| `Unknown database 'expense_tracker'` | Run `python database.py --init`. |
| `Can't connect to MySQL server` | MySQL is not started. In XAMPP click **Start** next to MySQL. |
| `Model not found` at startup | Run `python ml/build_training_data.py` then `python ml/train_model.py`. |
| Webhook verification fails | The token in Meta's form must match `WHATSAPP_VERIFY_TOKEN` in `.env` exactly, and the URL must end in `/webhook`. |
| Verified, but no messages arrive | On the Configuration page click **Manage** and subscribe to the **messages** field. |
| Messages arrive but no reply | The access token expired (24 h on the free tier). Generate a new one. |
| `Incorrect string value: '\xF0\x9F...'` | The database was created without `utf8mb4`. Drop it and re-run `python database.py --init`. |
| Emojis look like boxes in cmd | Cosmetic. Run `chcp 65001` first, or use Windows Terminal. |
| OCR reads the bill badly | Photograph it flat, in good light, filling the frame. Crooked or shadowed photos are the main cause. |
| `ngrok` URL changed | Free ngrok URLs change on every restart. Update the Callback URL in Meta each time. |

---

## 16. Interview questions and answers

**"Walk me through what happens when I send a message."**
Meta posts JSON to `POST /webhook`. `whatsapp.parse_incoming()` flattens
it. `handler.handle_message()` gets the user row (creating it on first
contact) and calls `nlp.detect_intent()`. If the intent is `ADD_EXPENSE`,
regex extracts the amount, `date_utils` extracts the date, NLTK cleans the
text, `classifier.classify_expense()` predicts the category, we check for
a duplicate, insert into MySQL, then check the budget and anomaly rules.
Replies go back through `whatsapp.send_text()`.

**"Why not use ChatGPT to parse the messages?"**
Cost, latency, privacy and explainability. Expense messages are a narrow,
predictable format — a regex handles them in microseconds, offline, for
free, and when it is wrong I can point at the exact character that made it
wrong. An LLM would also be a dependency I could not run during a demo
without internet.

**"Your accuracy is only 66%. Is that good?"**
Two different numbers measure two different things — see
[section 10](#why-are-there-two-accuracy-numbers). On messages shaped like
real user messages it is 89.4%. And the product does not depend on the
model being right every time: below 0.35 confidence it falls back to a
keyword dictionary, and the user sees the category in the confirmation so
they can correct it.

**"How do you stop the same receipt being recorded twice?"**
Two independent mechanisms. `app.py` remembers the last 200 Meta message
ids, which handles Meta re-sending the same webhook. Separately,
`find_possible_duplicate()` looks for the same user, same amount, same
merchant within ±1 day; if it finds one, the expense is parked in
`pending_expenses` and the bot asks before saving.

**"Why standard deviation instead of a percentage threshold?"**
Because a percentage rule has no idea how volatile a category normally is.
Standard deviation adapts: a steady category gets a tight band, a volatile
one gets a wide band. Same formula, different sensitivity per category,
and it is one line of NumPy.

**"How is SQL injection prevented?"**
Every value goes in as a `%s` parameter — `cursor.execute(sql, (user_id,))`
— never string concatenation. The driver escapes them. Verify it yourself:

```python
>>> database.get_merchant_total(user_id, "'; DROP TABLE expenses; --")
{'transactions': 0, 'total': 0.0}      # a harmless LIKE search, tables intact
```

**"What if MySQL goes down mid-conversation?"**
`database.py` raises `DatabaseError`, `handler.handle_message()` catches
it and replies "I could not reach the database right now." The webhook
still returns 200 so Meta does not retry forever. There is a test for it.

**"Why is `handler.py` separate from `app.py`?"**
So the offline simulator can call the same function the webhook calls.
That is what makes it possible to develop and demo the entire system with
no Meta account, and it means the code path I tested is the code path that
runs in production.

**"How would you scale this to 10,000 users?"**
Three changes, in order of importance. Move the OCR work onto a background
queue so the webhook returns in milliseconds. Add a connection pool
instead of one connection per query. Add a per-user cache of the monthly
summary, invalidated on insert. The schema already has the right indexes
(`user_id, date`), so the queries themselves would hold up.

---

## 17. Honest limitations

Worth saying out loud before someone points them out:

- **The model needs more data.** 599 rows is small. The path to better
  accuracy is 3,000 labelled rows, not a different algorithm.
- **OCR needs a decent photo.** Crumpled, shadowed or angled bills fail.
  The system refuses them rather than guessing, which is the right
  behaviour but is still a failure.
- **Handwritten bills do not work at all.** Tesseract is built for printed
  text.
- **Receipt processing is synchronous.** OCR takes 1–3 seconds inside the
  webhook. Fine for one user, wrong for thousands — see the scaling answer
  above.
- **The forecast is a straight line.** It cannot know about a festival, a
  holiday or a one-off purchase next month. It is labelled as an estimate
  for exactly that reason.
- **One currency.** Amounts are assumed to be INR.
- **No authentication beyond the phone number.** Whoever controls the
  WhatsApp number controls the data.

---

*Built with Python, Flask, MySQL, Tesseract, NLTK and scikit-learn.
No frontend, by design — WhatsApp is the entire interface.*
