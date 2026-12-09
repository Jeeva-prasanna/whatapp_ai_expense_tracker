"""
seed_demo_data.py
=================
Fills the database with a few months of realistic expenses so that the
monthly report, the month-to-month comparison, the unusual-spending alert
and the next-month estimate all have something to work with.

Without history those four features have nothing to say, and a demo where
the bot answers "not enough data" five times is not a good demo.

Run:
    python seed_demo_data.py              add history for the demo user
    python seed_demo_data.py --reset      delete that user's data first

The seeded user is 919000000001 ("Demo User"), which is the same number
tests/simulate.py uses by default.

NOTE: this is DEMO data. Delete it (--reset) before you record your own
real expenses, otherwise your reports will mix the two.
"""

import random
import sys

import config
import database
from utils import date_utils

DEMO_NUMBER = "919000000001"
DEMO_NAME = "Demo User"
DEMO_BUDGET = 25000

RANDOM_SEED = 7        # same data every time you run it

# Typical monthly spend per category for our imaginary user.
BASE_MONTHLY = {
    "Food":           3600,
    "Groceries":      4900,
    "Transportation": 2700,
    "Shopping":       3300,
    "Bills":          3100,
    "Entertainment":  1300,
    "Healthcare":      900,
    "Personal Care":   750,
    "Education":       600,
    "Travel":          500,
    "Other":           350,
}

# How each month differs from the base. The current month deliberately
# has a big Food number so the anomaly detector has something to catch.
MONTH_FACTORS = [
    {"offset": -3, "scale": 0.95, "boost": {}},
    {"offset": -2, "scale": 1.00, "boost": {"Shopping": 1.3}},
    {"offset": -1, "scale": 1.08, "boost": {"Travel": 2.0}},
    {"offset":  0, "scale": 0.75, "boost": {"Food": 2.4}},   # month in progress
]

DESCRIPTIONS = {
    "Food": ["Dinner", "Lunch", "Swiggy order", "Cafe coffee", "Restaurant bill",
             "Pizza", "Breakfast", "Zomato order"],
    "Groceries": ["Monthly groceries", "Vegetables", "Milk and eggs",
                  "Supermarket shopping", "Rice and dal", "Fruits"],
    "Transportation": ["Petrol", "Uber ride", "Auto fare", "Metro recharge",
                       "Bus pass", "Bike service"],
    "Shopping": ["T shirt", "Shoes", "Amazon order", "Headphones",
                 "Backpack", "Watch"],
    "Bills": ["Electricity bill", "Mobile recharge", "Broadband bill",
              "Gas cylinder", "House rent"],
    "Entertainment": ["Movie ticket", "Netflix subscription", "Bowling",
                      "Concert ticket", "Spotify"],
    "Healthcare": ["Medicines", "Doctor consultation", "Blood test",
                   "Pharmacy bill"],
    "Personal Care": ["Haircut", "Shampoo and soap", "Salon visit",
                      "Face wash"],
    "Education": ["Textbooks", "Online course", "Stationery",
                  "Printing charges"],
    "Travel": ["Train ticket", "Hotel booking", "Flight ticket", "Bus booking"],
    "Other": ["Courier charges", "Donation", "Laundry", "Traffic fine"],
}

MERCHANTS = {
    "Groceries": ["ABC Supermarket", "Green Mart", "Reliance Fresh"],
    "Food": ["Spice Garden Restaurant", "Cafe Aroma", "Swiggy"],
    "Shopping": ["Amazon", "Myntra", "Central Mall"],
    "Healthcare": ["Medplus Pharmacy", "Apollo Clinic"],
}


def clear_demo_data(user_id):
    """Delete every expense of the demo user (items go too, via CASCADE)."""
    with database.get_cursor(commit=True) as cursor:
        cursor.execute("DELETE FROM expenses WHERE user_id = %s", (user_id,))
        deleted = cursor.rowcount
        cursor.execute("DELETE FROM pending_expenses WHERE user_id = %s",
                       (user_id,))
    return deleted


def split_amount(total, parts, generator):
    """Break a monthly total into `parts` uneven but sensible amounts."""
    weights = [generator.uniform(0.6, 1.6) for _ in range(parts)]
    scale = total / sum(weights)
    amounts = [round(weight * scale, 0) for weight in weights]

    # Make the rounding add up exactly to the target.
    difference = total - sum(amounts)
    amounts[0] += difference
    return [max(float(amount), 10.0) for amount in amounts]


def seed(reset=False):
    generator = random.Random(RANDOM_SEED)
    today = date_utils.today()

    user = database.get_or_create_user(DEMO_NUMBER, DEMO_NAME)
    database.set_monthly_budget(user["id"], DEMO_BUDGET)

    if reset:
        removed = clear_demo_data(user["id"])
        print("Removed {} existing expenses for {}".format(removed, DEMO_NUMBER))

    created = 0

    for plan in MONTH_FACTORS:
        year, month = date_utils.shift_month(today.year, today.month,
                                             plan["offset"])
        first_day, last_day = date_utils.month_bounds(year, month)

        # For the month that is still running, only use days up to today.
        highest_day = today.day if plan["offset"] == 0 else last_day.day

        month_total = 0
        for category, base in BASE_MONTHLY.items():
            target = base * plan["scale"] * plan["boost"].get(category, 1.0)
            if target < 100:
                continue

            transactions = generator.randint(2, 5)
            for amount in split_amount(round(target), transactions, generator):
                day = generator.randint(1, max(highest_day, 1))
                merchant = None
                if category in MERCHANTS and generator.random() < 0.5:
                    merchant = generator.choice(MERCHANTS[category])

                database.insert_expense(
                    user_id=user["id"],
                    expense_date=first_day.replace(day=day),
                    amount=amount,
                    category=category,
                    description=generator.choice(DESCRIPTIONS[category]),
                    merchant=merchant,
                    source="text",
                )
                created += 1
                month_total += amount

        print("  {}  ->  {:>12}  ({} expenses so far)".format(
            date_utils.month_label(year, month),
            config.money_short(month_total), created))

    return user, created


if __name__ == "__main__":
    reset = "--reset" in sys.argv

    ok, message = database.check_connection()
    if not ok:
        print("MySQL is not reachable: {}".format(message))
        print("Run:  python database.py --init")
        sys.exit(1)

    print("Seeding demo data for {} ...".format(DEMO_NUMBER))
    user, created = seed(reset=reset)
    print("\nDone. {} expenses created, monthly budget set to {}."
          .format(created, config.money_short(DEMO_BUDGET)))
    print("Now try:  python tests/simulate.py --demo")
