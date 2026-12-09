"""
ml/build_training_data.py
=========================
Writes ml/training_data.csv - the labelled dataset the category
classifier learns from.

The dataset is hand written. Every phrase below was typed by a human
(me) and given a label, exactly the way you would label data for any
supervised learning project. There is no automatic generation and no
copy-paste duplication, because duplicated rows would leak from the
training set into the test set and make the accuracy score a lie.

To add a new category:
    1. add it to CATEGORIES in config.py
    2. add a block of example phrases below
    3. run:  python ml/build_training_data.py
    4. run:  python ml/train_model.py

Run:  python ml/build_training_data.py
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

# ==========================================================================
#  The labelled data
# ==========================================================================

TRAINING_PHRASES = {

    # ---------------------------------------------------------------- Food
    "Food": [
        "pizza for dinner", "restaurant lunch", "burger and fries",
        "masala dosa", "chicken biryani", "paneer butter masala",
        "veg thali", "north indian thali", "chole bhature", "pav bhaji",
        "idli vada sambar", "samosa and chai", "vada pav", "momos",
        "fried rice and manchurian", "hakka noodles", "pasta alfredo",
        "chicken shawarma", "seekh kebab", "tandoori chicken",
        "butter naan and dal", "egg curry meal", "fish fry", "prawn curry",
        "sandwich and juice", "grilled sandwich", "club sandwich",
        "cold coffee", "cappuccino at cafe", "filter coffee", "masala tea",
        "green tea at cafe", "milkshake", "fresh lime soda", "cool drink",
        "ice cream cone", "chocolate pastry", "birthday cake",
        "gulab jamun sweets", "rasgulla box", "dessert after dinner",
        "swiggy order", "zomato food order", "food delivery charges",
        "dominos pizza order", "mcdonalds meal", "kfc chicken bucket",
        "subway sandwich", "burger king combo", "pizza hut dinner",
        "starbucks coffee", "cafe coffee day bill", "barista coffee",
        "restaurant bill with friends", "dinner with family at hotel",
        "buffet lunch", "sunday brunch", "office canteen lunch",
        "college canteen snacks", "mess bill for month", "tiffin service",
        "dhaba dinner on highway", "food court meal at mall",
        "street food chaat", "pani puri", "late night snacks",
        "team dinner treat", "birthday treat for friends",
        "breakfast at hotel", "evening snacks", "biryani takeaway",
        "hotel dinner bill", "lunch outside office", "eating out",
        "bakery puffs and cake", "donut and coffee", "waffle",
        "sushi platter", "chinese takeaway", "thali at restaurant",
    ],

    # ----------------------------------------------------------- Groceries
    "Groceries": [
        "bought vegetables", "milk and rice", "weekly vegetables",
        "tomatoes and onions", "potatoes and onions", "green vegetables",
        "leafy vegetables from market", "fresh fruits", "apples and bananas",
        "mangoes from market", "watermelon", "oranges",
        "rice bag 10kg", "basmati rice", "wheat flour atta",
        "toor dal", "moong dal", "chana dal", "rajma and chole",
        "sugar and salt", "cooking oil", "sunflower oil can", "ghee tin",
        "milk packet", "curd packet", "paneer packet", "butter pack",
        "cheese slices", "eggs tray", "bread loaf", "brown bread",
        "tea powder", "coffee powder", "spices and masala",
        "turmeric powder", "chilli powder", "garam masala",
        "biscuits packet", "cornflakes box", "oats packet",
        "maggi noodles pack", "pasta packet", "poha and rava",
        "dry fruits", "almonds and cashews", "raisins",
        "ketchup bottle", "jam bottle", "honey bottle", "pickle jar",
        "coconut oil for cooking", "ginger and garlic", "curry leaves",
        "chicken from butcher shop", "mutton from market", "fish from market",
        "frozen peas", "frozen paratha",
        "monthly grocery shopping", "grocery items", "provision store bill",
        "kirana store bill", "supermarket shopping", "dmart shopping",
        "big bazaar monthly shopping", "reliance fresh vegetables",
        "more supermarket bill", "ration items for month",
        "blinkit grocery order", "zepto grocery delivery",
        "bigbasket order", "vegetable vendor payment",
    ],

    # ------------------------------------------------------ Transportation
    "Transportation": [
        "petrol for bike", "petrol for car", "diesel for car",
        "fuel refill", "full tank petrol", "petrol pump payment",
        "uber ride", "uber to office", "ola cab booking", "ola auto",
        "rapido bike ride", "auto rickshaw fare", "auto to station",
        "taxi fare", "cab fare to office", "shared cab to work",
        "bus ticket", "city bus fare", "monthly bus pass",
        "metro card recharge", "metro ride to office", "metro token",
        "local train ticket", "suburban train pass",
        "parking fee at mall", "parking charges", "toll charges on highway",
        "fastag recharge", "daily commute expense",
        "bike service at garage", "car service charges", "bike repair",
        "puncture repair", "engine oil change", "car wash",
        "tyre replacement", "battery replacement for bike",
        "scooter petrol", "auto fare to college", "ride to railway station",
        "cab to airport", "office cab charges", "bicycle repair",
        "helmet strap repair", "vehicle servicing", "chain lubrication",
    ],

    # ------------------------------------------------------------ Shopping
    "Shopping": [
        "bought new shoes", "amazon headphones", "sports shoes",
        "formal shoes", "sandals", "slippers", "sneakers online",
        "t shirt", "casual shirt", "formal shirt", "jeans", "trousers",
        "kurta", "saree for function", "party dress", "winter jacket",
        "sweater", "socks pack", "innerwear", "night wear",
        "wrist watch", "sunglasses", "backpack", "handbag", "wallet",
        "leather belt", "cap", "scarf",
        "bluetooth earphones", "wireless headphones", "bluetooth speaker",
        "new mobile phone", "mobile back cover", "screen guard",
        "phone charger", "power bank", "usb cable", "pen drive",
        "wireless mouse", "mechanical keyboard", "laptop bag",
        "smart watch", "fitness band",
        "amazon order", "flipkart order", "myntra clothes order",
        "ajio shopping", "meesho order", "online shopping",
        "mall shopping", "clothes shopping", "shopping with family",
        "gift for friend", "birthday gift", "anniversary gift",
        "bedsheet set", "curtains for room", "pillow and cushion",
        "kitchen utensils", "steel water bottle", "lunch box",
        "luggage trolley bag", "table lamp", "study chair",
        "mixer grinder", "electric kettle", "iron box", "induction stove",
        "television", "refrigerator", "washing machine",
    ],

    # ------------------------------------------------------- Entertainment
    "Entertainment": [
        "movie ticket", "cinema tickets for two", "pvr movie tickets",
        "inox movie booking", "bookmyshow tickets", "imax show",
        "netflix subscription", "amazon prime membership",
        "hotstar subscription", "sony liv subscription",
        "spotify premium", "youtube premium", "gaana subscription",
        "video game purchase", "steam game", "playstation game disc",
        "gaming top up", "in app purchase for game", "mobile game coins",
        "concert ticket", "music show ticket", "comedy show ticket",
        "standup comedy night", "theatre play ticket",
        "theme park entry", "water park ticket", "amusement park rides",
        "bowling with friends", "arcade games", "gaming zone",
        "club entry fee", "pub bill with friends", "party night",
        "new year party ticket", "dj night entry",
        "cricket match ticket", "ipl match ticket", "stadium ticket",
        "board game night", "escape room booking", "karaoke night",
        "museum entry ticket", "zoo entry ticket", "aquarium tickets",
        "outing with friends", "picnic expenses",
    ],

    # ---------------------------------------------------------- Healthcare
    "Healthcare": [
        "paracetamol tablets", "crocin tablets", "cough syrup",
        "antibiotic tablets", "antacid tablets", "pain killer tablets",
        "medicines from pharmacy", "medical store bill", "chemist bill",
        "apollo pharmacy purchase", "medplus medicines",
        "doctor consultation fee", "doctor visit charges",
        "specialist consultation", "dentist appointment",
        "dental cleaning", "tooth filling", "root canal treatment",
        "eye checkup", "spectacles new frame", "contact lens solution",
        "blood test", "full body checkup", "lab test charges",
        "x ray charges", "ct scan", "mri scan", "ultrasound scan",
        "hospital bill", "hospital admission charges", "surgery cost",
        "physiotherapy session", "vaccination charges", "flu shot",
        "ambulance charges", "clinic visit", "nursing charges",
        "ayurvedic medicine", "homeopathy medicine", "herbal tablets",
        "vitamin d tablets", "calcium tablets", "iron supplement",
        "inhaler refill", "insulin injection", "thermometer",
        "bandage and dettol", "first aid items", "pain relief spray",
        "knee cap support", "bp monitor",
    ],

    # ----------------------------------------------------------- Education
    "Education": [
        "college fees", "semester fee payment", "school fees",
        "tuition fees", "coaching class fees", "exam fees",
        "admission fee", "hostel fees", "college bus fee",
        "library membership fee", "lab fee",
        "textbooks for semester", "reference books", "engineering textbook",
        "notebooks and registers", "stationery items",
        "pens and pencils", "geometry box", "drawing sheets",
        "chart paper for project", "project materials",
        "printing charges for project", "photocopy charges",
        "xerox of notes", "spiral binding of report",
        "online course purchase", "udemy course", "coursera subscription",
        "python programming course", "certification exam fee",
        "gate coaching fees", "ielts coaching class", "spoken english class",
        "entrance exam application fee", "question bank purchase",
        "previous year papers", "lab manual", "record book",
        "scientific calculator", "workshop registration fee",
        "seminar registration", "technical fest fee",
        "study material for exam", "practical file",
    ],

    # --------------------------------------------------------------- Bills
    "Bills": [
        "electricity bill", "electricity payment for month",
        "current bill payment", "water bill", "water tax",
        "gas cylinder booking", "gas bill", "piped gas bill",
        "mobile recharge", "prepaid recharge", "postpaid mobile bill",
        "jio recharge", "airtel recharge", "vi recharge",
        "broadband bill", "wifi bill", "internet bill",
        "fiber connection bill", "dth recharge", "tata sky recharge",
        "cable tv bill", "house rent", "monthly rent payment",
        "room rent", "pg rent", "society maintenance charges",
        "apartment maintenance", "property tax", "municipal tax",
        "insurance premium", "lic premium payment",
        "health insurance premium", "vehicle insurance renewal",
        "credit card bill payment", "loan emi", "home loan emi",
        "bike emi payment", "personal loan installment",
        "newspaper monthly bill", "milk delivery bill",
        "maid salary", "cook salary", "watchman charges",
        "cylinder refill", "electricity board payment",
    ],

    # -------------------------------------------------------------- Travel
    "Travel": [
        "flight ticket booking", "air ticket to delhi",
        "indigo flight booking", "return flight tickets",
        "train ticket to hometown", "irctc booking", "tatkal train ticket",
        "sleeper class ticket", "ac coach train booking",
        "bus ticket to bangalore", "volvo bus booking",
        "redbus booking", "overnight bus ticket",
        "hotel booking for trip", "oyo room booking", "resort stay",
        "airbnb stay", "homestay booking", "lodge charges",
        "goa trip expenses", "manali trip", "weekend getaway",
        "family vacation expenses", "holiday package",
        "tour package booking", "sightseeing charges",
        "cab booked for trip", "rented scooter on trip",
        "visa application fee", "passport renewal fee",
        "travel insurance", "airport lounge access",
        "excess baggage charges", "tourist entry ticket",
        "monument entry fee", "trekking trip cost", "camping trip",
        "houseboat booking", "honeymoon package", "pilgrimage trip",
        "hill station trip", "beach resort booking",
    ],

    # ------------------------------------------------------- Personal Care
    "Personal Care": [
        "shampoo bottle", "hair conditioner", "hair oil",
        "coconut hair oil", "bathing soap", "body wash",
        "face wash", "face cream", "moisturizer", "sunscreen lotion",
        "body lotion", "talcum powder", "deodorant spray", "perfume",
        "toothpaste", "toothbrush", "mouthwash", "dental floss",
        "shaving cream", "razor blades", "beard trimmer", "beard oil",
        "hair gel", "hair colour", "comb and hair brush", "nail cutter",
        "haircut at salon", "salon visit", "hair spa treatment",
        "beard trim at salon", "facial at parlour", "clean up facial",
        "waxing at parlour", "threading", "manicure", "pedicure",
        "beauty parlour bill", "spa massage", "head massage",
        "makeup items", "lipstick", "foundation cream", "kajal",
        "nail polish", "compact powder", "sanitary pads",
        "hand sanitizer", "wet wipes", "tissue paper roll",
        "grooming kit", "skincare products", "cosmetics shopping",
    ],

    # --------------------------------------------------------------- Other
    "Other": [
        "temple donation", "donation to charity", "donated to ngo",
        "money given to beggar", "offering at temple",
        "gift money to relative", "cash gift for wedding",
        "shagun envelope", "tip to waiter", "tip to delivery boy",
        "traffic fine", "late payment penalty", "library fine",
        "atm withdrawal charges", "bank service charges",
        "cheque book charges", "demand draft charges",
        "courier charges", "speed post charges", "postage stamps",
        "laundry charges", "dry cleaning", "ironing clothes",
        "shoe repair", "watch repair", "key duplicate",
        "locksmith charges", "plumber charges", "electrician charges",
        "carpenter work", "house painting work", "pest control service",
        "house cleaning service", "water can delivery",
        "pet food", "dog grooming", "cat litter",
        "plant pots and soil", "gardening items",
        "lent money to friend", "borrowed amount returned",
        "miscellaneous expense", "unknown expense", "petty cash",
        "photo printing", "passport size photos", "lamination charges",
        "notary charges", "affidavit charges", "registration charges",
    ],
}


def build():
    rows = []
    for category, phrases in TRAINING_PHRASES.items():
        if category not in config.CATEGORIES:
            raise ValueError(
                "'{}' is not listed in config.CATEGORIES".format(category)
            )
        for phrase in phrases:
            rows.append({"text": phrase, "category": category})

    # Guard against accidental duplicates - they would leak between the
    # training set and the test set and inflate the accuracy score.
    seen, unique_rows, duplicates = set(), [], []
    for row in rows:
        key = row["text"].strip().lower()
        if key in seen:
            duplicates.append(row["text"])
            continue
        seen.add(key)
        unique_rows.append(row)

    os.makedirs(config.ML_FOLDER, exist_ok=True)
    with open(config.TRAINING_DATA_PATH, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "category"])
        writer.writeheader()
        writer.writerows(unique_rows)

    return unique_rows, duplicates


if __name__ == "__main__":
    rows, duplicates = build()
    print("Wrote {} rows to {}".format(len(rows), config.TRAINING_DATA_PATH))

    counts = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    print("\nExamples per category")
    print("-" * 34)
    for category in config.CATEGORIES:
        print("{:<16} {:>4}".format(category, counts.get(category, 0)))

    if duplicates:
        print("\nRemoved {} duplicate phrase(s): {}".format(
            len(duplicates), ", ".join(duplicates[:5])))
