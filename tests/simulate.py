"""
tests/simulate.py
=================
An offline WhatsApp. It feeds messages into services/handler.py - the
same function the real webhook calls - and prints the replies.

This is how you develop and demo the project without a Meta developer
account, a live token or a phone in your hand. It is NOT a second user
interface: nothing here is part of the running system, it just types
into it.

Usage
-----
    python tests/simulate.py                     interactive chat
    python tests/simulate.py --demo              run the scripted demo
    python tests/simulate.py --send "Spent 450 on dinner"
    python tests/simulate.py --receipt samples/receipt_simple.png

Inside the interactive chat:
    /receipt samples/receipt_simple.png     send a photo
    /user 919000000002                      switch phone number
    /quit                                   leave
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import database  # noqa: E402
from services import handler  # noqa: E402

DEFAULT_NUMBER = "919000000001"
DEFAULT_NAME = "Demo User"

LINE = "-" * 62


def show(replies):
    for reply in replies:
        print("\n\U0001f916 BOT")
        print(LINE)
        print(reply)
        print(LINE)


def send(number, text=None, image=None, name=DEFAULT_NAME):
    if text:
        print("\n\U0001f464 YOU: {}".format(text))
    if image:
        print("\n\U0001f464 YOU: [sent a photo: {}]".format(image))
    replies = handler.handle_message(sender=number, text=text,
                                     image_path=image, profile_name=name)
    show(replies)
    return replies


# ==========================================================================
#  The scripted demo  (this is the sequence to run in a viva)
# ==========================================================================

DEMO_SCRIPT = [
    ("text", "hi"),
    ("text", "My monthly budget is 25000"),
    ("text", "Spent 450 on dinner"),
    ("text", "I spent 300 on petrol"),
    ("text", "Bought groceries for 1200"),
    ("text", "Paid 800 electricity bill"),
    ("text", "Spent 500 on shopping yesterday"),
    ("text", "Bought shoes for 2000"),
    ("receipt", "samples/receipt_simple.png"),
    ("receipt", "samples/receipt_mixed.png"),
    ("receipt", "samples/receipt_simple.png"),        # duplicate on purpose
    ("text", "no"),
    ("receipt", "samples/receipt_blurry.png"),        # OCR failure on purpose
    ("text", "How much did I spend this month?"),
    ("text", "How much did I spend on food?"),
    ("text", "Where did I spend the most?"),
    ("text", "What was my biggest expense?"),
    ("text", "How much did I spend at ABC Supermarket?"),
    ("text", "How much money do I have left?"),
    ("text", "Show my August expenses"),
    ("text", "Predict next month"),
    ("text", "Give me insights"),
    ("text", "Show recent expenses"),
    ("text", "asdfgh"),
]


def run_demo(number):
    print("\n" + "=" * 62)
    print("  SCRIPTED DEMO - {} steps".format(len(DEMO_SCRIPT)))
    print("=" * 62)

    for kind, value in DEMO_SCRIPT:
        if kind == "text":
            send(number, text=value)
        else:
            path = os.path.join(config.BASE_DIR, value)
            if not os.path.exists(path):
                print("\n(skipped {} - run: python tests/make_sample_receipts.py)"
                      .format(value))
                continue
            send(number, image=path)

    print("\nDemo finished.")


# ==========================================================================
#  Interactive mode
# ==========================================================================

def interactive(number):
    print("=" * 62)
    print("  OFFLINE WHATSAPP SIMULATOR")
    print("  You are: {}".format(number))
    print("  /receipt <path>   send a photo")
    print("  /user <number>    switch user")
    print("  /quit             exit")
    print("=" * 62)

    while True:
        try:
            message = input("\n\U0001f464 YOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return

        if not message:
            continue
        if message in ("/quit", "/exit", "/q"):
            print("Bye.")
            return

        if message.startswith("/user "):
            number = message.split(None, 1)[1].strip()
            print("Now messaging as {}".format(number))
            continue

        if message.startswith("/receipt "):
            path = message.split(None, 1)[1].strip()
            if not os.path.isabs(path):
                path = os.path.join(config.BASE_DIR, path)
            if not os.path.exists(path):
                print("No such file: {}".format(path))
                continue
            send(number, image=path)
            continue

        send(number, text=message)


# ==========================================================================

def main():
    arguments = sys.argv[1:]
    number = DEFAULT_NUMBER

    if "--user" in arguments:
        number = arguments[arguments.index("--user") + 1]

    ok, message = database.check_connection()
    if not ok:
        print("MySQL is not reachable: {}".format(message))
        print("Run:  python database.py --init")
        return 1

    if "--demo" in arguments:
        run_demo(number)
    elif "--send" in arguments:
        send(number, text=arguments[arguments.index("--send") + 1])
    elif "--receipt" in arguments:
        path = arguments[arguments.index("--receipt") + 1]
        if not os.path.isabs(path):
            path = os.path.join(config.BASE_DIR, path)
        send(number, image=path)
    else:
        interactive(number)

    return 0


if __name__ == "__main__":
    sys.exit(main())
