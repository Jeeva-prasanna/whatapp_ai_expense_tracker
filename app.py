"""
app.py
======
The Flask web server - the only part of the project that Meta talks to.

    GET  /webhook   one-time verification handshake
    POST /webhook   every incoming WhatsApp message
    GET  /health    our own status page (MySQL, Tesseract, ML model)

There is no HTML, no template and no dashboard anywhere in this project.
WhatsApp is the entire user interface; Flask is only a doorway.

Run it with:   python app.py
"""

from collections import deque

from flask import Flask, jsonify, request

import config
import database
from services import classifier, handler, ocr, whatsapp

app = Flask(__name__)

# --------------------------------------------------------------------------
#  Meta re-sends a message if we are slow to answer. Remembering the last
#  few message ids stops one photo from being recorded twice.
#  A deque with maxlen throws the oldest id away automatically, so this
#  can never grow into a memory leak.
# --------------------------------------------------------------------------
_seen_message_ids = deque(maxlen=200)


def _already_handled(message_id):
    if not message_id:
        return False
    if message_id in _seen_message_ids:
        return True
    _seen_message_ids.append(message_id)
    return False


# ==========================================================================
#  GET /health
# ==========================================================================

@app.route("/health", methods=["GET"])
def health():
    """
    Everything you need to see at a glance before a demo:
    is MySQL reachable, is Tesseract installed, is the model trained,
    and are the WhatsApp credentials filled in.
    """
    database_ok, database_message = database.check_connection()
    tesseract_ok, tesseract_message = ocr.check_tesseract()
    metrics = classifier.get_metrics()

    body = {
        "status": "ok" if database_ok else "degraded",
        "flask": "running",
        "mysql": {"ok": database_ok, "detail": database_message,
                  "database": config.MYSQL_DATABASE},
        "tesseract": {"ok": tesseract_ok, "detail": tesseract_message},
        "ml_model": {"loaded": classifier.is_model_available(), **metrics},
        "whatsapp": {"configured": whatsapp.is_configured(),
                     "mode": "live" if whatsapp.is_configured() else "offline"},
    }
    return jsonify(body), (200 if database_ok else 503)


# ==========================================================================
#  GET /webhook  - verification
# ==========================================================================

@app.route("/webhook", methods=["GET"])
def verify():
    body, status = whatsapp.verify_webhook(
        request.args.get("hub.mode"),
        request.args.get("hub.verify_token"),
        request.args.get("hub.challenge"),
    )
    print("[webhook] verification {}".format("passed" if status == 200 else "FAILED"))
    return body, status


# ==========================================================================
#  POST /webhook  - a real message
# ==========================================================================

@app.route("/webhook", methods=["POST"])
def receive():
    """
    The full round trip:

        payload -> parse -> (download photo) -> handler -> send replies

    We answer 200 no matter what happens inside. If we returned an error
    Meta would keep re-sending the same message, and a bug would turn
    into an infinite loop of duplicate expenses.
    """
    payload = request.get_json(silent=True) or {}

    try:
        messages = whatsapp.parse_incoming(payload)
    except Exception as error:
        print("[webhook] could not parse payload:", repr(error))
        return "OK", 200

    for message in messages:
        try:
            if _already_handled(message.get("message_id")):
                print("[webhook] duplicate delivery ignored")
                continue

            sender = message.get("from")
            if not sender:
                continue

            whatsapp.mark_as_read(message.get("message_id"))

            image_path = None
            if message.get("type") in ("image", "document"):
                image_path = whatsapp.download_media(message["media_id"])
                if image_path is None:
                    whatsapp.send_text(sender, ocr.OCR_FAILURE_MESSAGE)
                    continue

            replies = handler.handle_message(
                sender=sender,
                text=message.get("text") or message.get("caption"),
                image_path=image_path,
                profile_name=message.get("profile_name"),
            )

            for reply in replies:
                whatsapp.send_text(sender, reply)

        except Exception as error:
            # One bad message must never take the server down.
            print("[webhook] error while handling a message:", repr(error))

    return "OK", 200


# ==========================================================================
#  Startup checks
# ==========================================================================

def _startup_report():
    print("=" * 60)
    print("  WhatsApp Expense Assistant")
    print("=" * 60)

    database_ok, database_message = database.check_connection()
    print("MySQL      : {}".format(database_message))
    if not database_ok:
        print("             -> run:  python database.py --init")

    tesseract_ok, tesseract_message = ocr.check_tesseract()
    print("Tesseract  : {}".format(tesseract_message))

    if classifier.is_model_available():
        metrics = classifier.get_metrics()
        print("ML model   : loaded (test accuracy {}, real-world {})".format(
            metrics.get("test_accuracy"), metrics.get("holdout_accuracy")))
    else:
        print("ML model   : NOT trained -> run:  python ml/train_model.py")

    if whatsapp.is_configured():
        print("WhatsApp   : live (Cloud API credentials found)")
    else:
        print("WhatsApp   : OFFLINE mode - replies are printed here, not sent.")
        print("             Fill WHATSAPP_ACCESS_TOKEN in .env to go live.")

    print("-" * 60)
    print("Listening on http://{}:{}".format(config.FLASK_HOST, config.FLASK_PORT))
    print("Webhook URL  : <your public https url>/webhook")
    print("Verify token : {}".format(config.WHATSAPP_VERIFY_TOKEN))
    print("=" * 60)


if __name__ == "__main__":
    _startup_report()
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT,
            debug=config.FLASK_DEBUG)
