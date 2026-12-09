"""
services/whatsapp.py
====================
Everything that talks to Meta's WhatsApp Cloud API.

Three jobs:

    1. verify_webhook()   - the one-time handshake that proves the URL is ours
    2. parse_incoming()   - dig the useful bits out of Meta's nested JSON
    3. send_text() / download_media() - talk back to the user

Only the `requests` library is used. The Cloud API is plain HTTPS with a
Bearer token, so no SDK is needed.

OFFLINE MODE
------------
If WHATSAPP_ACCESS_TOKEN is missing (or still the placeholder from
.env.example) the module switches to "offline mode": messages are printed
to the terminal instead of being sent. That is what lets you demo and
test the whole project without a Meta developer account.
"""

import json
import os
import time

import requests

import config

# Meta rejects text messages longer than this.
MAX_MESSAGE_LENGTH = 4000

PLACEHOLDER_VALUES = {
    "", "paste_your_temporary_or_permanent_token_here",
    "TEST_TOKEN_NOT_REAL", "your_token_here", "123456789012345",
    "000000000000000",
}


def is_configured():
    """True only when a real token AND phone number id are present."""
    return (config.WHATSAPP_ACCESS_TOKEN not in PLACEHOLDER_VALUES
            and config.WHATSAPP_PHONE_NUMBER_ID not in PLACEHOLDER_VALUES)


def _headers(json_body=True):
    headers = {"Authorization": "Bearer " + config.WHATSAPP_ACCESS_TOKEN}
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


# ==========================================================================
#  1. Webhook verification (the GET request Meta sends once)
# ==========================================================================

def verify_webhook(mode, token, challenge):
    """
    Meta sends ?hub.mode=subscribe&hub.verify_token=...&hub.challenge=...

    If the token matches the one in our .env we must echo the challenge
    back as plain text. Anything else means someone else is poking at our
    URL, and we refuse.

    Returns (body, status_code).
    """
    if mode == "subscribe" and token == config.WHATSAPP_VERIFY_TOKEN:
        return (challenge or ""), 200
    return "Verification failed", 403


# ==========================================================================
#  2. Reading the incoming webhook payload
# ==========================================================================

def parse_incoming(payload):
    """
    Meta's JSON is deeply nested:

        entry -> changes -> value -> messages -> [ the actual message ]

    This function flattens it into a simple list of dictionaries:

        [{"message_id": "wamid...", "from": "919000000001",
          "profile_name": "Aditya", "type": "text",
          "text": "Spent 450 on dinner", "media_id": None,
          "timestamp": 1756...}]

    Delivery receipts ("statuses") are ignored - they are not messages.
    """
    messages = []
    if not isinstance(payload, dict):
        return messages

    for entry in payload.get("entry", []) or []:
        for change in entry.get("changes", []) or []:
            value = change.get("value", {}) or {}

            # Map phone number -> WhatsApp profile name, when Meta sends it.
            names = {}
            for contact in value.get("contacts", []) or []:
                names[contact.get("wa_id")] = \
                    (contact.get("profile") or {}).get("name")

            for message in value.get("messages", []) or []:
                message_type = message.get("type")
                sender = message.get("from")

                parsed = {
                    "message_id": message.get("id"),
                    "from": sender,
                    "profile_name": names.get(sender),
                    "type": message_type,
                    "timestamp": message.get("timestamp"),
                    "text": None,
                    "media_id": None,
                    "caption": None,
                }

                if message_type == "text":
                    parsed["text"] = (message.get("text") or {}).get("body", "")

                elif message_type in ("image", "document"):
                    media = message.get(message_type) or {}
                    parsed["media_id"] = media.get("id")
                    parsed["caption"] = media.get("caption")
                    parsed["mime_type"] = media.get("mime_type")

                elif message_type == "interactive":
                    # Button / list replies, if you ever add them.
                    interactive = message.get("interactive") or {}
                    reply = (interactive.get("button_reply")
                             or interactive.get("list_reply") or {})
                    parsed["text"] = reply.get("title")

                messages.append(parsed)

    return messages


# ==========================================================================
#  3. Sending a reply
# ==========================================================================

def _split_long_message(text):
    """WhatsApp refuses very long texts, so cut on line breaks."""
    if len(text) <= MAX_MESSAGE_LENGTH:
        return [text]

    chunks, current = [], ""
    for line in text.split("\n"):
        if len(current) + len(line) + 1 > MAX_MESSAGE_LENGTH:
            chunks.append(current.rstrip())
            current = ""
        current += line + "\n"
    if current.strip():
        chunks.append(current.rstrip())
    return chunks


def send_text(to, message):
    """
    Send a plain text WhatsApp message.
    Returns True when Meta accepted it (or when we are offline).
    """
    if not message:
        return False

    if not is_configured():
        print("\n" + "-" * 58)
        print("[whatsapp OFFLINE] would send to {}:".format(to))
        print(message)
        print("-" * 58 + "\n")
        return True

    url = "{}/{}/messages".format(config.GRAPH_API_BASE,
                                  config.WHATSAPP_PHONE_NUMBER_ID)
    all_sent = True

    for chunk in _split_long_message(message):
        body = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to,
            "type": "text",
            "text": {"preview_url": False, "body": chunk},
        }
        try:
            response = requests.post(url, headers=_headers(),
                                     data=json.dumps(body), timeout=20)
            if response.status_code >= 400:
                # Never crash the webhook because Meta had a bad minute.
                print("[whatsapp] send failed {}: {}".format(
                    response.status_code, response.text[:300]))
                all_sent = False
        except requests.RequestException as error:
            print("[whatsapp] network error while sending:", error)
            all_sent = False

    return all_sent


def mark_as_read(message_id):
    """Show the blue ticks. Purely cosmetic, failures are ignored."""
    if not is_configured() or not message_id:
        return False
    url = "{}/{}/messages".format(config.GRAPH_API_BASE,
                                  config.WHATSAPP_PHONE_NUMBER_ID)
    body = {"messaging_product": "whatsapp", "status": "read",
            "message_id": message_id}
    try:
        requests.post(url, headers=_headers(), data=json.dumps(body), timeout=10)
        return True
    except requests.RequestException:
        return False


# ==========================================================================
#  4. Downloading a receipt photo
# ==========================================================================

def download_media(media_id, folder=None):
    """
    Fetching a photo takes TWO requests:

        1. GET /{media_id}          -> gives a temporary download URL
        2. GET that URL             -> gives the actual bytes
                                       (the Bearer token is needed again)

    The file is saved into uploads/ and the path is returned, or None on
    failure.
    """
    if not media_id:
        return None
    if not is_configured():
        print("[whatsapp OFFLINE] cannot download media", media_id)
        return None

    folder = folder or config.UPLOAD_FOLDER
    os.makedirs(folder, exist_ok=True)

    try:
        # Step 1 - ask Meta where the file lives.
        lookup = requests.get(
            "{}/{}".format(config.GRAPH_API_BASE, media_id),
            headers=_headers(json_body=False), timeout=20,
        )
        if lookup.status_code >= 400:
            print("[whatsapp] media lookup failed:", lookup.text[:300])
            return None

        info = lookup.json()
        media_url = info.get("url")
        mime_type = info.get("mime_type", "image/jpeg")
        if not media_url:
            return None

        # Step 2 - download the bytes.
        download = requests.get(media_url, headers=_headers(json_body=False),
                                timeout=60)
        if download.status_code >= 400:
            print("[whatsapp] media download failed:", download.status_code)
            return None

        extension = {"image/jpeg": ".jpg", "image/png": ".png",
                     "image/webp": ".webp", "application/pdf": ".pdf"
                     }.get(mime_type, ".jpg")

        file_name = "receipt_{}_{}{}".format(int(time.time()),
                                             str(media_id)[-8:], extension)
        path = os.path.join(folder, file_name)
        with open(path, "wb") as handle:
            handle.write(download.content)

        return path

    except requests.RequestException as error:
        print("[whatsapp] network error while downloading media:", error)
        return None
    except (ValueError, OSError) as error:
        print("[whatsapp] could not save media:", error)
        return None
