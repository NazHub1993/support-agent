import logging
import sys

from support_agent.notifications import send_telegram_message

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

if send_telegram_message("Hello, there. Your bot works!!!"):
    print("Message sent: check your Telegram chat.")
else:
    print("Message NOT sent: see the error above.")
    sys.exit(1)
