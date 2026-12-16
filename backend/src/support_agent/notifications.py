import logging

import requests

from support_agent.config import get_settings
settings=get_settings()

telegram_bot_token=settings.telegram_bot_token
telegram_chat_id=settings.telegram_chat_id

logger = logging.getLogger(__name__)


def send_telegram_message(text:str)->bool:
    """Send a message to the support chat. Returns True only if Telegram accepted it."""
    url = f"https://api.telegram.org/bot{telegram_bot_token}/sendMessage"
    try:
        response=requests.post(
            url,
            json={"chat_id": telegram_chat_id, "text": text[:4000]},
            timeout=10
        )
    except requests.RequestException as e:
        # Log the error type only: the exception text can contain the URL, which holds the token.
        logger.error("Telegram request failed: %s", type(e).__name__)
        return False

    if not response.ok:
        description = response.json().get("description", "") if response.content else ""
        logger.error("Telegram rejected the message: %s %s", response.status_code, description)
        return False

    return True
