import requests

from support_agent.config import get_settings
settings=get_settings()

telegram_bot_token=settings.telegram_bot_token
telegram_chat_id=settings.telegram_chat_id


def send_telegram_message(text:str)->bool:
    url = f"https://api.telegram.org/bot{telegram_bot_token}/sendMessage"
    try:
        response=requests.post(
            url,
            json={"chat_id": telegram_chat_id, "text": text[:4000]},
            timeout=10
        )
        print("Message Sent")
        return response.ok 
    except Exception as e:
        return False



