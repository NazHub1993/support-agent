from functools import lru_cache
from langchain_openai import ChatOpenAI
from support_agent.config import get_settings


@lru_cache
def get_llm()->ChatOpenAI:
    settings=get_settings()
    
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key.get_secret_value(),
        temperature=0,
        max_tokens=500
    )



