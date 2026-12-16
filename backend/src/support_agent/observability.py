import os
from support_agent.config import Settings

def setup_tracing(settings:Settings)->None:
    

    """Configure LangSmith tracing from validated settings."""
    api_key = settings.langsmith_api_key

    if not settings.langsmith_tracing or api_key is None:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ.pop("LANGSMITH_API_KEY", None)
        os.environ.pop("LANGSMITH_PROJECT", None)
        return

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
