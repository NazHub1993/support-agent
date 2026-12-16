import pytest

from support_agent.config import Settings

BASE = {
    "openai_api_key": "sk-test",
    "pinecone_api_key": "pc-test",
}


@pytest.fixture
def make_settings():
    def _make(**overrides):
        return Settings(_env_file=None, **{**BASE, **overrides})

    return _make
