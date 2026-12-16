import pytest 
from pydantic import ValidationError 

from support_agent.config import Settings

BASE = {
    "openai_api_key": "sk-test",
    "qdrant_url": "http://localhost:6333",
    "qdrant_api_key": "qd-test",
}


def make_settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **{**BASE, **overrides})

def test_defaults():
    s=make_settings()
    assert s.llm_model != s.judge_model
    assert s.qdrant_collection == "nova_support_docs"

def test_judge_must_differ_from_generator():
    with pytest.raises(ValidationError):
        make_settings(llm_model="gpt-4o",judge_model="gpt-4o")

def test_thresholds_must_be_ordered():
    with pytest.raises(ValidationError):
        make_settings(crag_lower_threshold=0.8,crag_upper_threshold=0.5)


def test_thresholds_must_be_in_range():
    with pytest.raises(ValidationError):
        make_settings(crag_upper_threshold=1.5)


def test_tracing_requires_key():
    with pytest.raises(ValidationError):
        make_settings(langsmith_tracing=True)
