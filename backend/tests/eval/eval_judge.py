from langchain_openai import ChatOpenAI
from deepeval.models import DeepEvalBaseLLM


class LangChainJudge(DeepEvalBaseLLM):
    def __init__(self, chat_model):
        self.m = chat_model

    def load_model(self):
        return self.m

    def generate(self, prompt: str, schema=None) -> str:
        return self.m.invoke(prompt).content

    async def a_generate(self, prompt: str, schema=None) -> str:
        return (await self.m.ainvoke(prompt)).content

    def get_model_name(self) -> str:
        return "langchain-judge"


def build_judge() -> LangChainJudge:
    return LangChainJudge(ChatOpenAI(model="gpt-4o", temperature=0))


JUDGE = build_judge()
