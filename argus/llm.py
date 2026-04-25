from __future__ import annotations

from langchain_openai import ChatOpenAI

from argus.config import Settings


def build_llm(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(model=settings.model_name, temperature=0.1)

