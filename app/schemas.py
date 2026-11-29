from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=10_000)


class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    target_language: str = Field(min_length=1, max_length=50)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)


class TranslationResponse(BaseModel):
    translation: str
    target_language: str
    model: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)
    session_id: str = Field(
        default_factory=lambda: uuid4().hex,
        min_length=1,
        max_length=128,
    )


class SourceReference(BaseModel):
    title: str
    source: str
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    model: str
    sources: list[SourceReference] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app: str
    version: str
    model: str
    deepseek_configured: bool
    langsmith_enabled: bool
    knowledge_file_exists: bool
