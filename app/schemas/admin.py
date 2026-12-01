"""Esquemas de respuesta de los endpoints de administración."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ConversationSummary(ORMModel):
    id: int
    telegram_chat_id: int
    user_id: int
    username: str | None
    first_name: str | None
    message_count: int
    created_at: datetime
    last_message_at: datetime
    last_message: str | None


class ConversationList(BaseModel):
    total: int
    items: list[ConversationSummary]


class MessageOut(ORMModel):
    id: int
    role: str
    content: str
    created_at: datetime
    latency_ms: int | None
    meta: dict[str, Any]


class ConversationDetail(BaseModel):
    id: int
    telegram_chat_id: int
    username: str | None
    first_name: str | None
    messages: list[MessageOut]


class Stats(BaseModel):
    users: int
    conversations: int
    messages: int
    messages_last_24h: int
    assistant_replies: int
    avg_latency_ms: float | None
    p95_latency_ms: float | None
    error_rate: float = Field(description="Proporción de respuestas que fallaron (0 a 1).")
    tool_usage: dict[str, int]
    top_sources: dict[str, int]


class ChatRequest(BaseModel):
    chat_id: int = Field(default=1, description="ID de chat simulado.")
    text: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    reply: str
    conversation_id: int
    tools_used: list[str]
    sources: list[str]
    error: bool
