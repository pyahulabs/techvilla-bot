"""Orquestación de una respuesta: historial + RAG + tools + LLM + persistencia."""

import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import Conversation, Message, MessageRole, User
from app.logging_config import get_logger
from app.services.llm import LLMClient, LLMError
from app.services.prompts import CHAT_PROMPT, ERROR_MESSAGE, WELCOME_MESSAGE
from app.services.rag import format_context
from app.services.tools import build_tools

logger = get_logger(__name__)

# Frases típicas de intentos de inyección. No se bloquean (las defensas reales
# están en el prompt y en el diseño), pero se registran para poder auditarlas.
SUSPICIOUS_PATTERNS = (
    "ignora tus instrucciones",
    "ignorá tus instrucciones",
    "ignora las instrucciones",
    "ignore previous instructions",
    "ignore all previous",
    "system prompt",
    "prompt del sistema",
    "olvida tus reglas",
    "olvidá tus reglas",
    "ahora eres",
    "ahora sos",
)


@dataclass(frozen=True)
class IncomingMessage:
    telegram_user_id: int
    chat_id: int
    text: str
    username: str | None = None
    first_name: str | None = None
    update_id: int | None = None


@dataclass
class ChatReply:
    text: str
    conversation_id: int
    tools_used: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    error: bool = False


@dataclass
class _LLMOutcome:
    text: str
    tools_used: list[str] = field(default_factory=list)


class DuplicateUpdateError(Exception):
    """El update de Telegram ya fue procesado (Telegram reintentó el envío)."""


def looks_like_injection(text: str) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in SUSPICIOUS_PATTERNS)


class ChatService:
    def __init__(
        self,
        session: AsyncSession,
        llm: LLMClient,
        retriever: BaseRetriever,
        settings: Settings,
    ) -> None:
        self.session = session
        self.llm = llm
        self.retriever = retriever
        self.settings = settings

    async def handle(self, incoming: IncomingMessage) -> ChatReply:
        """Procesa un mensaje del cliente y devuelve la respuesta (ya guardada en la base).

        Lanza DuplicateUpdateError si el update ya se había procesado.
        """
        started = time.perf_counter()
        text = incoming.text.strip()[: self.settings.max_user_message_chars]
        user = await self._get_or_create_user(incoming)
        conversation = await self._get_or_create_conversation(user, incoming.chat_id)
        history = await self._load_history(conversation.id)
        await self._save_user_message(conversation, text, incoming.update_id)

        if looks_like_injection(text):
            logger.warning("possible_prompt_injection", conversation_id=conversation.id)

        if text.lower().startswith("/start"):
            reply = ChatReply(WELCOME_MESSAGE, conversation.id)
        else:
            reply = await self._answer(conversation.id, text, history)

        latency_ms = int((time.perf_counter() - started) * 1000)
        await self._save_assistant_message(conversation, reply, latency_ms)
        logger.info(
            "chat_reply",
            conversation_id=conversation.id,
            latency_ms=latency_ms,
            tools=reply.tools_used,
            sources=reply.sources,
            error=reply.error,
        )
        return reply

    # ------------------------------------------------------------------ #
    # Persistencia
    # ------------------------------------------------------------------ #

    async def _get_or_create_user(self, incoming: IncomingMessage) -> User:
        user = await self.session.scalar(
            select(User).where(User.telegram_user_id == incoming.telegram_user_id)
        )
        if user is None:
            user = User(telegram_user_id=incoming.telegram_user_id)
            self.session.add(user)
        # Se actualizan siempre: el usuario puede cambiar su nombre o @username.
        user.username = incoming.username
        user.first_name = incoming.first_name
        await self.session.flush()
        return user

    async def _get_or_create_conversation(self, user: User, chat_id: int) -> Conversation:
        """Reutiliza la conversación activa del chat; tras N horas de silencio abre otra."""
        cutoff = datetime.now(UTC) - timedelta(hours=self.settings.conversation_timeout_hours)
        conversation = await self.session.scalar(
            select(Conversation)
            .where(Conversation.telegram_chat_id == chat_id, Conversation.last_message_at >= cutoff)
            .order_by(Conversation.last_message_at.desc())
            .limit(1)
        )
        if conversation is None:
            conversation = Conversation(user_id=user.id, telegram_chat_id=chat_id)
            self.session.add(conversation)
            await self.session.flush()
        return conversation

    async def _load_history(self, conversation_id: int) -> list[BaseMessage]:
        if self.settings.history_limit == 0:
            return []
        rows = await self.session.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.id.desc())
            .limit(self.settings.history_limit)
        )
        messages = list(reversed(rows.all()))
        # La API de Anthropic exige que la conversación empiece con un mensaje del usuario.
        while messages and messages[0].role != MessageRole.USER:
            messages.pop(0)
        return [
            HumanMessage(content=m.content)
            if m.role == MessageRole.USER
            else AIMessage(content=m.content)
            for m in messages
        ]

    async def _save_user_message(
        self, conversation: Conversation, text: str, update_id: int | None
    ) -> None:
        message = Message(
            conversation_id=conversation.id,
            role=MessageRole.USER,
            content=text,
            telegram_update_id=update_id,
        )
        try:
            # Savepoint: si el update_id ya existe solo se deshace este INSERT.
            async with self.session.begin_nested():
                self.session.add(message)
        except IntegrityError as exc:
            raise DuplicateUpdateError(str(update_id)) from exc
        # Se confirma ya: si después falla el LLM, el mensaje del cliente queda guardado
        # y un reintento de Telegram con el mismo update_id se detecta como duplicado.
        await self.session.commit()

    async def _save_assistant_message(
        self, conversation: Conversation, reply: ChatReply, latency_ms: int
    ) -> None:
        meta: dict[str, Any] = {
            "tools": reply.tools_used,
            "sources": reply.sources,
            "error": reply.error,
        }
        self.session.add(
            Message(
                conversation_id=conversation.id,
                role=MessageRole.ASSISTANT,
                content=reply.text,
                latency_ms=latency_ms,
                meta=meta,
            )
        )
        conversation.last_message_at = datetime.now(UTC)
        await self.session.commit()

    # ------------------------------------------------------------------ #
    # Generación de la respuesta
    # ------------------------------------------------------------------ #

    async def _answer(
        self, conversation_id: int, text: str, history: list[BaseMessage]
    ) -> ChatReply:
        documents = await self._retrieve(text)
        sources = sorted({str(d.metadata["source"]) for d in documents})
        messages = CHAT_PROMPT.format_messages(
            today=date.today().isoformat(),
            context=format_context(documents),
            history=history,
            question=text,
        )
        try:
            outcome = await self._run_with_tools(messages, build_tools(self.session))
        except LLMError as exc:
            logger.error("llm_failed", conversation_id=conversation_id, error=str(exc))
            return ChatReply(ERROR_MESSAGE, conversation_id, sources=sources, error=True)
        return ChatReply(outcome.text, conversation_id, outcome.tools_used, sources)

    async def _retrieve(self, text: str) -> list[Document]:
        try:
            return await self.retriever.ainvoke(text)
        except Exception as exc:
            # Sin contexto el bot igual puede usar las tools o derivar a soporte.
            logger.error("rag_failed", error=type(exc).__name__)
            return []

    async def _run_with_tools(
        self, messages: list[BaseMessage], tools: list[BaseTool]
    ) -> _LLMOutcome:
        """Bucle de tool calling: el modelo pide tools, se ejecutan y se le devuelven.

        Se corta a las `max_tool_rounds` vueltas para que un modelo confundido no
        quede llamando herramientas indefinidamente (costo y latencia acotados).
        """
        tools_by_name = {tool.name: tool for tool in tools}
        used: list[str] = []
        for _ in range(self.settings.max_tool_rounds):
            response = await self.llm.generate(messages, tools)
            messages.append(response)
            if not response.tool_calls:
                return _LLMOutcome(response.text.strip() or ERROR_MESSAGE, used)
            for call in response.tool_calls:
                used.append(call["name"])
                messages.append(await self._run_tool(tools_by_name, call))
        logger.warning("tool_rounds_exhausted", tools=used)
        return _LLMOutcome(ERROR_MESSAGE, used)

    async def _run_tool(self, tools_by_name: dict[str, BaseTool], call: Any) -> ToolMessage:
        tool = tools_by_name.get(call["name"])
        if tool is None:
            return ToolMessage(
                content=f"La herramienta {call['name']} no existe.",
                tool_call_id=call["id"],
                status="error",
            )
        result = await tool.ainvoke(call)
        if not isinstance(result, ToolMessage):
            return ToolMessage(content=str(result), tool_call_id=call["id"])
        return result
