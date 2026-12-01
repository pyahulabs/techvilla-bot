"""Endpoints de administración, protegidos con el header X-API-Key."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import Integer, cast, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import ContainerDep, require_admin
from app.db.models import Conversation, Message, MessageRole, User
from app.db.session import get_session
from app.schemas.admin import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationList,
    ConversationSummary,
    MessageOut,
    Stats,
)
from app.services.chat import ChatService, IncomingMessage

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])
SessionDep = Annotated[AsyncSession, Depends(get_session)]


@router.get("/conversations", response_model=ConversationList)
async def list_conversations(
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ConversationList:
    message_count = (
        select(func.count(Message.id))
        .where(Message.conversation_id == Conversation.id)
        .correlate(Conversation)
        .scalar_subquery()
    )
    last_message = (
        select(Message.content)
        .where(Message.conversation_id == Conversation.id)
        .order_by(Message.id.desc())
        .limit(1)
        .correlate(Conversation)
        .scalar_subquery()
    )
    stmt = (
        select(Conversation, User.username, User.first_name, message_count, last_message)
        .join(User, User.id == Conversation.user_id)
        .order_by(Conversation.last_message_at.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = (await session.execute(stmt)).tuples().all()
    total = await session.scalar(select(func.count(Conversation.id))) or 0
    items = [
        ConversationSummary(
            id=conv.id,
            telegram_chat_id=conv.telegram_chat_id,
            user_id=conv.user_id,
            username=username,
            first_name=first_name,
            message_count=count,
            created_at=conv.created_at,
            last_message_at=conv.last_message_at,
            last_message=last,
        )
        for conv, username, first_name, count, last in rows
    ]
    return ConversationList(total=total, items=items)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(conversation_id: int, session: SessionDep) -> ConversationDetail:
    conversation = await session.scalar(
        select(Conversation)
        .where(Conversation.id == conversation_id)
        .options(selectinload(Conversation.messages), selectinload(Conversation.user))
    )
    if conversation is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Conversación no encontrada")
    return ConversationDetail(
        id=conversation.id,
        telegram_chat_id=conversation.telegram_chat_id,
        username=conversation.user.username,
        first_name=conversation.user.first_name,
        messages=[MessageOut.model_validate(m) for m in conversation.messages],
    )


# Uso de tools y fuentes: se "desarma" el array JSONB de cada respuesta y se cuenta.
TOOL_USAGE_SQL = text(
    """
    SELECT item, count(*) FROM messages, jsonb_array_elements_text(meta -> :key) AS item
    WHERE role = 'assistant' GROUP BY item ORDER BY count(*) DESC LIMIT 10
    """
)


async def _count_json_items(session: AsyncSession, key: str) -> dict[str, int]:
    rows = await session.execute(TOOL_USAGE_SQL, {"key": key})
    return {str(item): int(count) for item, count in rows.tuples()}


@router.get("/stats", response_model=Stats)
async def stats(session: SessionDep) -> Stats:
    is_assistant = Message.role == MessageRole.ASSISTANT
    is_error = cast(Message.meta["error"].astext == "true", Integer)
    row = (
        await session.execute(
            select(
                select(func.count(User.id)).scalar_subquery(),
                select(func.count(Conversation.id)).scalar_subquery(),
                func.count(Message.id),
                func.count(Message.id).filter(
                    Message.created_at >= func.now() - text("interval '24 hours'")
                ),
                func.count(Message.id).filter(is_assistant),
                func.avg(Message.latency_ms).filter(is_assistant),
                func.percentile_cont(0.95).within_group(Message.latency_ms).filter(is_assistant),
                func.coalesce(func.sum(is_error).filter(is_assistant), 0),
            )
        )
    ).one()
    users, conversations, messages, last_24h, replies, avg_latency, p95, errors = row
    return Stats(
        users=users,
        conversations=conversations,
        messages=messages,
        messages_last_24h=last_24h,
        assistant_replies=replies,
        avg_latency_ms=round(float(avg_latency), 1) if avg_latency is not None else None,
        p95_latency_ms=round(float(p95), 1) if p95 is not None else None,
        error_rate=round(errors / replies, 3) if replies else 0.0,
        tool_usage=await _count_json_items(session, "tools"),
        top_sources=await _count_json_items(session, "sources"),
    )


@router.post("/chat", response_model=ChatResponse)
async def chat_preview(
    body: ChatRequest, session: SessionDep, container: ContainerDep
) -> ChatResponse:
    """Prueba el bot sin Telegram: misma lógica que el webhook, respuesta en el body."""
    service = ChatService(session, container.llm, container.retriever, container.settings)
    reply = await service.handle(
        IncomingMessage(
            telegram_user_id=body.chat_id, chat_id=body.chat_id, text=body.text, first_name="Admin"
        )
    )
    return ChatResponse(
        reply=reply.text,
        conversation_id=reply.conversation_id,
        tools_used=reply.tools_used,
        sources=reply.sources,
        error=reply.error,
    )
