"""Webhook de Telegram: POST /webhook/telegram."""

import secrets
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Body, Header, HTTPException, status
from pydantic import ValidationError

from app.api.deps import ContainerDep
from app.container import Container
from app.logging_config import get_logger
from app.schemas.telegram import TelegramUpdate
from app.services.chat import ChatService, DuplicateUpdateError, IncomingMessage
from app.services.prompts import ERROR_MESSAGE

logger = get_logger(__name__)
router = APIRouter(tags=["telegram"])

UNSUPPORTED_MESSAGE = "Por ahora solo puedo leer mensajes de texto 🙂 ¿Me escribís tu consulta?"


def to_incoming(update: TelegramUpdate) -> IncomingMessage | None:
    """Convierte un update en un mensaje procesable, o None si hay que ignorarlo."""
    message = update.message
    if message is None or message.from_user is None or message.from_user.is_bot:
        return None
    if message.chat.type != "private":  # el bot atiende solo chats privados
        return None
    return IncomingMessage(
        telegram_user_id=message.from_user.id,
        chat_id=message.chat.id,
        text=message.text or "",
        username=message.from_user.username,
        first_name=message.from_user.first_name,
        update_id=update.update_id,
    )


async def process_message(container: Container, incoming: IncomingMessage) -> None:
    """Genera y envía la respuesta. Corre después de devolver 200 a Telegram.

    Nunca deja escapar excepciones: cualquier error se registra y, si es posible,
    se le avisa al cliente con un mensaje útil.
    """
    if not incoming.text.strip():
        await container.telegram.send_message(incoming.chat_id, UNSUPPORTED_MESSAGE)
        return
    try:
        async with container.session_factory() as session:
            service = ChatService(session, container.llm, container.retriever, container.settings)
            reply = await service.handle(incoming)
    except DuplicateUpdateError:
        logger.info("duplicate_update_ignored", update_id=incoming.update_id)
        return
    except Exception:
        logger.exception("process_message_failed", update_id=incoming.update_id)
        await container.telegram.send_message(incoming.chat_id, ERROR_MESSAGE)
        return
    await container.telegram.send_message(incoming.chat_id, reply.text)


@router.post("/webhook/telegram", status_code=status.HTTP_200_OK)
async def telegram_webhook(
    container: ContainerDep,
    background_tasks: BackgroundTasks,
    payload: Annotated[dict[str, Any], Body()],
    secret_token: Annotated[str | None, Header(alias="X-Telegram-Bot-Api-Secret-Token")] = None,
) -> dict[str, bool]:
    # Telegram manda este header con el valor que pasamos en setWebhook. Sin él,
    # cualquiera que conozca la URL podría hacerse pasar por Telegram.
    expected = container.settings.telegram_webhook_secret.get_secret_value()
    if not expected or not secret_token or not secrets.compare_digest(secret_token, expected):
        logger.warning("webhook_invalid_secret")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Secreto inválido")

    try:
        update = TelegramUpdate.model_validate(payload)
    except ValidationError:
        # Se responde 200 igual: con un error Telegram reintentaría el mismo update para siempre.
        logger.warning("webhook_invalid_payload")
        return {"ok": True}

    incoming = to_incoming(update)
    if incoming is not None:
        # Se responde enseguida y el LLM trabaja en segundo plano: Telegram espera
        # una respuesta rápida y, si tarda, reenvía el update.
        background_tasks.add_task(process_message, container, incoming)
    return {"ok": True}
