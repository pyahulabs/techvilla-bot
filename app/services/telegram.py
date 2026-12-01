"""Cliente mínimo de la Bot API de Telegram sobre httpx."""

from typing import Any, Protocol

import httpx

from app.logging_config import get_logger

logger = get_logger(__name__)

# Límite de Telegram para el texto de un mensaje.
TELEGRAM_MAX_MESSAGE_LENGTH = 4096


class MessageSender(Protocol):
    """Lo que el resto de la app necesita de Telegram (facilita usar dobles en tests)."""

    async def send_message(self, chat_id: int, text: str) -> bool: ...


def split_message(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> list[str]:
    """Parte un texto largo en trozos aceptados por Telegram, cortando en saltos de línea."""
    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut])
        remaining = remaining[cut:].lstrip("\n")
    if remaining:
        chunks.append(remaining)
    return chunks


class TelegramClient:
    def __init__(self, http_client: httpx.AsyncClient, bot_token: str, api_base: str) -> None:
        self._http = http_client
        self._base_url = f"{api_base.rstrip('/')}/bot{bot_token}"

    async def _call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = await self._http.post(f"{self._base_url}/{method}", json=payload)
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        if not data.get("ok"):
            raise httpx.HTTPError(f"Telegram respondió ok=false: {data.get('description')}")
        return data

    async def send_message(self, chat_id: int, text: str) -> bool:
        """Envía un mensaje. Nunca lanza excepciones: registra el error y devuelve False.

        Se envía como texto plano (sin parse_mode) para que un asterisco o guion bajo
        generado por el LLM no haga que Telegram rechace el mensaje por Markdown inválido.
        """
        try:
            for chunk in split_message(text):
                await self._call("sendMessage", {"chat_id": chat_id, "text": chunk})
        except httpx.HTTPError as exc:
            # No se loguea la URL: contiene el token del bot.
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            logger.error(
                "telegram_send_failed", chat_id=chat_id, error=type(exc).__name__, status=status
            )
            return False
        return True

    async def set_webhook(self, url: str, secret_token: str) -> dict[str, Any]:
        return await self._call(
            "setWebhook",
            {
                "url": url,
                "secret_token": secret_token,
                "allowed_updates": ["message"],
                "drop_pending_updates": True,
            },
        )

    async def get_webhook_info(self) -> dict[str, Any]:
        return await self._call("getWebhookInfo", {})
