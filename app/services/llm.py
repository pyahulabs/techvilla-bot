"""Cliente del modelo de lenguaje.

Toda la app habla con el LLM a través de `LLMClient`. El proveedor concreto
(Anthropic, OpenAI u offline) se elige por la variable LLM_PROVIDER y queda
encapsulado en `build_chat_model`: cambiar de proveedor no toca el resto del código.
"""

import asyncio
from collections.abc import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool

from app.config import Settings
from app.logging_config import get_logger

logger = get_logger(__name__)


class LLMError(Exception):
    """El LLM no pudo generar una respuesta (timeout, error de red, cuota, etc.)."""


class LLMRefusalError(LLMError):
    """El modelo se negó a responder (stop_reason == "refusal")."""


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Crea el modelo de chat de LangChain según el proveedor configurado."""
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if not settings.anthropic_api_key.get_secret_value():
            raise ValueError("Falta ANTHROPIC_API_KEY (o usá LLM_PROVIDER=offline para la demo).")
        return ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=settings.llm_max_tokens,
            # En modelos con razonamiento adaptativo, effort regula cuánto "piensa":
            # para atención al cliente alcanza con "low" (más rápido y barato).
            effort=settings.llm_effort,
            default_request_timeout=settings.llm_timeout_seconds,
            max_retries=2,
        )
    if settings.llm_provider == "openai":
        # Import diferido: langchain-openai es una dependencia opcional.
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(  # type: ignore[no-any-return]
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=2,
        )
    from app.services.llm_offline import OfflineChatModel

    return OfflineChatModel()


class LLMClient:
    """Fachada sobre cualquier `BaseChatModel` de LangChain."""

    def __init__(self, chat_model: BaseChatModel, timeout_seconds: float = 60.0) -> None:
        self._chat_model = chat_model
        self._timeout = timeout_seconds

    @classmethod
    def from_settings(cls, settings: Settings) -> "LLMClient":
        # Margen extra sobre el timeout del SDK para que los reintentos internos terminen.
        return cls(build_chat_model(settings), timeout_seconds=settings.llm_timeout_seconds * 2)

    async def generate(
        self, messages: Sequence[BaseMessage], tools: Sequence[BaseTool] = ()
    ) -> AIMessage:
        """Devuelve la respuesta del modelo (texto y/o pedidos de tool calls).

        Cualquier falla del proveedor se traduce a `LLMError`, así quien llama no
        depende de las excepciones específicas de cada SDK.
        """
        runnable = self._chat_model.bind_tools(list(tools)) if tools else self._chat_model
        try:
            result = await asyncio.wait_for(runnable.ainvoke(list(messages)), self._timeout)
        except TimeoutError as exc:
            raise LLMError("El LLM no respondió a tiempo") from exc
        except Exception as exc:
            raise LLMError(f"Error del proveedor de LLM: {type(exc).__name__}") from exc

        if not isinstance(result, AIMessage):
            raise LLMError(f"Respuesta inesperada del LLM: {type(result).__name__}")
        if result.response_metadata.get("stop_reason") == "refusal":
            raise LLMRefusalError("El modelo rechazó la solicitud")
        return result
