"""Modelo de chat offline, basado en reglas, para demos y desarrollo sin API key.

No es "inteligente": detecta intenciones con expresiones regulares, decide si
llamar a una tool y, si no, responde con el fragmento más relevante del RAG.
Sirve para levantar todo el sistema (webhook, base, RAG, tools) sin pagar un LLM.
"""

import json
import re
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

ORDER_CODE_RE = re.compile(r"\bTV-?\d{4}\b", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
STOCK_RE = re.compile(
    r"(?:stock|disponibles?|disponibilidad|quedan?)\s+"
    r"(?:de\s+|del\s+|de la\s+|el\s+|la\s+|los\s+|las\s+|algún\s+|alguna\s+|un\s+|una\s+)*"
    r"(?P<product>[\w\s\-\"]+)",
    re.IGNORECASE,
)
DOC_RE = re.compile(r"<documento\s[^>]*>\s*(?P<body>.*?)\s*</documento>", re.DOTALL)


def _tool_call(name: str, args: dict[str, Any]) -> AIMessage:
    call_id = f"offline_{uuid.uuid4().hex[:8]}"
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _gs(amount: int) -> str:
    return "Gs. " + f"{amount:,}".replace(",", ".")


def _format_order(data: dict[str, Any]) -> str:
    lines = [f"Pedido {data['codigo']}: {data['estado']}. {data['descripcion_estado']}"]
    if data.get("transportadora"):
        lines.append(f"Transportadora: {data['transportadora']} ({data['numero_seguimiento']}).")
    if data.get("entrega_estimada"):
        lines.append(f"Entrega estimada: {data['entrega_estimada']}.")
    items = ", ".join(f"{p['cantidad']} x {p['nombre']}" for p in data["productos"])
    lines.append(f"Productos: {items}.")
    return "\n".join(lines)


def _format_stock(data: dict[str, Any]) -> str:
    lines = ["Esto es lo que encontré en el catálogo:"]
    for p in data["resultados"]:
        stock = f"{p['stock']} en stock" if p["disponible"] else "sin stock por ahora"
        lines.append(f"• {p['nombre']}: {_gs(p['precio_gs'])}, {stock}")
    return "\n".join(lines)


def _format_tool_result(raw: str) -> str:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if "codigo" in data:
        return _format_order(data)
    if "resultados" in data:
        return _format_stock(data)
    return str(data.get("mensaje", raw))


class OfflineChatModel(BaseChatModel):
    """Implementa la interfaz de LangChain para poder reemplazar a un LLM real."""

    @property
    def _llm_type(self) -> str:
        return "offline-rules"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        # Conoce de antemano las tools de TechVilla, así que no necesita sus esquemas.
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._respond(messages))])

    def _respond(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(content=_format_tool_result(str(last.content)))

        question = str(last.content) if isinstance(last, HumanMessage) else ""
        decision = self._maybe_call_tool(question)
        if decision is not None:
            return decision

        system = next((m for m in messages if isinstance(m, SystemMessage)), None)
        match = DOC_RE.search(str(system.content)) if system else None
        if match:
            return AIMessage(content=f"Según la información de TechVilla:\n\n{match['body']}")
        return AIMessage(
            content="No tengo esa información. Podés escribirnos a soporte@techvilla.com.py "
            "y un asesor te responde."
        )

    def _maybe_call_tool(self, question: str) -> AIMessage | None:
        code = ORDER_CODE_RE.search(question)
        if code:
            email = EMAIL_RE.search(question)
            if not email:
                return AIMessage(
                    content="Para consultar el pedido necesito también el correo con el que "
                    "hiciste la compra."
                )
            return _tool_call(
                "consultar_pedido", {"codigo_pedido": code.group(0), "email": email.group(0)}
            )
        stock = STOCK_RE.search(question)
        if stock:
            product = stock["product"].strip(' "-')
            if product:
                return _tool_call("consultar_stock", {"producto": product})
        return None
