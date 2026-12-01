"""Tools que el LLM puede invocar para consultar datos reales de la base.

Las funciones `consultar_pedido` y `consultar_stock` son async comunes (fáciles
de testear). `build_tools` las envuelve como tools de LangChain atadas a la
sesión de base de datos del mensaje que se está procesando.

Todas son de solo lectura: aunque un usuario logre manipular al modelo, lo
peor que puede hacer es consultar datos, nunca modificarlos.
"""

import json
import re
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import Order, OrderItem, OrderStatus, Product

ORDER_CODE_RE = re.compile(r"^TV-?(\d{4,6})$", re.IGNORECASE)
MAX_STOCK_RESULTS = 5

STATUS_DESCRIPTIONS = {
    OrderStatus.PENDING: "Recibimos el pedido y estamos esperando la confirmación del pago.",
    OrderStatus.PAID: "El pago está confirmado y estamos preparando el paquete.",
    OrderStatus.SHIPPED: "El pedido está en camino.",
    OrderStatus.DELIVERED: "El pedido fue entregado.",
    OrderStatus.CANCELLED: "El pedido fue cancelado.",
}

# Misma respuesta si el pedido no existe o si el correo no coincide: así no se
# puede usar el bot para averiguar qué códigos de pedido existen.
ORDER_NOT_FOUND = {
    "mensaje": "No encontramos un pedido con ese código y correo. "
    "Verificá los datos (el código tiene el formato TV-1234)."
}


def normalize_order_code(raw: str) -> str | None:
    match = ORDER_CODE_RE.match(raw.strip())
    return f"TV-{match.group(1)}" if match else None


async def consultar_pedido(session: AsyncSession, codigo_pedido: str, email: str) -> dict[str, Any]:
    """Estado de un pedido, verificando que el correo coincida con el del comprador."""
    code = normalize_order_code(codigo_pedido)
    if code is None:
        return {"mensaje": "El código de pedido no es válido. Tiene el formato TV-1234."}

    stmt = (
        select(Order)
        .where(Order.code == code)
        .options(selectinload(Order.items).selectinload(OrderItem.product))
    )
    order = await session.scalar(stmt)
    if order is None or order.customer_email.lower() != email.strip().lower():
        return ORDER_NOT_FOUND

    return {
        "codigo": order.code,
        "cliente": order.customer_name.split()[0],
        "estado": order.status.value,
        "descripcion_estado": STATUS_DESCRIPTIONS[order.status],
        "fecha_compra": order.created_at.date().isoformat(),
        "entrega_estimada": (
            order.estimated_delivery.isoformat() if order.estimated_delivery else None
        ),
        "transportadora": order.carrier,
        "numero_seguimiento": order.tracking_number,
        "productos": [
            {"nombre": item.product.name, "cantidad": item.quantity} for item in order.items
        ],
    }


async def consultar_stock(session: AsyncSession, producto: str) -> dict[str, Any]:
    """Busca productos por nombre o SKU y devuelve precio y unidades disponibles."""
    words = [w for w in re.findall(r"[\w\-]+", producto.lower()) if len(w) > 1][:6]
    if not words:
        return {"mensaje": "Indicá el nombre o el modelo del producto que buscás."}

    # Todas las palabras deben aparecer en el nombre o en el SKU. `contains` con
    # autoescape evita que un "%" o "_" del usuario se interprete como comodín.
    conditions = [
        func.lower(Product.name).contains(w, autoescape=True)
        | func.lower(Product.sku).contains(w, autoescape=True)
        for w in words
    ]
    stmt = select(Product).where(and_(*conditions)).order_by(Product.name).limit(MAX_STOCK_RESULTS)
    products = (await session.scalars(stmt)).all()
    if not products:
        return {"mensaje": f"No encontramos productos que coincidan con '{producto}'."}

    return {
        "resultados": [
            {
                "sku": p.sku,
                "nombre": p.name,
                "precio_gs": int(p.price),
                "stock": p.stock,
                "disponible": p.stock > 0,
            }
            for p in products
        ]
    }


# --------------------------------------------------------------------------- #
# Adaptadores para LangChain
# --------------------------------------------------------------------------- #


class ConsultarPedidoInput(BaseModel):
    codigo_pedido: str = Field(description="Código del pedido, con formato TV-1234.", max_length=20)
    email: str = Field(description="Correo electrónico usado en la compra.", max_length=254)


class ConsultarStockInput(BaseModel):
    producto: str = Field(
        description="Nombre, marca, modelo o SKU del producto a buscar.", max_length=100
    )


def build_tools(session: AsyncSession) -> list[BaseTool]:
    async def _pedido(codigo_pedido: str, email: str) -> str:
        return json.dumps(await consultar_pedido(session, codigo_pedido, email), ensure_ascii=False)

    async def _stock(producto: str) -> str:
        return json.dumps(await consultar_stock(session, producto), ensure_ascii=False)

    return [
        StructuredTool.from_function(
            coroutine=_pedido,
            name="consultar_pedido",
            description=(
                "Consulta el estado, la fecha estimada de entrega y el seguimiento de un pedido. "
                "Requiere el código del pedido y el correo del comprador; si el cliente no dio "
                "alguno de los dos, pedíselo antes de usar esta herramienta."
            ),
            args_schema=ConsultarPedidoInput,
            handle_tool_error=True,
            handle_validation_error=True,
        ),
        StructuredTool.from_function(
            coroutine=_stock,
            name="consultar_stock",
            description=(
                "Busca productos del catálogo por nombre, marca, modelo o SKU y devuelve precio "
                "en guaraníes y unidades en stock. Usala siempre que pregunten por disponibilidad "
                "o precio de un producto."
            ),
            args_schema=ConsultarStockInput,
            handle_tool_error=True,
            handle_validation_error=True,
        ),
    ]
