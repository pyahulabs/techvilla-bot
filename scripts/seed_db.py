"""Carga productos y pedidos de ejemplo. Es idempotente: se puede correr varias veces.

Uso: python -m scripts.seed_db
"""

import asyncio
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Order, OrderItem, OrderStatus, Product
from app.db.session import create_engine, create_session_factory
from app.logging_config import configure_logging, get_logger

logger = get_logger(__name__)

# sku, nombre, categoría, precio (Gs.), stock
PRODUCTS: list[tuple[str, str, str, int, int]] = [
    ("CEL-SAM-A55", "Samsung Galaxy A55 128GB", "Celulares", 3_290_000, 14),
    ("CEL-SAM-S24", "Samsung Galaxy S24 256GB", "Celulares", 6_990_000, 3),
    ("CEL-APL-I15", "Apple iPhone 15 128GB", "Celulares", 7_450_000, 0),
    ("CEL-APL-I16", "Apple iPhone 16 128GB", "Celulares", 8_690_000, 5),
    ("CEL-MOT-G84", "Motorola Moto G84 256GB", "Celulares", 2_190_000, 22),
    ("CEL-XIA-RN13", "Xiaomi Redmi Note 13 128GB", "Celulares", 1_690_000, 31),
    ("NB-LEN-IP3", "Notebook Lenovo IdeaPad 3 Ryzen 5 16GB", "Notebooks", 4_890_000, 7),
    ("NB-ASU-TUF", "Notebook Asus TUF Gaming F15 RTX 4050", "Notebooks", 8_990_000, 2),
    ("NB-APL-MBA", "Apple MacBook Air M3 13 pulgadas", "Notebooks", 10_900_000, 0),
    ("TV-SAM-55", "Smart TV Samsung 55 pulgadas Crystal UHD 4K", "Televisores", 3_990_000, 9),
    ("TV-LG-65", "Smart TV LG 65 pulgadas OLED evo", "Televisores", 15_490_000, 1),
    ("AUD-JBL-T520", "Auriculares JBL Tune 520BT", "Audio", 390_000, 40),
    ("AUD-SON-XM5", "Auriculares Sony WH-1000XM5", "Audio", 2_890_000, 4),
    ("AUD-APL-APP2", "Apple AirPods Pro 2", "Audio", 2_150_000, 0),
    ("GAM-SON-PS5", "Consola PlayStation 5 Slim", "Gaming", 4_690_000, 6),
    ("GAM-NIN-SW", "Consola Nintendo Switch OLED", "Gaming", 2_790_000, 8),
    ("ACC-SAM-25W", "Cargador Samsung 25W USB-C", "Accesorios", 150_000, 60),
    ("ACC-ANK-PB", "Power bank Anker 20000mAh", "Accesorios", 290_000, 18),
]

# código, cliente, correo, estado, días desde la compra, transportadora, seguimiento,
# entrega estimada (días desde hoy), [(sku, cantidad)]
ORDERS = [
    ("TV-1001", "Ana Benítez", "ana@example.com", OrderStatus.SHIPPED, 2,
     "AEX", "AEX-883421", 2, [("CEL-SAM-A55", 1), ("ACC-SAM-25W", 1)]),
    ("TV-1002", "Carlos Giménez", "carlos@example.com", OrderStatus.DELIVERED, 10,
     "TechVilla Express", "TVX-55120", -7, [("NB-LEN-IP3", 1)]),
    ("TV-1003", "María Ortiz", "maria@example.com", OrderStatus.PAID, 1,
     None, None, 3, [("TV-SAM-55", 1)]),
    ("TV-1004", "Jorge Ramírez", "jorge@example.com", OrderStatus.PENDING, 0,
     None, None, None, [("GAM-SON-PS5", 1), ("AUD-JBL-T520", 2)]),
    ("TV-1005", "Lucía Fernández", "lucia@example.com", OrderStatus.CANCELLED, 5,
     None, None, None, [("CEL-APL-I15", 1)]),
]  # fmt: skip


async def seed_products(session: AsyncSession) -> dict[str, Product]:
    existing = {p.sku: p for p in (await session.scalars(select(Product))).all()}
    for sku, name, category, price, stock in PRODUCTS:
        if sku not in existing:
            product = Product(
                sku=sku, name=name, category=category, price=Decimal(price), stock=stock
            )
            session.add(product)
            existing[sku] = product
    await session.flush()
    return existing


async def seed_orders(session: AsyncSession, products: dict[str, Product]) -> int:
    existing = set((await session.scalars(select(Order.code))).all())
    today = date.today()
    created = 0
    for code, name, email, status, days_ago, carrier, tracking, eta, items in ORDERS:
        if code in existing:
            continue
        order = Order(
            code=code,
            customer_name=name,
            customer_email=email,
            status=status,
            carrier=carrier,
            tracking_number=tracking,
            estimated_delivery=today + timedelta(days=eta) if eta is not None else None,
            # Fechas relativas a hoy para que la demo siempre tenga sentido.
            created_at=datetime.now(UTC) - timedelta(days=days_ago),
        )
        order.items = [
            OrderItem(product=products[sku], quantity=qty, unit_price=products[sku].price)
            for sku, qty in items
        ]
        session.add(order)
        created += 1
    return created


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    engine = create_engine(settings.database_url)
    async with create_session_factory(engine)() as session:
        products = await seed_products(session)
        created = await seed_orders(session, products)
        await session.commit()
    await engine.dispose()
    logger.info("seed_done", products=len(products), orders_created=created)


if __name__ == "__main__":
    asyncio.run(main())
