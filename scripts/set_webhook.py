"""Registra el webhook del bot en Telegram (setWebhook) y muestra su estado.

Uso: python -m scripts.set_webhook            -> registra PUBLIC_BASE_URL/webhook/telegram
     python -m scripts.set_webhook --info     -> solo muestra getWebhookInfo
"""

import argparse
import asyncio
import json

import httpx

from app.config import get_settings
from app.services.telegram import TelegramClient


async def main(info_only: bool) -> None:
    settings = get_settings()
    token = settings.telegram_bot_token.get_secret_value()
    secret = settings.telegram_webhook_secret.get_secret_value()
    if not token:
        raise SystemExit("Falta TELEGRAM_BOT_TOKEN en el entorno.")

    async with httpx.AsyncClient(timeout=15) as http:
        client = TelegramClient(http, token, settings.telegram_api_base)
        if not info_only:
            if not settings.public_base_url.startswith("https://"):
                raise SystemExit("PUBLIC_BASE_URL debe ser una URL https:// (Telegram lo exige).")
            if not secret:
                raise SystemExit("Falta TELEGRAM_WEBHOOK_SECRET en el entorno.")
            url = f"{settings.public_base_url.rstrip('/')}/webhook/telegram"
            await client.set_webhook(url, secret)
            print(f"Webhook registrado en {url}")
        info = await client.get_webhook_info()
        print(json.dumps(info["result"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--info", action="store_true", help="Solo mostrar el estado del webhook")
    asyncio.run(main(parser.parse_args().info))
