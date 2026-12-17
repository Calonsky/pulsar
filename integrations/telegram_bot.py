"""
Pulsar - Integrazione Telegram Bot

Avvia un bot Telegram che parla con il modello locale via API OpenAI.
Richiede: pip install python-telegram-bot

Uso:
    python -m integrations.telegram_bot --token YOUR_BOT_TOKEN

Oppure imposta TELEGRAM_BOT_TOKEN nell'ambiente.
"""

import os
import sys
import logging
import argparse
from typing import Optional

logger = logging.getLogger(__name__)

PULSAR_API_URL = os.environ.get("PULSAR_API_URL", "http://127.0.0.1:8000/v1")
PULSAR_MODEL = os.environ.get("PULSAR_MODEL", "pulsar")


def check_dependencies() -> bool:
    """Verifica che python-telegram-bot sia installato."""
    try:
        import telegram  # noqa
        return True
    except ImportError:
        return False


def check_pulsar_running() -> bool:
    """Verifica che il server Pulsar sia attivo."""
    try:
        import requests
        r = requests.get(f"{PULSAR_API_URL}/models", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


async def start_bot(token: str):
    """Avvia il bot Telegram."""
    try:
        from telegram import Update
        from telegram.ext import (
            Application, CommandHandler, MessageHandler,
            filters, ContextTypes
        )
    except ImportError:
        print("✗ python-telegram-bot non installato.")
        print("  Installa con: pip install python-telegram-bot")
        sys.exit(1)

    import requests

    # Dizionario conversazioni per utente
    conversations: dict[int, list[dict]] = {}

    async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        conversations[user_id] = []
        await update.message.reply_text(
            "⚡ *Pulsar AI* attivo!\n\n"
            "Chiedimi qualsiasi cosa. Uso il modello locale sul tuo server.\n\n"
            "Comandi:\n"
            "/reset — nuova conversazione\n"
            "/status — stato del server",
            parse_mode="Markdown"
        )

    async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        conversations[user_id] = []
        await update.message.reply_text("✓ Conversazione resettata.")

    async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if check_pulsar_running():
            await update.message.reply_text("✅ Server Pulsar attivo.")
        else:
            await update.message.reply_text(
                "❌ Server Pulsar non raggiungibile.\n"
                f"URL: {PULSAR_API_URL}"
            )

    async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        text = update.message.text

        if user_id not in conversations:
            conversations[user_id] = []

        conversations[user_id].append({"role": "user", "content": text})

        # Mostra "sta scrivendo..."
        await context.bot.send_chat_action(
            chat_id=update.effective_chat.id,
            action="typing"
        )

        try:
            response = requests.post(
                f"{PULSAR_API_URL}/chat/completions",
                json={
                    "model": PULSAR_MODEL,
                    "messages": conversations[user_id],
                    "max_tokens": 1024,
                    "temperature": 0.7,
                },
                timeout=120
            )
            response.raise_for_status()
            data = response.json()
            reply = data["choices"][0]["message"]["content"]

            conversations[user_id].append({"role": "assistant", "content": reply})

            # Tronca la cronologia se troppo lunga
            if len(conversations[user_id]) > 20:
                conversations[user_id] = conversations[user_id][-20:]

            await update.message.reply_text(reply)

        except requests.exceptions.ConnectionError:
            await update.message.reply_text(
                "❌ Pulsar non è raggiungibile. Avvialo prima con:\n"
                "`./start-here.sh`",
                parse_mode="Markdown"
            )
        except Exception as e:
            logger.error(f"Errore API: {e}")
            await update.message.reply_text(
                f"❌ Errore: {str(e)[:200]}"
            )

    # Costruisci e avvia l'app
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print(f"⚡ Bot Telegram avviato.")
    print(f"   API: {PULSAR_API_URL}")
    print(f"   Premi Ctrl+C per fermare.\n")

    await app.run_polling(allowed_updates=Update.ALL_TYPES)


def main():
    parser = argparse.ArgumentParser(description="Pulsar Telegram Bot")
    parser.add_argument("--token", help="Token del bot Telegram")
    parser.add_argument("--api-url", default=PULSAR_API_URL, help="URL API Pulsar")
    args = parser.parse_args()

    token = args.token or os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        print("✗ Token Telegram mancante.")
        print("  Usa: --token YOUR_TOKEN")
        print("  Oppure: export TELEGRAM_BOT_TOKEN=YOUR_TOKEN")
        sys.exit(1)

    if not check_dependencies():
        print("✗ python-telegram-bot non installato.")
        print("  Installa con: pip install python-telegram-bot")
        sys.exit(1)

    if not check_pulsar_running():
        print("⚠️  Server Pulsar non raggiungibile.")
        print(f"   URL: {PULSAR_API_URL}")
        print("   Il bot partirà comunque, ma non risponderà finché Pulsar non è attivo.\n")

    import asyncio
    asyncio.run(start_bot(token))


if __name__ == "__main__":
    main()
