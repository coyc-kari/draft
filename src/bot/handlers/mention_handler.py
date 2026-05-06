"""Handler for @bot_mention and direct messages → calls /query API."""
import os
import httpx
from aiogram import Router
from aiogram.types import Message
from aiogram.filters import CommandStart, Command
from loguru import logger

from src.bot.keyboards import feedback_keyboard
from src.bot.notifier import notify_no_answer, notify_high_latency

router = Router()
API_URL = os.getenv("API_URL", "http://localhost:8000")

@router.message(CommandStart())
async def cmd_start(message: Message):
    start_text = os.getenv(
        "BOT_START_MESSAGE",
        "👋 Привет! Я — помощник студентов НИУ ВШЭ.\n\nЗадай мне вопрос об университете, учёбе или правилах — я постараюсь помочь!"
    )
    await message.answer(start_text)

@router.message()
async def handle_message(message: Message, bot=None):
    """Handle any text message — check if it's a mention or DM, then query API."""
    if not message.text:
        return
    
    # Check if it's a mention or DM
    text = message.text
    bot_username = None
    
    if message.bot:
        bot_info = await message.bot.get_me()
        bot_username = bot_info.username
    
    # In groups: only respond to @mentions
    if message.chat.type in ("group", "supergroup"):
        if bot_username and f"@{bot_username}" not in text:
            return
        # Remove the mention from the text
        if bot_username:
            text = text.replace(f"@{bot_username}", "").strip()
    
    if not text:
        return
    
    # Show typing indicator
    await message.bot.send_chat_action(message.chat.id, "typing")
    
    # Call API
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{API_URL}/query",
                json={
                    "question": text,
                    "user_id": str(message.from_user.id),
                    "username": message.from_user.username,
                    "top_k": 5,
                },
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        logger.error(f"API call failed: {e}")
        await message.answer("⚠️ Сервис временно недоступен. Попробуйте позже.")
        return
    
    answer_text = data["answer"]
    query_log_id = data["query_log_id"]
    latency_ms = data["latency_ms"]
    no_answer = data["no_answer"]
    
    # Format sources
    sources = data.get("sources", [])
    footer = ""
    if sources and not no_answer:
        source_lines = []
        for s in sources[:3]:
            if s.get("url"):
                source_lines.append(f"• [{s.get('title', 'Источник')}]({s['url']})")
            elif s.get("title"):
                source_lines.append(f"• {s['title']}")
        if source_lines:
            footer = "\n\n📎 *Источники:*\n" + "\n".join(source_lines)
    
    full_text = answer_text + footer
    
    # Truncate if too long for Telegram
    if len(full_text) > 4000:
        full_text = full_text[:3997] + "..."
    
    await message.answer(
        full_text,
        parse_mode="Markdown",
        reply_markup=feedback_keyboard(query_log_id),
    )
    
    # Notify admins if needed
    if no_answer and bot:
        await notify_no_answer(bot, text, message.from_user.username)
    if latency_ms > 15000 and bot:
        await notify_high_latency(bot, text, latency_ms)