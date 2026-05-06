"""Telegram bot — aiogram 3.x dispatcher and entry point."""
import asyncio
import os
import sys
from pathlib import Path

from aiogram import Bot, Dispatcher
from aiogram.enums import ParseMode
from aiogram.client.default import DefaultBotProperties
from loguru import logger

PROJECT_ROOT = Path(__file__).parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bot.handlers.mention_handler import router as mention_router
from src.bot.handlers.feedback_handler import router as feedback_router
from src.bot.middlewares.logging_middleware import LoggingMiddleware

async def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        logger.error("TELEGRAM_BOT_TOKEN not set")
        sys.exit(1)
    
    bot = Bot(
        token=token,
        default=DefaultBotProperties(parse_mode=ParseMode.MARKDOWN),
    )
    dp = Dispatcher()
    
    # Middlewares
    dp.message.middleware(LoggingMiddleware())
    
    # Routers
    dp.include_router(mention_router)
    dp.include_router(feedback_router)
    
    me = await bot.get_me()
    logger.info(f"Bot started: @{me.username} (id={me.id})")
    
    try:
        await dp.start_polling(bot, bot=bot)
    finally:
        await bot.session.close()

if __name__ == "__main__":
    asyncio.run(main())