"""
Парсер сообщений из топика Telegram-группы.

Использование как модуля (из ноутбука):
    import telegram_parser as tp
    cfg = tp.config_from_env(topic_id=1023, output_dir=Path("data/raw"), env_path=Path("../.env"))
    df  = tp.run(cfg)          # блокирующий вызов; возвращает DataFrame или None

Использование как CLI:
    python telegram_parser.py --topic-id 1023 --output-dir data/raw --env ../.env
"""

import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.tl.types import Message

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── Конфигурация ─────────────────────────────────────────────────────────────

@dataclass
class ParserConfig:
    api_id: int
    api_hash: str
    session_name: str       # путь к файлу .session (без расширения)
    group_id: int           # числовой ID супергруппы (отрицательный)
    topic_id: int           # ID корневого сообщения топика
    output_dir: Path        # куда сохранять выгрузки
    batch_sleep: float = 1.0   # пауза между батчами, секунды
    batch_size: int = 20       # количество сообщений в батче


def config_from_env(
    topic_id: int,
    output_dir: Path,
    env_path: Optional[Path] = None,
) -> ParserConfig:
    """Строит ParserConfig из переменных окружения (опционально загружает .env)."""
    if env_path and env_path.exists():
        load_dotenv(env_path)
    elif env_path:
        raise FileNotFoundError(f".env не найден: {env_path}")

    api_id   = os.getenv("TELEGRAM_API_ID")
    api_hash = os.getenv("TELEGRAM_API_HASH")
    session  = os.getenv("TELEGRAM_SESSION_NAME", "session_export")
    group_id = os.getenv("TELEGRAM_GROUP_ID")

    missing = [k for k, v in {
        "TELEGRAM_API_ID": api_id,
        "TELEGRAM_API_HASH": api_hash,
        "TELEGRAM_GROUP_ID": group_id,
    }.items() if not v]
    if missing:
        raise ValueError(f"Отсутствуют переменные окружения: {', '.join(missing)}")

    return ParserConfig(
        api_id=int(api_id),
        api_hash=api_hash,
        session_name=session,
        group_id=int(group_id),
        topic_id=topic_id,
        output_dir=Path(output_dir),
    )


# ─── Извлечение полей сообщения ───────────────────────────────────────────────

def _extract(msg: Message, topic_id: int) -> dict:
    """Извлекает нужные поля из объекта Telethon Message."""
    record: dict = {
        "id":               msg.id,
        "chat_id":          msg.chat_id,
        "sender_id":        msg.sender_id,
        "date":             msg.date.isoformat() if msg.date else None,
        "edit_date":        msg.edit_date.isoformat() if msg.edit_date else None,
        "message":          msg.message,
        "raw_text":         getattr(msg, "raw_text", None),
        "out":              getattr(msg, "out", False),
        "mentioned":        getattr(msg, "mentioned", False),
        "reply_to_msg_id":  getattr(msg, "reply_to_msg_id", None),
        "has_media":        bool(msg.media),
        "is_photo":         bool(getattr(msg, "photo",    None)),
        "is_document":      bool(getattr(msg, "document", None)),
        "is_audio":         bool(getattr(msg, "audio",    None)),
        "is_video":         bool(getattr(msg, "video",    None)),
        "is_sticker":       bool(getattr(msg, "sticker",  None)),
        "is_poll":          bool(getattr(msg, "poll",     None)),
        "topic_id":         topic_id,
    }
    if msg.media:
        record["media_type"] = type(msg.media).__name__
    if msg.forward and msg.forward.date:
        record["forward_date"] = msg.forward.date.isoformat()
    return record


# ─── Асинхронная выгрузка ─────────────────────────────────────────────────────

async def _fetch(config: ParserConfig) -> Optional[list[dict]]:
    """Подключается к Telegram и итерирует все сообщения топика."""
    session_file = Path(f"{config.session_name}.session")
    if not session_file.exists():
        logger.error("Файл сессии не найден: %s", session_file)
        return None

    client = TelegramClient(config.session_name, config.api_id, config.api_hash)
    try:
        await client.connect()
        if not await client.is_user_authorized():
            logger.error("Сессия недействительна или истекла. Создайте новый .session файл.")
            return None

        me = await client.get_me()
        logger.info("Авторизован как: %s (id=%s)", me.first_name, me.id)

        chat = await client.get_entity(config.group_id)
        logger.info("Чат: %s", chat.title)

        # получаем общее количество сообщений для отображения прогресса
        probe = await client.get_messages(chat, reply_to=config.topic_id, limit=0)
        total = probe.total
        logger.info("Сообщений в топике %d: %d", config.topic_id, total)

        messages: list[dict] = []
        async for msg in client.iter_messages(
            chat,
            reply_to=config.topic_id,
            wait_time=2,
            reverse=True,   # от старых к новым для воспроизводимости
        ):
            messages.append(_extract(msg, config.topic_id))
            n = len(messages)
            if total > 0 and n % 100 == 0:
                logger.info("  %d / %d  (%.1f%%)", n, total, n / total * 100)
            # пауза каждые batch_size сообщений, чтобы избежать FloodWait
            if n % config.batch_size == 0:
                await asyncio.sleep(config.batch_sleep)

        logger.info("Выгрузка завершена — собрано %d сообщений", len(messages))
        return messages

    except Exception:
        logger.exception("Непредвиденная ошибка при выгрузке")
        return None
    finally:
        if client.is_connected():
            await client.disconnect()


# ─── Сохранение результатов ───────────────────────────────────────────────────

def save(messages: list[dict], config: ParserConfig) -> Path:
    """Сохраняет сообщения в JSON, CSV и Parquet. Возвращает базовый путь (без расширения)."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = config.output_dir / f"topic_{config.topic_id}_{ts}"

    df = pd.DataFrame(messages)

    # JSON — удобен для ручного просмотра и разметки
    with open(f"{stem}.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "topic_id":       config.topic_id,
                "group_id":       config.group_id,
                "total_messages": len(messages),
                "export_date":    ts,
                "messages":       messages,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    # CSV — для быстрого просмотра в Excel / pandas
    df.to_csv(f"{stem}.csv", index=False, encoding="utf-8-sig")

    # Parquet — основной формат для аналитики (snappy-сжатие)
    df.to_parquet(f"{stem}.parquet", index=False, compression="snappy")

    logger.info("Сохранено в %s  (.json / .csv / .parquet)", stem)
    return stem


# ─── Публичная точка входа ────────────────────────────────────────────────────

def run(config: ParserConfig) -> Optional[pd.DataFrame]:
    """
    Блокирующий вызов: выгружает все сообщения топика, сохраняет на диск,
    возвращает DataFrame. Возвращает None при ошибке или недействительной сессии.
    """
    try:
        messages = asyncio.run(_fetch(config))
    except RuntimeError:
        # уже внутри работающего event loop (Jupyter + nest_asyncio)
        import nest_asyncio
        nest_asyncio.apply()
        loop = asyncio.get_event_loop()
        messages = loop.run_until_complete(_fetch(config))

    if not messages:
        return None

    save(messages, config)
    return pd.DataFrame(messages)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Экспорт топика Telegram в JSON/CSV/Parquet")
    ap.add_argument("--topic-id",   type=int,  required=True,            help="ID топика (= ID корневого сообщения)")
    ap.add_argument("--output-dir", type=Path, default=Path("data/raw"), help="Директория для сохранения файлов")
    ap.add_argument("--env",        type=Path, default=None,             help="Путь к .env файлу")
    args = ap.parse_args()

    try:
        cfg = config_from_env(args.topic_id, args.output_dir, args.env)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    df = run(cfg)
    if df is not None:
        print(f"\nЭкспортировано {len(df):,} сообщений.")
    else:
        sys.exit(1)


if __name__ == "__main__":
    _cli()
