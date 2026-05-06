"""Telegram Bot — статус и настройки."""
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Telegram Bot", layout="wide")
st.title("🤖 Telegram Bot")

import os

# ── Статус бота ──────────────────────────────────────────────────────
st.subheader("Статус")

token = os.getenv("TELEGRAM_BOT_TOKEN", "")
api_url = os.getenv("API_URL", "http://localhost:8000")

c1, c2 = st.columns(2)
with c1:
    st.metric("Токен", "✅ Настроен" if token else "❌ Не задан")
with c2:
    try:
        import requests
        r = requests.get(f"{api_url}/health", timeout=3)
        api_ok = r.status_code == 200
    except Exception:
        api_ok = False
    st.metric("API", "✅ Online" if api_ok else "❌ Offline")

if not token:
    st.warning("Установите TELEGRAM_BOT_TOKEN в .env для работы бота")

st.divider()

# ── Конфигурация ─────────────────────────────────────────────────────
st.subheader("⚙️ Конфигурация")

with st.form("bot_config"):
    start_msg = st.text_area(
        "Приветственное сообщение (/start)",
        value=os.getenv(
            "BOT_START_MESSAGE",
            "👋 Привет! Я — помощник студентов НИУ ВШЭ.\n\nЗадай мне вопрос об университете — я постараюсь помочь!"
        ),
        height=100,
    )
    admin_ids = st.text_input(
        "ID администраторов (через запятую)",
        value=os.getenv("TELEGRAM_ADMIN_IDS", ""),
        help="Телеграм-ID пользователей, которые получают уведомления об ошибках",
    )
    submitted = st.form_submit_button("💾 Сохранить в .env")
    if submitted:
        env_path = PROJECT_ROOT / ".env"
        env_lines = []
        if env_path.exists():
            env_lines = env_path.read_text(encoding="utf-8").splitlines()

        def _set_env(lines, key, value):
            for i, line in enumerate(lines):
                if line.startswith(f"{key}="):
                    lines[i] = f'{key}="{value}"'
                    return
            lines.append(f'{key}="{value}"')

        _set_env(env_lines, "BOT_START_MESSAGE", start_msg)
        _set_env(env_lines, "TELEGRAM_ADMIN_IDS", admin_ids)
        env_path.write_text("\n".join(env_lines), encoding="utf-8")
        st.success("✅ Настройки сохранены в .env (перезапустите бота)")

st.divider()

# ── Запуск бота ──────────────────────────────────────────────────────
st.subheader("▶️ Управление ботом")
st.markdown("""
Бот запускается как отдельный процесс:

```bash
python -m src.bot.main
# или через Docker Compose:
docker-compose up bot
```
""")

# ── Последние сообщения (из query_log) ──────────────────────────────
st.subheader("📨 Последние запросы пользователей")

try:
    from src.storage.db_client import get_session
    from src.storage.models import QueryLog
    from sqlalchemy import select
    import pandas as pd

    with get_session() as session:
        logs = session.execute(
            select(QueryLog).order_by(QueryLog.created_at.desc()).limit(20)
        ).scalars().all()

    if logs:
        df = pd.DataFrame([{
            "Пользователь": f"@{l.username}" if l.username else l.user_id or "—",
            "Вопрос": (l.question or "")[:80],
            "Ответ найден": "✅" if not l.no_answer else "❌",
            "Задержка (мс)": l.latency_ms,
            "Время": l.created_at.strftime("%d.%m %H:%M") if l.created_at else "—",
        } for l in logs])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Запросов ещё не было")
except Exception as e:
    st.warning(f"Не удалось загрузить логи: {e}")

if st.button("🔄 Обновить"):
    st.rerun()
