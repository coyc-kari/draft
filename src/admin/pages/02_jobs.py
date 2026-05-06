"""Данные → Задания (Jobs) — история индексирования."""
import streamlit as st
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Задания", layout="wide")
st.title("⚙️ Задания индексирования")

from src.storage.db_client import get_session
from src.storage.models import Job
from sqlalchemy import select

STATUS_COLOR = {"success": "🟢", "running": "🔵", "failed": "🔴", "pending": "🟡"}

col_status, col_type = st.columns(2)
with col_status:
    status_filter = st.selectbox("Статус", ["Все", "success", "running", "failed", "pending"])
with col_type:
    type_filter = st.selectbox("Тип", ["Все", "ingest", "reindex", "scrape"])

limit = st.slider("Показать последних", 10, 200, 50)

with get_session() as session:
    q = select(Job).order_by(Job.started_at.desc()).limit(limit)
    if status_filter != "Все":
        q = q.where(Job.status == status_filter)
    if type_filter != "Все":
        q = q.where(Job.job_type == type_filter)
    jobs = session.execute(q).scalars().all()

if not jobs:
    st.info("Заданий нет")
else:
    rows = []
    for j in jobs:
        duration = "—"
        if j.started_at and j.finished_at:
            secs = int((j.finished_at - j.started_at).total_seconds())
            duration = f"{secs}s"
        rows.append({
            "ID": j.id[:8],
            "Source": (j.source_id or "—")[:8],
            "Тип": j.job_type,
            "Статус": STATUS_COLOR.get(j.status, "⚪") + " " + j.status,
            "Чанков": j.chunk_count,
            "Длительность": duration,
            "Ошибка": (j.error or "")[:60],
            "Старт": j.started_at.strftime("%d.%m %H:%M") if j.started_at else "—",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

st.divider()

# Метрики
total = len(jobs)
success_n = sum(1 for j in jobs if j.status == "success")
failed_n = sum(1 for j in jobs if j.status == "failed")
running_n = sum(1 for j in jobs if j.status == "running")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Всего", total)
c2.metric("Успешно", success_n)
c3.metric("Ошибок", failed_n)
c4.metric("Запущено", running_n)

if st.button("🔄 Обновить"):
    st.rerun()
