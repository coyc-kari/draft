"""Данные → Источники — реестр URL и документов."""
import streamlit as st
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Источники", layout="wide")
st.title("📚 Источники")

from src.storage.db_client import get_session
from src.storage import sources_repo

with get_session() as session:
    stats = sources_repo.count_by_status(session)
    sources = sources_repo.list_all(session)

# Счётчики вверху
col1, col2, col3, col4 = st.columns(4)
col1.metric("Всего", stats["total"])
col2.metric("Проиндексировано", stats.get("indexed", 0))
col3.metric("В очереди", stats.get("pending", 0))
col4.metric("Ошибок", stats.get("failed", 0))

st.divider()

# Фильтры
col_search, col_type, col_status = st.columns([3, 1, 1])
with col_search:
    search = st.text_input("🔍 Поиск по URL/названию", "")
with col_type:
    type_filter = st.selectbox("Тип", ["Все", "url", "pdf", "docx", "txt"])
with col_status:
    status_filter = st.selectbox("Статус", ["Все", "indexed", "pending", "failed"])

# Применяем фильтры
filtered = sources
if search:
    filtered = [s for s in filtered if search.lower() in (s.url or "").lower() or search.lower() in (s.title or "").lower()]
if type_filter != "Все":
    filtered = [s for s in filtered if s.source_type == type_filter]
if status_filter != "Все":
    filtered = [s for s in filtered if s.status == status_filter]

STATUS_COLOR = {"indexed": "🟢", "pending": "🟡", "failed": "🔴"}
if filtered:
    df = pd.DataFrame([{
        "ID": s.id[:8],
        "Источник": (s.title or s.url or s.file_path or "—")[:50],
        "Тип": s.source_type,
        "Статус": STATUS_COLOR.get(s.status, "⚪") + " " + s.status,
        "Чанков": s.chunk_count,
        "Обновлено": s.last_indexed_at.strftime("%d.%m %H:%M") if s.last_indexed_at else "—",
    } for s in filtered])
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.info("Источники не найдены")

st.divider()

# Добавить источник
tab_url, tab_file = st.tabs(["➕ Добавить URL", "📄 Загрузить файл"])

with tab_url:
    with st.form("add_url_form"):
        url = st.text_input("URL страницы")
        title = st.text_input("Название (опционально)")
        submitted = st.form_submit_button("Добавить")
        if submitted and url:
            with get_session() as session:
                existing = sources_repo.get_by_url(session, url)
                if existing:
                    st.warning(f"URL уже есть: {existing.id[:8]}")
                else:
                    src = sources_repo.create(session, source_type="url", url=url, title=title or None)
                    st.success(f"✅ Добавлен: {src.id[:8]}")
                    st.rerun()

with tab_file:
    uploaded = st.file_uploader("Выберите файл", type=["pdf", "docx", "txt", "md"])
    if uploaded:
        save_dir = PROJECT_ROOT / "data" / "raw"
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / uploaded.name
        save_path.write_bytes(uploaded.read())
        ext = save_path.suffix.lower().strip(".")
        with get_session() as session:
            src = sources_repo.create(session, source_type=ext, file_path=str(save_path), title=uploaded.name)
        st.success(f"✅ Файл сохранён: {src.id[:8]}")