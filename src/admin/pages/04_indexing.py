"""Пайплайн → Индексирование — статус Qdrant-коллекций."""
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Индексирование", layout="wide")
st.title("🗄️ Индексирование в Qdrant")

# ── Статус коллекций ────────────────────────────────────────────────
st.subheader("Коллекции Qdrant")

try:
    from src.indexing.qdrant_client import HseQdrantClient
    client = HseQdrantClient()
    collections = client.list_collections()

    if collections:
        import pandas as pd
        rows = []
        for col in collections:
            try:
                info = client.collection_info(col)
                rows.append({
                    "Коллекция": col,
                    "Векторов": info.get("vectors_count", "—"),
                    "Сегментов": info.get("segments_count", "—"),
                    "Статус": info.get("status", "—"),
                })
            except Exception:
                rows.append({"Коллекция": col, "Векторов": "—", "Сегментов": "—", "Статус": "—"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Коллекций нет. Запустите индексирование.")
except Exception as e:
    st.error(f"Qdrant недоступен: {e}")

st.divider()

# ── Индексировать источники ─────────────────────────────────────────
st.subheader("🚀 Запустить индексирование")

try:
    from src.storage.db_client import get_session
    from src.storage import sources_repo

    with get_session() as session:
        pending = sources_repo.list_all(session, status="pending")
        indexed = sources_repo.list_all(session, status="indexed")

    c1, c2 = st.columns(2)
    c1.metric("Ожидают индексации", len(pending))
    c2.metric("Проиндексировано", len(indexed))

    col_embed, col_chunk = st.columns(2)
    with col_embed:
        embed_model = st.selectbox("Модель эмбеддингов", ["e5", "bge", "gte", "distiluse", "rubert"])
    with col_chunk:
        chunk_strategy = st.selectbox("Стратегия чанкинга", ["fixed_size", "recursive", "semantic", "parent_child"])

    if st.button("▶️ Индексировать все pending-источники", type="primary", disabled=len(pending) == 0):
        with st.spinner(f"Индексирование {len(pending)} источников..."):
            try:
                from src.indexing.index_builder import IndexBuilder
                builder = IndexBuilder(embedding_model=embed_model, chunking_strategy=chunk_strategy)
                result = builder.run_all_pending()
                st.success(f"✅ Обработано: {result.get('processed', 0)}, ошибок: {result.get('errors', 0)}")
            except Exception as e:
                st.error(f"Ошибка: {e}")

except Exception as e:
    st.error(f"Не удалось загрузить данные: {e}")

st.divider()

# ── Удалить коллекцию ───────────────────────────────────────────────
st.subheader("🗑️ Управление коллекциями")

with st.expander("⚠️ Опасная зона"):
    col_name = st.text_input("Имя коллекции для удаления")
    if st.button("🗑️ Удалить коллекцию", type="secondary"):
        if col_name:
            try:
                from src.indexing.qdrant_client import HseQdrantClient
                c = HseQdrantClient()
                c.delete_collection(col_name)
                st.success(f"Коллекция '{col_name}' удалена")
            except Exception as e:
                st.error(f"Ошибка: {e}")
        else:
            st.warning("Введите имя коллекции")

if st.button("🔄 Обновить"):
    st.rerun()
