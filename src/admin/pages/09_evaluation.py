"""Оценка — запуск evaluation и просмотр результатов."""
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Оценка", layout="wide")
st.title("📊 Evaluation")

tab_run, tab_results, tab_upload = st.tabs(["▶️ Запустить", "📈 Результаты", "📤 Загрузить датасет"])

# ── Запуск evaluation ────────────────────────────────────────────────
with tab_run:
    st.subheader("Запуск оценки")

    col1, col2 = st.columns(2)
    with col1:
        dataset_type = st.selectbox("Тип датасета", ["synthetic", "user"])
        top_k = st.slider("Top-K", 1, 10, 3)
    with col2:
        embed_model = st.selectbox("Модель эмбеддингов", ["e5", "bge", "gte"])
        chunk_strategy = st.selectbox("Стратегия чанкинга", ["fixed_size", "recursive", "semantic"])

    if st.button("▶️ Запустить evaluation", type="primary"):
        try:
            import requests
            r = requests.post(
                "http://localhost:8000/eval/run",
                json={"dataset_type": dataset_type, "top_k": top_k},
                timeout=10,
            )
            if r.status_code == 200:
                data = r.json()
                st.success(f"✅ Evaluation запущен: run_id={data['run_id']}")
            else:
                st.error(f"API вернул {r.status_code}: {r.text}")
        except Exception as e:
            st.error(f"Ошибка: {e}")

# ── Результаты ────────────────────────────────────────────────────────
with tab_results:
    st.subheader("История запусков")

    try:
        from src.storage.db_client import get_session
        from src.storage import eval_repo
        import pandas as pd

        with get_session() as session:
            runs = eval_repo.list_runs(session, limit=50)

        if runs:
            rows = []
            for r in runs:
                metrics = r.metrics or {}
                ret = metrics.get("retrieval", {})
                gen = metrics.get("generation", {})
                rows.append({
                    "ID": r.id[:8],
                    "Дата": r.started_at.strftime("%d.%m %H:%M") if r.started_at else "—",
                    "Чанкинг": r.chunking_strategy or "—",
                    "Эмбеддинги": r.embedding_model or "—",
                    "Hit@K": ret.get("hit_rate", "—"),
                    "NDCG@K": ret.get("ndcg_at_k", "—"),
                    "MRR@K": ret.get("mrr_at_k", "—"),
                    "F1": gen.get("f1", "—"),
                    "ROUGE-L": gen.get("rouge_l", "—"),
                    "Завершён": "✅" if r.finished_at else "🔄",
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            # Подробности
            selected_id = st.selectbox("Подробности по запуску", [r.id[:8] for r in runs])
            sel_run = next((r for r in runs if r.id[:8] == selected_id), None)
            if sel_run and sel_run.metrics:
                st.json(sel_run.metrics)
        else:
            st.info("Запусков ещё не было")

    except Exception as e:
        st.error(f"Не удалось загрузить данные: {e}")

# ── Загрузить датасет ────────────────────────────────────────────────
with tab_upload:
    st.subheader("Загрузить датасет для оценки (CSV)")
    st.markdown("""
**Формат CSV:**
| question | ground_truth | context (опц.) | expected_chunks (опц., через `|`) |
|----------|-------------|-----------------|-----------------------------------|
| Как поступить? | Нужно сдать ЕГЭ... | ... | chunk_id1\|chunk_id2 |
""")
    uploaded = st.file_uploader("Выберите CSV файл", type=["csv"])
    if uploaded:
        try:
            import requests
            r = requests.post(
                "http://localhost:8000/eval/upload-dataset",
                files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                timeout=30,
            )
            if r.status_code == 200:
                data = r.json()
                st.success(f"✅ Загружено {data['rows']} строк, невалидных: {data['invalid']}, dataset_id={data['dataset_id'][:8]}")
            else:
                st.error(f"API вернул {r.status_code}: {r.text}")
        except Exception as e:
            st.error(f"Ошибка: {e}")
