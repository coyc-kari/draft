"""Streamlit Admin UI — точка входа."""
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="RAG HSE Admin",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Multipage navigation is handled by Streamlit's pages/ directory.
# This file just shows the home/overview page.

st.title("🎓 RAG HSE Assistant — Admin Panel")
st.markdown("Выберите раздел в боковой панели слева.")

# Connection status
from src.storage.db_client import ping
col1, col2, col3 = st.columns(3)
with col1:
    db_ok = ping()
    st.metric("PostgreSQL", "✅ Online" if db_ok else "❌ Offline")
with col2:
    try:
        import requests
        r = requests.get("http://localhost:6333/healthz", timeout=2)
        qdrant_ok = r.status_code == 200
    except Exception:
        qdrant_ok = False
    st.metric("Qdrant", "✅ Online" if qdrant_ok else "❌ Offline")
with col3:
    try:
        import requests
        r = requests.get("http://localhost:9000/minio/health/live", timeout=2)
        minio_ok = r.status_code == 200
    except Exception:
        minio_ok = False
    st.metric("MinIO", "✅ Online" if minio_ok else "❌ Offline")