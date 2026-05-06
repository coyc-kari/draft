"""Dependency injection for FastAPI routes."""
import os
from functools import lru_cache
from typing import Annotated
from fastapi import Depends
from sqlalchemy.orm import Session

from src.storage.db_client import get_session as _get_session, get_engine

# ── Database session ─────────────────────────────────────────
def get_db():
    with _get_session() as session:
        yield session

DBSession = Annotated[Session, Depends(get_db)]

# ── Embedder (singleton) ──────────────────────────────────────
@lru_cache(maxsize=1)
def get_embedder():
    from src.embedding.factory import create_embedder
    import yaml
    from pathlib import Path
    config_path = Path(__file__).parents[2] / "config" / "embedding.yaml"
    try:
        config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    except Exception:
        config = {}
    config.setdefault("model", os.getenv("EMBEDDING_MODEL", "e5"))
    config.setdefault("device", os.getenv("EMBEDDING_DEVICE", "cpu"))
    config.setdefault("batch_size", int(os.getenv("EMBEDDING_BATCH_SIZE", "32")))
    return create_embedder(config)

# ── Qdrant ────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def get_qdrant():
    from src.indexing.qdrant_client import HseQdrantClient
    embedder = get_embedder()
    return HseQdrantClient(dim=embedder.get_dimension())

# ── LLM client ────────────────────────────────────────────────
@lru_cache(maxsize=1)
def get_llm():
    from src.generation.llm_client import OllamaClient
    return OllamaClient()

# ── Retrieval pipeline ────────────────────────────────────────
@lru_cache(maxsize=1)
def get_retrieval_pipeline():
    import yaml
    from pathlib import Path
    config_path = Path(__file__).parents[2] / "config" / "retrieval.yaml"
    try:
        config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    except Exception:
        config = {}
    from src.retrieval.retrieval_pipeline import RetrievalPipeline
    return RetrievalPipeline.from_config(config, get_embedder(), get_qdrant())

# ── Answer generator ──────────────────────────────────────────
@lru_cache(maxsize=1)
def get_answer_generator():
    import yaml
    from pathlib import Path
    from src.generation.prompt_builder import PromptBuilder
    from src.generation.answer_generator import AnswerGenerator
    config_path = Path(__file__).parents[2] / "config" / "generation.yaml"
    try:
        gen_config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    except Exception:
        gen_config = {}
    pb = PromptBuilder(
        system_prompt=gen_config.get("system_prompt"),
        no_answer_phrase=gen_config.get("no_answer_phrase", "Информация не найдена в базе знаний."),
    )
    return AnswerGenerator(get_llm(), pb)