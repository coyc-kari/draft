"""
Database session factory.

Sync engine is used in CLI, notebooks, and Alembic migrations.
Async engine is used in FastAPI routes.

Connection URL is read from env var DATABASE_URL (falls back to .env file).
"""
import os
from contextlib import contextmanager, asynccontextmanager
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

# Optional async support (requires asyncpg)
try:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    _ASYNC_AVAILABLE = True
except ImportError:
    _ASYNC_AVAILABLE = False


def _load_env() -> None:
    """Load .env file if python-dotenv is available."""
    try:
        from dotenv import load_dotenv
        env_path = Path(__file__).parents[2] / ".env"
        if env_path.exists():
            load_dotenv(env_path)
    except ImportError:
        pass


_load_env()


def get_database_url(async_driver: bool = False) -> str:
    # Keep default in sync with docker-compose/.env.example (5433 on host).
    url = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/rag_hse")
    if async_driver:
        # Replace psycopg2 driver with asyncpg for async usage
        return url.replace("postgresql://", "postgresql+asyncpg://").replace(
            "postgresql+psycopg2://", "postgresql+asyncpg://"
        )
    # Ensure sync driver
    if "+asyncpg" in url:
        url = url.replace("+asyncpg", "")
    return url


# ---------------------------------------------------------------------------
# Sync engine & session
# ---------------------------------------------------------------------------

def get_engine(echo: bool = False):
    return create_engine(get_database_url(), echo=echo, pool_pre_ping=True)


def get_session_factory(echo: bool = False):
    engine = get_engine(echo=echo)
    return sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def get_session(echo: bool = False):
    """Context manager yielding a sync SQLAlchemy Session."""
    factory = get_session_factory(echo=echo)
    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Async engine & session
# ---------------------------------------------------------------------------

def get_async_engine(echo: bool = False):
    if not _ASYNC_AVAILABLE:
        raise RuntimeError("asyncpg not installed; run: pip install asyncpg")
    return create_async_engine(get_database_url(async_driver=True), echo=echo, pool_pre_ping=True)


def get_async_session_factory(echo: bool = False):
    if not _ASYNC_AVAILABLE:
        raise RuntimeError("asyncpg not installed")
    engine = get_async_engine(echo=echo)
    return async_sessionmaker(bind=engine, expire_on_commit=False, class_=AsyncSession)


@asynccontextmanager
async def get_async_session(echo: bool = False):
    """Async context manager yielding an AsyncSession."""
    factory = get_async_session_factory(echo=echo)
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------

def create_all_tables(echo: bool = False) -> None:
    """Create all tables that don't exist yet (idempotent)."""
    from src.storage.models import Base
    engine = get_engine(echo=echo)
    Base.metadata.create_all(engine)
    _reconcile_legacy_sources_schema(engine)


def _reconcile_legacy_sources_schema(engine) -> None:
    """
    Align legacy DB schema with current ORM.

    Older deployments may still have `priority`/`scope` columns in `sources`
    (sometimes NOT NULL), while current code no longer writes them.
    """
    with engine.begin() as conn:
        table_exists = conn.execute(
            text(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_schema = 'public' AND table_name = 'sources'
                )
                """
            )
        ).scalar()
        if not table_exists:
            return

        conn.execute(text("ALTER TABLE public.sources DROP COLUMN IF EXISTS priority"))
        conn.execute(text("ALTER TABLE public.sources DROP COLUMN IF EXISTS scope"))


def drop_all_tables(echo: bool = False) -> None:
    """Drop all tables — use only in tests / dev reset."""
    from src.storage.models import Base
    engine = get_engine(echo=echo)
    Base.metadata.drop_all(engine)


def ping(echo: bool = False) -> bool:
    """Return True if the database is reachable."""
    try:
        engine = get_engine(echo=echo)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
