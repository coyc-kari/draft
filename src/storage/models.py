"""
SQLAlchemy ORM models.
All tables use UUID primary keys and timestamptz for datetimes.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger, Boolean, DateTime, ForeignKey,
    Integer, SmallInteger, String, Text, UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.sql import func


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

class Source(Base):
    __tablename__ = "sources"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    url: Mapped[str | None] = mapped_column(Text)
    file_path: Mapped[str | None] = mapped_column(Text)
    title: Mapped[str | None] = mapped_column(Text)
    source_type: Mapped[str] = mapped_column(String(20), nullable=False)  # url|document|txt|md
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending|indexed|failed
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    content_hash: Mapped[str | None] = mapped_column(String(80))
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB)
    last_indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    chunks: Mapped[list["RawChunk"]] = relationship(
        "RawChunk", back_populates="source", cascade="all, delete-orphan"
    )
    jobs: Mapped[list["Job"]] = relationship(
        "Job", back_populates="source", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Source id={self.id[:8]} type={self.source_type} status={self.status}>"


# ---------------------------------------------------------------------------
# Raw chunks
# ---------------------------------------------------------------------------

class RawChunk(Base):
    __tablename__ = "raw_chunks"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    source_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_type: Mapped[str] = mapped_column(String(20), default="single")  # single|parent|child
    parent_chunk_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("raw_chunks.id", ondelete="SET NULL")
    )
    chunk_index: Mapped[int | None] = mapped_column(Integer)
    chunk_total: Mapped[int | None] = mapped_column(Integer)
    char_count: Mapped[int | None] = mapped_column(Integer)
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    source: Mapped["Source"] = relationship("Source", back_populates="chunks")
    children: Mapped[list["RawChunk"]] = relationship(
        "RawChunk", foreign_keys=[parent_chunk_id]
    )

    def __repr__(self) -> str:
        return f"<RawChunk id={self.id[:8]} type={self.chunk_type} chars={self.char_count}>"


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    source_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sources.id", ondelete="SET NULL")
    )
    job_type: Mapped[str] = mapped_column(String(20), nullable=False)  # scrape|parse|chunk|index|full
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending|running|done|failed
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    source: Mapped["Source | None"] = relationship("Source", back_populates="jobs")

    def __repr__(self) -> str:
        return f"<Job id={self.id[:8]} type={self.job_type} status={self.status}>"


# ---------------------------------------------------------------------------
# Query log
# ---------------------------------------------------------------------------

class QueryLog(Base):
    __tablename__ = "query_log"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str | None] = mapped_column(String(100))
    username: Mapped[str | None] = mapped_column(String(100))
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str | None] = mapped_column(Text)
    retrieval_mode: Mapped[str | None] = mapped_column(String(20))  # dense|sparse|hybrid
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    no_answer: Mapped[bool] = mapped_column(Boolean, default=False)
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    feedbacks: Mapped[list["Feedback"]] = relationship(
        "Feedback", back_populates="query_log", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<QueryLog id={self.id[:8]} q={self.question[:40]!r}>"


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------

class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    query_log_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("query_log.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str | None] = mapped_column(String(100))
    rating: Mapped[int] = mapped_column(SmallInteger, nullable=False)  # 1 (👍) or -1 (👎)
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    query_log: Mapped["QueryLog"] = relationship("QueryLog", back_populates="feedbacks")

    def __repr__(self) -> str:
        return f"<Feedback id={self.id[:8]} rating={self.rating}>"


# ---------------------------------------------------------------------------
# Evaluation datasets
# ---------------------------------------------------------------------------

class EvalDataset(Base):
    __tablename__ = "eval_datasets"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    dataset_type: Mapped[str] = mapped_column(String(20), nullable=False)  # synthetic|user
    file_path: Mapped[str | None] = mapped_column(Text)
    row_count: Mapped[int] = mapped_column(Integer, default=0)
    invalid_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    runs: Mapped[list["EvaluationRun"]] = relationship(
        "EvaluationRun", back_populates="dataset"
    )

    def __repr__(self) -> str:
        return f"<EvalDataset id={self.id[:8]} name={self.name!r} rows={self.row_count}>"


# ---------------------------------------------------------------------------
# Evaluation runs
# ---------------------------------------------------------------------------

class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    dataset_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("eval_datasets.id", ondelete="SET NULL")
    )
    chunking_strategy: Mapped[str | None] = mapped_column(String(50))
    embedding_model: Mapped[str | None] = mapped_column(String(100))
    retrieval_mode: Mapped[str | None] = mapped_column(String(20))
    config_snapshot: Mapped[dict | None] = mapped_column(JSONB)
    metrics: Mapped[dict | None] = mapped_column(JSONB)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    dataset: Mapped["EvalDataset | None"] = relationship("EvalDataset", back_populates="runs")

    def __repr__(self) -> str:
        return f"<EvaluationRun id={self.id[:8]} strategy={self.chunking_strategy}>"
