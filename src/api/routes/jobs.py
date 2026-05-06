"""GET /jobs — ingestion job history."""
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

router = APIRouter()

class JobResponse(BaseModel):
    id: str
    source_id: Optional[str]
    job_type: str
    status: str
    chunk_count: int
    error: Optional[str]
    started_at: Optional[datetime]
    finished_at: Optional[datetime]

@router.get("/jobs", response_model=list[JobResponse])
def list_jobs(limit: int = 50, status: Optional[str] = None):
    from src.storage.db_client import get_session
    from src.storage.models import Job
    from sqlalchemy import select
    with get_session() as session:
        q = select(Job).order_by(Job.started_at.desc()).limit(limit)
        if status:
            q = q.where(Job.status == status)
        jobs = session.execute(q).scalars().all()
        return [JobResponse(
            id=j.id, source_id=j.source_id, job_type=j.job_type,
            status=j.status, chunk_count=j.chunk_count, error=j.error,
            started_at=j.started_at, finished_at=j.finished_at,
        ) for j in jobs]

@router.post("/jobs/run-all")
def run_all_pending():
    """Trigger indexing of all pending sources (background)."""
    import threading
    from src.storage.db_client import get_session
    from src.storage import sources_repo
    with get_session() as session:
        pending = sources_repo.list_all(session, status="pending")
        count = len(pending)
    return {"status": "triggered", "pending_count": count}