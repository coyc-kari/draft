"""CRUD endpoints for /sources."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

router = APIRouter()

class SourceCreate(BaseModel):
    url: Optional[str] = None
    file_path: Optional[str] = None
    title: Optional[str] = None
    source_type: str   # url|document|txt|md

class SourceResponse(BaseModel):
    id: str
    url: Optional[str]
    title: Optional[str]
    source_type: str
    status: str
    chunk_count: int

@router.get("/sources", response_model=list[SourceResponse])
def list_sources(status: Optional[str] = None, source_type: Optional[str] = None):
    from src.storage.db_client import get_session
    from src.storage import sources_repo
    with get_session() as session:
        sources = sources_repo.list_all(session, status=status, source_type=source_type)
        return [SourceResponse(
            id=s.id, url=s.url, title=s.title, source_type=s.source_type,
            status=s.status, chunk_count=s.chunk_count,
        ) for s in sources]

@router.post("/sources", response_model=SourceResponse, status_code=201)
def create_source(req: SourceCreate):
    from src.storage.db_client import get_session
    from src.storage import sources_repo
    with get_session() as session:
        s = sources_repo.create(session, **req.model_dump())
        return SourceResponse(
            id=s.id, url=s.url, title=s.title, source_type=s.source_type,
            status=s.status, chunk_count=s.chunk_count,
        )

@router.delete("/sources/{source_id}", status_code=204)
def delete_source(source_id: str):
    from src.storage.db_client import get_session
    from src.storage import sources_repo
    with get_session() as session:
        ok = sources_repo.delete(session, source_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Source not found")

@router.post("/sources/{source_id}/reindex")
def reindex_source(source_id: str):
    from src.storage.db_client import get_session
    from src.storage import sources_repo
    with get_session() as session:
        s = sources_repo.update_status(session, source_id, "pending")
        if not s:
            raise HTTPException(status_code=404, detail="Source not found")
    return {"status": "queued"}

@router.get("/sources/stats")
def source_stats():
    from src.storage.db_client import get_session
    from src.storage import sources_repo
    with get_session() as session:
        return sources_repo.count_by_status(session)