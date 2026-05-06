"""POST /query — main RAG endpoint."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from loguru import logger

router = APIRouter()

class QueryRequest(BaseModel):
    question: str
    user_id: Optional[str] = None
    username: Optional[str] = None
    top_k: int = 5
    retrieval_mode: Optional[str] = None  # override config

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    no_answer: bool
    latency_ms: int
    query_log_id: str
    debug: Optional[dict] = None

@router.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    import time
    t0 = time.perf_counter()
    
    from src.api.dependencies import get_retrieval_pipeline, get_answer_generator
    from src.storage.db_client import get_session
    from src.storage import query_log_repo
    
    try:
        pipeline = get_retrieval_pipeline()
        generator = get_answer_generator()
        
        # Retrieve
        retrieval_result = pipeline.run(req.question, top_k=req.top_k)
        chunks = retrieval_result["results"]
        
        # Generate
        answer = await generator.generate(req.question, chunks)
        
        # Log to DB
        with get_session() as session:
            log = query_log_repo.create(
                session,
                question=req.question,
                user_id=req.user_id,
                username=req.username,
                answer=answer.text,
                retrieval_mode=req.retrieval_mode or "hybrid",
                latency_ms=answer.latency_ms,
                no_answer=answer.no_answer,
                metadata={"debug": retrieval_result.get("debug")},
            )
            log_id = log.id
        
        return QueryResponse(
            answer=answer.text,
            sources=answer.sources,
            no_answer=answer.no_answer,
            latency_ms=answer.latency_ms,
            query_log_id=log_id,
            debug=retrieval_result.get("debug"),
        )
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))