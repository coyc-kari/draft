"""POST /feedback — user thumbs up/down."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

router = APIRouter()

class FeedbackRequest(BaseModel):
    query_log_id: str
    rating: int   # 1 or -1
    user_id: Optional[str] = None
    comment: Optional[str] = None

class FeedbackResponse(BaseModel):
    feedback_id: str
    status: str

@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(req: FeedbackRequest):
    from src.storage.db_client import get_session
    from src.storage import feedback_repo
    
    if req.rating not in (1, -1):
        raise HTTPException(status_code=422, detail="rating must be 1 or -1")
    
    with get_session() as session:
        fb = feedback_repo.create(
            session,
            query_log_id=req.query_log_id,
            rating=req.rating,
            user_id=req.user_id,
            comment=req.comment,
        )
        return FeedbackResponse(feedback_id=fb.id, status="ok")