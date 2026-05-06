"""GET /analytics — usage stats and insights."""
from fastapi import APIRouter
from typing import Optional

router = APIRouter()

@router.get("/analytics")
def get_analytics(days: int = 7):
    from src.storage.db_client import get_session
    from src.storage import query_log_repo, feedback_repo
    with get_session() as session:
        return {
            "queries_today": query_log_repo.count_today(session),
            "avg_latency_ms": query_log_repo.avg_latency_ms(session, days=days),
            "no_answer_count": query_log_repo.count_no_answer(session, days=days),
            "feedback_stats": feedback_repo.count_stats(session, days=days),
            "top_questions": query_log_repo.top_questions(session, days=days, limit=10),
        }