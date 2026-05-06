"""POST /eval/run, GET /eval/results."""
from fastapi import APIRouter, HTTPException, UploadFile, File, BackgroundTasks
from pydantic import BaseModel
from typing import Optional
import tempfile, os

router = APIRouter()

class EvalRunRequest(BaseModel):
    dataset_type: str = "synthetic"   # synthetic | user
    dataset_id: Optional[str] = None
    top_k: int = 3

class EvalRunResponse(BaseModel):
    run_id: str
    status: str

@router.post("/eval/run", response_model=EvalRunResponse)
async def start_evaluation(req: EvalRunRequest, background_tasks: BackgroundTasks):
    from src.storage.db_client import get_session
    from src.storage import eval_repo
    with get_session() as session:
        run = eval_repo.create_run(
            session,
            dataset_id=req.dataset_id,
            retrieval_mode="hybrid",
        )
        run_id = run.id
    # TODO: actually run in background
    return EvalRunResponse(run_id=run_id, status="started")

@router.get("/eval/results")
def get_eval_results(limit: int = 20):
    from src.storage.db_client import get_session
    from src.storage import eval_repo
    with get_session() as session:
        runs = eval_repo.list_runs(session, limit=limit)
        return [{"id": r.id, "started_at": r.started_at, "metrics": r.metrics,
                 "chunking_strategy": r.chunking_strategy, "embedding_model": r.embedding_model,
                 "finished_at": r.finished_at} for r in runs]

@router.post("/eval/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    from src.evaluation.dataset.user_dataset import load_csv
    from src.storage.db_client import get_session
    from src.storage import eval_repo
    from pathlib import Path
    
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        dataset, invalid = load_csv(tmp_path)
        save_path = Path("data/eval/user") / file.filename
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(content)
        
        with get_session() as session:
            ds = eval_repo.create_dataset(
                session, name=dataset.name, dataset_type="user",
                file_path=str(save_path), row_count=len(dataset.rows), invalid_count=invalid,
            )
        return {"dataset_id": ds.id, "rows": len(dataset.rows), "invalid": invalid}
    finally:
        os.unlink(tmp_path)