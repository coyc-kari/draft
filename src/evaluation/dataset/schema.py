from pydantic import BaseModel
from typing import Optional

class EvalRow(BaseModel):
    question: str
    ground_truth: Optional[str] = None
    context: Optional[str] = None          # reference context
    expected_chunks: Optional[list[str]] = None  # expected chunk IDs or text snippets

class EvalDatasetModel(BaseModel):
    rows: list[EvalRow]
    name: str
    dataset_type: str = "user"  # user | synthetic