import csv
from pathlib import Path
from loguru import logger
from src.evaluation.dataset.schema import EvalRow, EvalDatasetModel

def load_csv(path: str | Path) -> tuple[EvalDatasetModel, int]:
    """
    Load and validate a user-provided CSV.
    Required columns: question, ground_truth
    Optional: context, expected_chunks
    Returns (dataset, invalid_count).
    Invalid rows are logged and skipped.
    """
    rows = []
    invalid = 0
    path = Path(path)
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, 1):
            try:
                expected = None
                if "expected_chunks" in row and row["expected_chunks"]:
                    expected = [c.strip() for c in row["expected_chunks"].split("|")]
                rows.append(EvalRow(
                    question=row["question"],
                    ground_truth=row.get("ground_truth") or None,
                    context=row.get("context") or None,
                    expected_chunks=expected,
                ))
            except Exception as e:
                logger.warning(f"Invalid row {i}: {e}")
                invalid += 1
    name = path.stem
    return EvalDatasetModel(rows=rows, name=name, dataset_type="user"), invalid