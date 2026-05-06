"""Orchestrates a full evaluation run over an EvalDatasetModel."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.retrieval_pipeline import RetrievalPipeline
    from src.generation.answer_generator import AnswerGenerator
    from src.evaluation.dataset.schema import EvalDatasetModel


async def run_evaluation(
    dataset: "EvalDatasetModel",
    retrieval_pipeline: "RetrievalPipeline",
    answer_generator: "AnswerGenerator",
    config_snapshot: dict | None = None,
    top_k: int = 3,
    save_to_db: bool = True,
) -> dict:
    """Run a full evaluation and return metrics dict.

    For each row in dataset:
      1. Retrieve chunks via retrieval_pipeline
      2. Generate answer if ground_truth available
      3. Compute retrieval & generation metrics

    Optionally saves an EvaluationRun record to DB.
    """
    from src.evaluation.retrieval_metrics import compute_all as ret_metrics
    from src.evaluation.generation_metrics import compute_all as gen_metrics

    retrieval_rows: list[tuple[list[str], list[str]]] = []
    generation_rows: list[tuple[str, str]] = []
    questions_for_ctx: list[str] = []
    contexts_for_ctx: list[list[str]] = []
    gt_for_ctx: list[str] = []

    for row in dataset.rows:
        # Retrieval
        result = await retrieval_pipeline.run_async(row.question, top_k=top_k)
        chunks = result.get("results", [])
        retrieved_ids = [getattr(r, "chunk_id", "") for r in chunks]
        context_texts = [getattr(r, "text", "") for r in chunks]

        if row.expected_chunks:
            retrieval_rows.append((retrieved_ids, row.expected_chunks))

        # Context metrics
        if row.ground_truth:
            questions_for_ctx.append(row.question)
            contexts_for_ctx.append(context_texts)
            gt_for_ctx.append(row.ground_truth)

        # Generation
        if row.ground_truth:
            answer = await answer_generator.generate(row.question, chunks)
            generation_rows.append((answer.text, row.ground_truth))

    # ── Aggregate ──────────────────────────────────────────────────
    metrics: dict = {}

    if retrieval_rows:
        ret_ids_list = [r[0] for r in retrieval_rows]
        rel_ids_list = [r[1] for r in retrieval_rows]
        metrics["retrieval"] = ret_metrics(ret_ids_list, rel_ids_list, k=top_k)

    if generation_rows:
        preds = [g[0] for g in generation_rows]
        gts = [g[1] for g in generation_rows]
        metrics["generation"] = gen_metrics(preds, gts)

    if questions_for_ctx:
        from src.evaluation.context_metrics import compute_all as ctx_metrics
        metrics["context"] = ctx_metrics(questions_for_ctx, contexts_for_ctx, gt_for_ctx)

    # ── Persist to DB ──────────────────────────────────────────────
    if save_to_db:
        try:
            from src.storage.db_client import get_session
            from src.storage import eval_repo
            with get_session() as session:
                run = eval_repo.create_run(
                    session,
                    config_snapshot=config_snapshot,
                )
                eval_repo.finish_run(session, run.id, metrics)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Could not save eval run to DB: {e}")

    return metrics
