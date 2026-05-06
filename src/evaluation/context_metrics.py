"""Context evaluation metrics: Context Precision & Recall (heuristic + LLM-judge)."""
from __future__ import annotations

import re


def _keyword_overlap(text: str, reference: str) -> float:
    """Fraction of reference keywords that appear in text."""
    ref_words = set(re.findall(r"\w+", reference.lower()))
    if not ref_words:
        return 0.0
    text_lower = text.lower()
    return sum(1 for w in ref_words if w in text_lower) / len(ref_words)


# ──────────────────────────────────────────────────────────────────────
#  Heuristic implementations
# ──────────────────────────────────────────────────────────────────────

def _heuristic_precision(contexts: list[str], ground_truth: str) -> float:
    """Fraction of context chunks that contain ground_truth keywords."""
    if not contexts:
        return 0.0
    scores = [_keyword_overlap(ctx, ground_truth) for ctx in contexts]
    relevant = sum(1 for s in scores if s >= 0.3)
    return relevant / len(contexts)


def _heuristic_recall(contexts: list[str], ground_truth: str) -> float:
    """Max keyword overlap across all context chunks (proxy for recall)."""
    if not contexts:
        return 0.0
    scores = [_keyword_overlap(ctx, ground_truth) for ctx in contexts]
    return max(scores)


# ──────────────────────────────────────────────────────────────────────
#  LLM-judge helpers (RAGAS-style)
# ──────────────────────────────────────────────────────────────────────

def _llm_judge_precision(question: str, contexts: list[str], judge_llm) -> float:
    """Ask LLM to judge how many contexts are relevant."""
    relevant = 0
    for ctx in contexts:
        prompt = (
            f"Question: {question}\n"
            f"Context: {ctx[:500]}\n"
            "Is this context relevant to answering the question? Answer yes or no."
        )
        try:
            answer = judge_llm.generate_sync("You are a relevance judge.", prompt)
            if "yes" in answer.lower():
                relevant += 1
        except Exception:
            pass
    return relevant / len(contexts) if contexts else 0.0


def _llm_judge_recall(question: str, contexts: list[str], ground_truth: str, judge_llm) -> float:
    """Ask LLM if ground_truth can be derived from contexts."""
    combined = "\n\n".join(contexts[:5])
    prompt = (
        f"Question: {question}\n"
        f"Ground truth answer: {ground_truth}\n"
        f"Available context:\n{combined[:1000]}\n"
        "Can the ground truth answer be derived from the context? Answer yes or no."
    )
    try:
        answer = judge_llm.generate_sync("You are an evaluation judge.", prompt)
        return 1.0 if "yes" in answer.lower() else 0.0
    except Exception:
        return _heuristic_recall(contexts, ground_truth)


# ──────────────────────────────────────────────────────────────────────
#  Public API
# ──────────────────────────────────────────────────────────────────────

def context_precision(
    question: str,
    contexts: list[str],
    ground_truth: str,
    judge_llm=None,
) -> float:
    """Fraction of retrieved context chunks that are relevant.

    If judge_llm provided: use RAGAS-style LLM judge.
    Else: heuristic based on keyword overlap.
    """
    if judge_llm is not None:
        return _llm_judge_precision(question, contexts, judge_llm)
    return _heuristic_precision(contexts, ground_truth)


def context_recall(
    question: str,
    contexts: list[str],
    ground_truth: str,
    judge_llm=None,
) -> float:
    """Whether ground_truth information is present in the retrieved contexts.

    If judge_llm provided: use RAGAS-style LLM judge.
    Else: heuristic — max keyword overlap.
    """
    if judge_llm is not None:
        return _llm_judge_recall(question, contexts, ground_truth, judge_llm)
    return _heuristic_recall(contexts, ground_truth)


def compute_all(
    questions: list[str],
    contexts_list: list[list[str]],
    ground_truths: list[str],
    judge_llm=None,
) -> dict:
    """Compute context precision and recall averaged over queries."""
    n = len(questions)
    if n == 0:
        return {}

    prec_scores = [
        context_precision(q, ctxs, gt, judge_llm)
        for q, ctxs, gt in zip(questions, contexts_list, ground_truths)
    ]
    rec_scores = [
        context_recall(q, ctxs, gt, judge_llm)
        for q, ctxs, gt in zip(questions, contexts_list, ground_truths)
    ]
    return {
        "context_precision": round(sum(prec_scores) / n, 4),
        "context_recall": round(sum(rec_scores) / n, 4),
        "n_queries": n,
    }
