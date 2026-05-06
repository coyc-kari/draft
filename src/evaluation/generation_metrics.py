"""Generation evaluation metrics: F1, BLEU, ROUGE-L, BERTScore."""
from __future__ import annotations

import re
from collections import Counter


# ──────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# ──────────────────────────────────────────────────────────────────────
#  Individual metrics
# ──────────────────────────────────────────────────────────────────────

def answer_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 between prediction and ground_truth."""
    pred_tokens = _tokenize(prediction)
    gt_tokens = _tokenize(ground_truth)
    if not pred_tokens or not gt_tokens:
        return float(pred_tokens == gt_tokens)

    pred_counter = Counter(pred_tokens)
    gt_counter = Counter(gt_tokens)
    common = pred_counter & gt_counter
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def bleu_score(prediction: str, ground_truth: str) -> float:
    """BLEU-1 to BLEU-4 average using nltk (falls back to BLEU-1 if nltk absent)."""
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        hypothesis = _tokenize(prediction)
        reference = _tokenize(ground_truth)
        if not hypothesis or not reference:
            return 0.0
        sf = SmoothingFunction().method1
        return sentence_bleu([reference], hypothesis, smoothing_function=sf)
    except ImportError:
        # Fallback: unigram precision
        pred_tokens = _tokenize(prediction)
        gt_tokens = set(_tokenize(ground_truth))
        if not pred_tokens:
            return 0.0
        return sum(1 for t in pred_tokens if t in gt_tokens) / len(pred_tokens)


def rouge_l(prediction: str, ground_truth: str) -> float:
    """ROUGE-L F1 using rouge_score (falls back to LCS-based impl)."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        scores = scorer.score(ground_truth, prediction)
        return scores["rougeL"].fmeasure
    except ImportError:
        # Fallback: LCS-based
        pred = _tokenize(prediction)
        gt = _tokenize(ground_truth)
        if not pred or not gt:
            return 0.0
        lcs_len = _lcs_length(pred, gt)
        p = lcs_len / len(pred)
        r = lcs_len / len(gt)
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Compute LCS length (O(n*m) DP)."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def bert_score_f1(
    predictions: list[str],
    references: list[str],
    lang: str = "ru",
) -> list[float]:
    """BERTScore F1 using bert_score package. Falls back to token-F1 if unavailable."""
    try:
        from bert_score import score as bscore
        _, _, F1 = bscore(predictions, references, lang=lang, verbose=False)
        return F1.tolist()
    except ImportError:
        return [answer_f1(p, r) for p, r in zip(predictions, references)]


# ──────────────────────────────────────────────────────────────────────
#  Aggregate
# ──────────────────────────────────────────────────────────────────────

def compute_all(predictions: list[str], ground_truths: list[str]) -> dict:
    """Compute all generation metrics averaged over queries.

    Returns dict with keys: f1, bleu, rouge_l, bert_score_f1.
    """
    n = len(predictions)
    if n == 0:
        return {}

    f1_scores = [answer_f1(p, g) for p, g in zip(predictions, ground_truths)]
    bleu_scores = [bleu_score(p, g) for p, g in zip(predictions, ground_truths)]
    rouge_scores = [rouge_l(p, g) for p, g in zip(predictions, ground_truths)]
    bs_f1 = bert_score_f1(predictions, ground_truths)

    return {
        "f1": round(sum(f1_scores) / n, 4),
        "bleu": round(sum(bleu_scores) / n, 4),
        "rouge_l": round(sum(rouge_scores) / n, 4),
        "bert_score_f1": round(sum(bs_f1) / n, 4),
        "n_queries": n,
    }
