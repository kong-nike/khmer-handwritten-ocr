"""CER and WER evaluation metrics for Khmer Handwritten Text Recognition.

Implements exact corpus-level Levenshtein edit distance so scoring is
deterministic and does not depend on external packages.
Both predictions and references are normalized to Unicode NFC (and U+200B
removed) before scoring, per project requirements.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

from .text_utils import canonical_script_tag, normalize_text


def levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    # Rolling 1D DP row for low memory usage
    prev = list(range(m + 1))
    curr = [0] * (m + 1)

    for i in range(1, n + 1):
        curr[0] = i
        r_item = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_item == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, curr = curr, prev

    return prev[m]


def compute_cer(references: Iterable[str], predictions: Iterable[str]) -> float:
    """Compute corpus-level Character Error Rate (CER) after NFC normalization.

    Returns a fraction in [0, +inf), e.g., 0.116 == 11.6% CER.
    """
    total_edits = 0
    total_chars = 0
    for ref, pred in zip(references, predictions):
        r = normalize_text(ref)
        p = normalize_text(pred)
        total_edits += levenshtein_distance(r, p)
        total_chars += len(r)
    if total_chars == 0:
        return 0.0
    return total_edits / total_chars


def compute_wer(references: Iterable[str], predictions: Iterable[str]) -> float:
    """Compute corpus-level Word Error Rate (WER) after NFC normalization.

    Note: Khmer does not always use spaces between words. Whitespace-delimited
    WER is still reported as a standard comparable metric alongside CER (main).
    """
    total_edits = 0
    total_words = 0
    for ref, pred in zip(references, predictions):
        r_words = normalize_text(ref).split()
        p_words = normalize_text(pred).split()
        total_edits += levenshtein_distance(r_words, p_words)
        total_words += len(r_words)
    if total_words == 0:
        return 0.0
    return total_edits / total_words


def evaluate_predictions(
    references: Sequence[str],
    predictions: Sequence[str],
    scripts: Sequence[str | None] | None = None,
    line_ids: Sequence[str] | None = None,
    max_error_examples: int = 15,
) -> dict:
    """Compute overall CER/WER, per-script CER/WER, and top error examples."""
    if len(references) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(predictions)} predictions"
        )

    n = len(references)
    ids = list(line_ids) if line_ids is not None else [str(i) for i in range(n)]
    raw_scripts = list(scripts) if scripts is not None else [None] * n

    norm_refs = [normalize_text(r) for r in references]
    norm_preds = [normalize_text(p) for p in predictions]
    tags = [canonical_script_tag(s, r) for s, r in zip(raw_scripts, norm_refs)]

    total_char_edits = 0
    total_chars = 0
    total_word_edits = 0
    total_words = 0
    exact_matches = 0

    by_script: dict[str, dict[str, int]] = defaultdict(
        lambda: {"count": 0, "char_edits": 0, "chars": 0, "word_edits": 0, "words": 0, "exact": 0}
    )
    errors: list[dict] = []

    for line_id, ref, pred, tag in zip(ids, norm_refs, norm_preds, tags):
        c_edits = levenshtein_distance(ref, pred)
        c_len = len(ref)
        r_words = ref.split()
        p_words = pred.split()
        w_edits = levenshtein_distance(r_words, p_words)
        w_len = len(r_words)
        is_exact = ref == pred

        total_char_edits += c_edits
        total_chars += c_len
        total_word_edits += w_edits
        total_words += w_len
        if is_exact:
            exact_matches += 1

        bucket = by_script[tag]
        bucket["count"] += 1
        bucket["char_edits"] += c_edits
        bucket["chars"] += c_len
        bucket["word_edits"] += w_edits
        bucket["words"] += w_len
        if is_exact:
            bucket["exact"] += 1

        if not is_exact:
            sample_cer = (c_edits / c_len) if c_len > 0 else (0.0 if c_edits == 0 else 1.0)
            errors.append(
                {
                    "line_id": str(line_id),
                    "script": tag,
                    "reference": ref,
                    "prediction": pred,
                    "char_edits": c_edits,
                    "cer": round(sample_cer, 4),
                }
            )

    errors.sort(key=lambda e: (e["char_edits"], e["cer"]), reverse=True)

    script_metrics: dict[str, dict] = {}
    for tag in ("khmer", "latin", "mixed", "other"):
        if tag not in by_script:
            continue
        b = by_script[tag]
        script_metrics[tag] = {
            "count": b["count"],
            "cer": round(b["char_edits"] / b["chars"], 6) if b["chars"] else 0.0,
            "wer": round(b["word_edits"] / b["words"], 6) if b["words"] else 0.0,
            "exact_match": round(b["exact"] / b["count"], 6) if b["count"] else 0.0,
        }

    return {
        "num_samples": n,
        "cer": round(total_char_edits / total_chars, 6) if total_chars else 0.0,
        "wer": round(total_word_edits / total_words, 6) if total_words else 0.0,
        "exact_match": round(exact_matches / n, 6) if n else 0.0,
        "total_char_edits": total_char_edits,
        "total_chars": total_chars,
        "total_word_edits": total_word_edits,
        "total_words": total_words,
        "by_script": script_metrics,
        "error_examples": errors[:max_error_examples],
    }
