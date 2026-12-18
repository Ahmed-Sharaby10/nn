"""
Evaluation Metrics for Handwritten OCR:
  - Character Error Rate (CER): total character Levenshtein edits / total reference chars
  - Word Error Rate (WER): total word Levenshtein edits / total reference words
Pure Python implementation (transparent & zero external dependencies).
"""

from typing import Dict, List, Sequence


def levenshtein_distance(ref: Sequence, hyp: Sequence) -> int:
    """Standard dynamic-programming Levenshtein edit distance."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        r_i = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_i == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + cost, # substitution
            )
        prev = curr
    return prev[m]


def compute_cer_wer(
    references: List[str], hypotheses: List[str]
) -> Dict[str, float]:
    """Compute corpus-level CER and WER across paired reference/hypothesis strings."""
    assert len(references) == len(hypotheses), "Mismatched ref/hyp lengths"
    char_edits = 0
    total_chars = 0
    word_edits = 0
    total_words = 0

    for ref, hyp in zip(references, hypotheses):
        ref_clean = ref.strip()
        hyp_clean = hyp.strip()
        char_edits += levenshtein_distance(ref_clean, hyp_clean)
        total_chars += len(ref_clean)

        ref_words = ref_clean.split()
        hyp_words = hyp_clean.split()
        word_edits += levenshtein_distance(ref_words, hyp_words)
        total_words += len(ref_words)

    cer = char_edits / max(total_chars, 1)
    wer = word_edits / max(total_words, 1)
    return {
        "cer": cer,
        "wer": wer,
        "char_edits": char_edits,
        "total_chars": total_chars,
        "word_edits": word_edits,
        "total_words": total_words,
    }
