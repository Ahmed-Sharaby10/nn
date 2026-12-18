"""
CTC Decoding Utilities:
  1. Greedy Decoding (fast, used during training/validation).
  2. Prefix Beam Search Decoding (higher accuracy at evaluation/inference time).
"""

import math
from collections import defaultdict
from typing import List, Tuple

import numpy as np
import torch

from src.dataset import CharsetVocab


def ctc_greedy_decode(log_probs: torch.Tensor, vocab: CharsetVocab) -> List[str]:
    """
    Decode a batch of CTC log-probabilities of shape (T, B, C) using argmax + collapse repeats.
    """
    # (T, B) -> (B, T)
    best_paths = log_probs.argmax(dim=2).transpose(0, 1).detach().cpu().tolist()
    results: List[str] = []
    for path in best_paths:
        collapsed: List[int] = []
        prev = None
        for idx in path:
            if idx != vocab.blank_idx and idx != prev:
                collapsed.append(idx)
            prev = idx
        results.append(vocab.decode_indices(collapsed))
    return results


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_beam_search_single(
    log_probs_tc: np.ndarray, vocab: CharsetVocab, beam_width: int = 10
) -> str:
    """
    Standard CTC prefix beam search for a single sequence of shape (T, C).
    """
    T, C = log_probs_tc.shape
    blank = vocab.blank_idx

    # beams[prefix_tuple] = (log_prob_ending_in_blank, log_prob_ending_in_non_blank)
    beams: dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(T):
        next_beams: dict[Tuple[int, ...], Tuple[float, float]] = defaultdict(
            lambda: (-math.inf, -math.inf)
        )
        # Prune vocabulary to top-k tokens at step t for speed
        top_c = np.argsort(log_probs_tc[t])[-min(C, max(beam_width, 10)) :]

        for prefix, (p_b, p_nb) in beams.items():
            p_tot = _log_add(p_b, p_nb)
            for c in top_c:
                c = int(c)
                p_c = float(log_probs_tc[t, c])
                if c == blank:
                    nb_b, nb_nb = next_beams[prefix]
                    next_beams[prefix] = (_log_add(nb_b, p_tot + p_c), nb_nb)
                else:
                    end_t = prefix[-1] if prefix else None
                    new_prefix = prefix + (c,)
                    nb_b, nb_nb = next_beams[new_prefix]
                    if c == end_t:
                        # Only extend from blank to avoid merging repeated chars
                        next_beams[new_prefix] = (nb_b, _log_add(nb_nb, p_b + p_c))
                        # Also allow staying on same prefix from non-blank
                        s_b, s_nb = next_beams[prefix]
                        next_beams[prefix] = (s_b, _log_add(s_nb, p_nb + p_c))
                    else:
                        next_beams[new_prefix] = (nb_b, _log_add(nb_nb, p_tot + p_c))

        # Keep top beam_width prefixes
        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda kv: _log_add(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_width]
        )

    best_prefix = max(beams.items(), key=lambda kv: _log_add(kv[1][0], kv[1][1]))[0]
    return vocab.decode_indices(best_prefix)


def ctc_beam_search_decode(
    log_probs: torch.Tensor, vocab: CharsetVocab, beam_width: int = 10
) -> List[str]:
    """Decode a batch (T, B, C) using CTC prefix beam search."""
    arr = log_probs.detach().cpu().numpy()  # (T, B, C)
    B = arr.shape[1]
    return [ctc_beam_search_single(arr[:, b, :], vocab, beam_width=beam_width) for b in range(B)]
