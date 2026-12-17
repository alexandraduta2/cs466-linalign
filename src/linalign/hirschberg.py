"""Hirschberg's linear-space global alignment (linear gap costs).

Divide and conquer: score the top half of ``a`` forwards and the bottom half
backwards (keeping only one DP row each), pick the column where the optimal
path crosses the middle row, and recurse on the two halves. Small
sub-problems are solved directly with the full-matrix kernel.

Time O(mn) (about twice Needleman-Wunsch), memory O(min(m, n)).
"""

from __future__ import annotations

import numpy as np

from . import kernels as K
from .full import nw_ops
from .result import AlignmentResult, Stats, encode, finish, swap_ops, trivial_ops
from .scoring import Scoring

# Sub-problems with at most this many DP cells are solved with the full matrix.
# This bounds the extra memory to a constant (64 KiB of back-pointers).
BASE_CELLS = 1 << 16


def _hirschberg(a, b, sc: Scoring, out: list, stats: Stats) -> int:
    """Append the ops of an optimal alignment of a and b to ``out``; return its score."""
    m, n = a.shape[0], b.shape[0]
    if m == 0 or n == 0:
        if m + n:
            out.append(trivial_ops(m, n))
        return sc.gap_extend * (m + n)
    if m <= 1 or (m + 1) * (n + 1) <= BASE_CELLS:
        ops, score = nw_ops(a, b, sc, stats)
        out.append(ops)
        return score
    mid = m // 2
    top = a[:mid]
    bot = a[mid:][::-1].copy()
    brev = b[::-1].copy()
    f = np.empty(n + 1, dtype=np.int32)
    r = np.empty(n + 1, dtype=np.int32)
    stats.alloc(bot, brev, f, r)
    stats.cells += K.nw_last_row(top, b, sc.match, sc.mismatch, sc.gap_extend, f)
    stats.cells += K.nw_last_row(bot, brev, sc.match, sc.mismatch, sc.gap_extend, r)
    total = f.astype(np.int64) + r[::-1]
    j = int(np.argmax(total))
    best = int(total[j])
    stats.free(bot, brev, f, r)
    del bot, brev, f, r, total
    _hirschberg(a[:mid], b[:j], sc, out, stats)
    _hirschberg(a[mid:], b[j:], sc, out, stats)
    return best


def hirschberg_ops(a, b, sc: Scoring, stats: Stats) -> tuple[np.ndarray, int]:
    # Keep the DP rows along the shorter sequence.
    swapped = b.shape[0] > a.shape[0]
    if swapped:
        a, b = b, a
    out: list = []
    score = _hirschberg(a, b, sc, out, stats)
    ops = np.concatenate(out) if out else np.empty(0, dtype=np.uint8)
    return (swap_ops(ops) if swapped else ops), score


def hirschberg(a, b, scoring: Scoring | None = None) -> AlignmentResult:
    """Optimal global alignment with linear gaps in O(min(m, n)) memory."""
    sc = scoring or Scoring.linear()
    if not sc.is_linear:
        raise ValueError("hirschberg uses linear gaps: set gap_open=0 (or use myers_miller)")
    a, b = encode(a), encode(b)
    stats = Stats()
    ops, score = hirschberg_ops(a, b, sc, stats)
    return finish("hirschberg", a, b, ops, score, stats)
