"""Full-matrix baselines: Needleman-Wunsch (linear gaps) and Gotoh (affine gaps).

Both keep one byte of back-pointers per DP cell, so memory is (m+1)(n+1) bytes
plus O(n) score rows. That is the leanest common full-matrix layout, which makes
the comparison with the linear-space methods fair (storing int32 score matrices
instead would need 4-12x more).
"""

from __future__ import annotations

import numpy as np

from . import kernels as K
from .result import AlignmentResult, Stats, encode, finish, trivial_ops
from .scoring import Scoring


def clip_band(L: int, U: int, m: int, n: int) -> tuple[int, int]:
    """Clip a diagonal band to the matrix and check it contains both corners."""
    L = max(L, -m)
    U = min(U, n)
    if L > min(0, n - m) or U < max(0, n - m):
        raise ValueError(f"band {L}..{U} must include diagonals 0 and {n - m}")
    return L, U


def band_width(L: int, U: int, n: int) -> int:
    return min(U - L, n) + 1


def nw_ops(a: np.ndarray, b: np.ndarray, sc: Scoring, stats: Stats) -> tuple[np.ndarray, int]:
    """Full NW on encoded sequences; returns (ops, score)."""
    m, n = a.shape[0], b.shape[0]
    if m == 0 or n == 0:
        return trivial_ops(m, n), sc.gap_extend * (m + n)
    ptr = np.empty((m + 1, n + 1), dtype=np.uint8)
    row = np.empty(n + 1, dtype=np.int32)
    stats.alloc(ptr, row)
    score = K.nw_fill(a, b, sc.match, sc.mismatch, sc.gap_extend, row, ptr)
    stats.cells += (m + 1) * (n + 1)
    ops = np.empty(m + n, dtype=np.uint8)
    k = K.nw_traceback(ptr, m, n, ops)
    stats.free(ptr, row)
    del ptr, row
    return ops[:k][::-1].copy(), int(score)


def gotoh_ops(a: np.ndarray, b: np.ndarray, sc: Scoring, stats: Stats,
              tb: int | None = None, te: int | None = None,
              L: int | None = None, U: int | None = None) -> tuple[np.ndarray, int]:
    """Affine DP with traceback on encoded sequences, inside an optional band.

    ``tb``/``te`` are the gap-open scores for a deletion run touching the
    top-left / bottom-right corner (default: the normal ``gap_open``).
    Returns (ops, score).
    """
    G, H = sc.gap_open, sc.gap_extend
    tb = G if tb is None else tb
    te = G if te is None else te
    m, n = a.shape[0], b.shape[0]
    if m == 0:
        return trivial_ops(0, n), sc.gap(n)
    if n == 0:
        return trivial_ops(m, 0), max(tb, te) + H * m
    L = -m if L is None else L
    U = n if U is None else U
    L, U = clip_band(L, U, m, n)
    ptr = np.empty((m + 1, band_width(L, U, n)), dtype=np.uint8)
    rows = [np.empty(n + 1, dtype=np.int32) for _ in range(6)]
    ends = np.empty(3, dtype=np.int64)
    stats.alloc(ptr, *rows)
    stats.cells += K.gotoh_fill(a, b, sc.match, sc.mismatch, G, H, tb, L, U, ptr, *rows, ends)
    candidates = (int(ends[0]), int(ends[1]) - G + te, int(ends[2]))
    state = max(range(3), key=lambda s: (candidates[s], -s))
    ops = np.empty(m + n, dtype=np.uint8)
    k = K.gotoh_traceback(ptr, L, m, n, state, ops)
    stats.free(ptr, *rows)
    del ptr, rows
    return ops[:k][::-1].copy(), candidates[state]


def needleman_wunsch(a, b, scoring: Scoring | None = None) -> AlignmentResult:
    """Full-matrix global alignment with linear gaps (gap_open must be 0)."""
    sc = scoring or Scoring.linear()
    if not sc.is_linear:
        raise ValueError("needleman_wunsch uses linear gaps: set gap_open=0")
    a, b = encode(a), encode(b)
    stats = Stats()
    ops, score = nw_ops(a, b, sc, stats)
    return finish("needleman-wunsch", a, b, ops, score, stats)


def gotoh(a, b, scoring: Scoring | None = None) -> AlignmentResult:
    """Full-matrix global alignment with affine gaps."""
    sc = scoring or Scoring()
    a, b = encode(a), encode(b)
    stats = Stats()
    ops, score = gotoh_ops(a, b, sc, stats)
    return finish("gotoh", a, b, ops, score, stats)
