"""Myers-Miller: optimal global alignment with affine gaps in linear space.

Myers, E. W. & Miller, W. (1988). Optimal alignments in linear space.
CABIOS 4(1), 11-17.

Like Hirschberg, the algorithm scores the top half of ``a`` forwards and the
bottom half backwards with O(n) memory and picks where the optimal path
crosses the middle row ``i*``. With affine gaps the path can cross in two ways:

* type 1: through a cell (i*, j) in any state, giving sub-problems
  (a[:i*], b[:j]) and (a[i*:], b[j:]);
* type 2: inside a deletion gap that covers rows i* and i*+1. Adding the
  forward and backward "ends in a deletion" scores counts that gap's opening
  twice, so one ``gap_open`` is added back. The two deleted residues are
  emitted directly and the sub-problems learn, through ``tb``/``te``, that a
  deletion touching their shared boundary is already open (open score 0).

Small sub-problems are solved with the full affine kernel, which supports the
same ``tb``/``te`` boundary conditions.

The same code runs inside a diagonal band (banded Myers-Miller): every pass is
restricted to the band, translated into each sub-problem's own coordinates.
Each recursion level costs O(m * W), so this simple version is
O(m W log(m / W)) time and O(n) memory; Chao, Pearson & Miller (1992) remove
the log factor.

Time O(mn) (about twice Gotoh), memory O(min(m, n)).
"""

from __future__ import annotations

import numpy as np

from . import kernels as K
from .full import clip_band, gotoh_ops
from .result import AlignmentResult, Stats, encode, finish, swap_ops, trivial_ops
from .scoring import Scoring

BASE_CELLS = 1 << 16

TWO_DELETIONS = np.array([K.OP_DEL, K.OP_DEL], dtype=np.uint8)


def _mm(a, b, sc: Scoring, tb: int, te: int, L: int, U: int, out: list, stats: Stats) -> int:
    """Append ops of an optimal (band-restricted) alignment; return its score."""
    G, H = sc.gap_open, sc.gap_extend
    m, n = a.shape[0], b.shape[0]
    if m == 0:
        if n:
            out.append(trivial_ops(0, n))
        return sc.gap(n)
    if n == 0:
        out.append(trivial_ops(m, 0))
        return max(tb, te) + H * m
    L, U = clip_band(L, U, m, n)
    if m <= 1 or n <= 1 or (m + 1) * (n + 1) <= BASE_CELLS:
        ops, score = gotoh_ops(a, b, sc, stats, tb=tb, te=te, L=L, U=U)
        out.append(ops)
        return score

    mid = m // 2
    top = a[:mid]
    bot = a[mid:][::-1].copy()
    brev = b[::-1].copy()
    CC = np.empty(n + 1, dtype=np.int32)
    DD = np.empty(n + 1, dtype=np.int32)
    RR = np.empty(n + 1, dtype=np.int32)
    SS = np.empty(n + 1, dtype=np.int32)
    stats.alloc(bot, brev, CC, DD, RR, SS)
    # Forward pass over the top half, backward pass over the bottom half.
    # In reversed coordinates the band (L, U) becomes (n-m-U, n-m-L).
    stats.cells += K.affine_last_row(top, b, sc.match, sc.mismatch, G, H, tb, L, U, CC, DD)
    stats.cells += K.affine_last_row(bot, brev, sc.match, sc.mismatch, G, H, te,
                                     (n - m) - U, (n - m) - L, RR, SS)
    type1 = CC.astype(np.int64) + RR[::-1]
    type2 = DD.astype(np.int64) + SS[::-1] - G
    j1 = int(np.argmax(type1))
    j2 = int(np.argmax(type2))
    best1, best2 = int(type1[j1]), int(type2[j2])
    stats.free(bot, brev, CC, DD, RR, SS)
    del bot, brev, CC, DD, RR, SS, type1, type2

    if best1 >= best2:
        j = j1
        _mm(a[:mid], b[:j], sc, tb, G, L, U, out, stats)
        off = j - mid
        _mm(a[mid:], b[j:], sc, G, te, L - off, U - off, out, stats)
        return best1
    j = j2
    _mm(a[:mid - 1], b[:j], sc, tb, 0, L, U, out, stats)
    out.append(TWO_DELETIONS)
    off = j - (mid + 1)
    _mm(a[mid + 1:], b[j:], sc, 0, te, L - off, U - off, out, stats)
    return best2


def myers_miller_ops(a, b, sc: Scoring, stats: Stats,
                     L: int | None = None, U: int | None = None) -> tuple[np.ndarray, int]:
    """Myers-Miller on encoded sequences, optionally inside band (L, U)."""
    m, n = a.shape[0], b.shape[0]
    L = -m if L is None else L
    U = n if U is None else U
    # Keep the DP rows along the shorter sequence (swapping mirrors the band).
    swapped = n > m
    if swapped:
        a, b = b, a
        L, U = -U, -L
    out: list = []
    G = sc.gap_open
    score = _mm(a, b, sc, G, G, L, U, out, stats)
    ops = np.concatenate(out) if out else np.empty(0, dtype=np.uint8)
    return (swap_ops(ops) if swapped else ops), score


def myers_miller(a, b, scoring: Scoring | None = None) -> AlignmentResult:
    """Optimal global alignment with affine gaps in O(min(m, n)) memory."""
    sc = scoring or Scoring()
    a, b = encode(a), encode(b)
    stats = Stats()
    ops, score = myers_miller_ops(a, b, sc, stats)
    return finish("myers-miller", a, b, ops, score, stats)
