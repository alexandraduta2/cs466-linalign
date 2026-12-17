"""Banded affine-gap alignment, with band doubling and an optimality certificate.

A band of half-width ``w`` keeps the diagonals
``min(0, n-m) - w <= j - i <= max(0, n-m) + w``; it always contains both corners.

* ``banded_gotoh``: full back-pointers inside the band, O(n w) time and memory.
* ``banded_myers_miller``: Myers-Miller restricted to the band, O(n) memory.

With ``w=None`` both run in *auto* mode: start at ``w0`` and double the width
until the band score is certified optimal (or the band covers the whole
matrix, which makes it exact).

Certificate
-----------
Any path that touches diagonal ``d`` starts on diagonal 0 and ends on ``n-m``,
so it uses at least ``k(d) = |d| + |d - (n-m)|`` gap columns and at most
``floor((m + n - k) / 2)`` aligned pairs. Its score is therefore at most::

    bound(d) = match * floor((m + n - k) / 2) + gap_extend * k + gap_open

which decreases as ``d`` moves away from the band. If the band optimum is at
least ``bound(U + 1)`` and ``bound(L - 1)``, no path leaving the band can beat
it, so it is the global optimum. Requires match >= mismatch and gap scores <= 0
(enforced by ``Scoring``).
"""

from __future__ import annotations

from .full import clip_band, gotoh_ops
from .myers_miller import myers_miller_ops
from .result import AlignmentResult, Stats, encode, finish
from .scoring import Scoring

DEFAULT_W0 = 32


def band_for(m: int, n: int, w: int) -> tuple[int, int]:
    """Diagonal band of half-width ``w`` around the corner-to-corner diagonals."""
    if w < 0:
        raise ValueError("band half-width must be >= 0")
    return clip_band(min(0, n - m) - w, max(0, n - m) + w, m, n)


def is_full_band(L: int, U: int, m: int, n: int) -> bool:
    return L <= -m and U >= n


def outside_bound(m: int, n: int, d: int, sc: Scoring) -> int:
    """Upper bound on the score of any alignment path that touches diagonal d."""
    k = abs(d) + abs(d - (n - m))
    pairs = (m + n - k) // 2
    return sc.match * pairs + sc.gap_extend * k + (sc.gap_open if k > 0 else 0)


def certify(score: int, m: int, n: int, L: int, U: int, sc: Scoring) -> bool:
    """True if ``score`` (optimal inside band L..U) is provably the global optimum."""
    bounds = []
    if U + 1 <= n:
        bounds.append(outside_bound(m, n, U + 1, sc))
    if L - 1 >= -m:
        bounds.append(outside_bound(m, n, L - 1, sc))
    return all(score >= x for x in bounds)


def _run(kind: str, a, b, sc: Scoring, L: int, U: int, stats: Stats):
    if kind == "banded-gotoh":
        return gotoh_ops(a, b, sc, stats, L=L, U=U)
    return myers_miller_ops(a, b, sc, stats, L=L, U=U)


def _ptr_bytes(m: int, n: int, L: int, U: int) -> int:
    """Back-pointer bytes banded Gotoh needs for band (L, U)."""
    return (m + 1) * (min(U - L, n) + 1)


def _banded(kind: str, a, b, sc: Scoring, w: int | None, w0: int,
            max_bytes: int | None = None) -> AlignmentResult:
    a, b = encode(a), encode(b)
    m, n = a.shape[0], b.shape[0]
    stats = Stats()
    if m == 0 or n == 0:
        ops, score = gotoh_ops(a, b, sc, stats)
        return finish(kind, a, b, ops, score, stats, band=(-m, n),
                      certified_optimal=True, band_rounds=0)
    if w is not None:
        L, U = band_for(m, n, w)
        ops, score = _run(kind, a, b, sc, L, U, stats)
        cert = is_full_band(L, U, m, n) or certify(score, m, n, L, U, sc)
        return finish(kind, a, b, ops, score, stats, band=(L, U),
                      certified_optimal=cert, band_rounds=1)
    w = max(int(w0), 1)
    rounds = 0
    last = None
    while True:
        L, U = band_for(m, n, w)
        if (kind == "banded-gotoh" and max_bytes is not None and last is not None
                and _ptr_bytes(m, n, L, U) > max_bytes):
            # The next band would exceed the memory cap: stop and report the
            # best band result so far, marked as not certified.
            ops, score, bL, bU = last
            return finish(kind, a, b, ops, score, stats, band=(bL, bU),
                          certified_optimal=False, band_rounds=rounds)
        rounds += 1
        ops, score = _run(kind, a, b, sc, L, U, stats)
        full = is_full_band(L, U, m, n)
        if full or certify(score, m, n, L, U, sc):
            return finish(kind, a, b, ops, score, stats, band=(L, U),
                          certified_optimal=True, band_rounds=rounds)
        last = (ops, score, L, U)
        w *= 2


def banded_gotoh(a, b, scoring: Scoring | None = None, w: int | None = None,
                 w0: int = DEFAULT_W0, max_bytes: int | None = None) -> AlignmentResult:
    """Affine alignment inside a diagonal band (auto band doubling when no width is given).

    ``cells`` and ``dp_bytes`` add up / take the peak over all doubling rounds.
    In auto mode, ``max_bytes`` caps the back-pointer memory: doubling stops
    before a band that would need more, and the best result so far is returned
    with ``certified_optimal=False``.
    """
    return _banded("banded-gotoh", a, b, scoring or Scoring(), w, w0, max_bytes)


def banded_myers_miller(a, b, scoring: Scoring | None = None, w: int | None = None,
                        w0: int = DEFAULT_W0) -> AlignmentResult:
    """Linear-space affine alignment inside a diagonal band (auto band doubling when no width is given)."""
    return _banded("banded-myers-miller", a, b, scoring or Scoring(), w, w0)


__all__ = ["banded_gotoh", "banded_myers_miller", "band_for", "certify", "outside_bound"]
