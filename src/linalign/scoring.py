"""Scoring scheme and the single gap-cost convention used everywhere in linalign.

Convention
----------
All scores are maximised. A gap (a maximal run of consecutive gap columns of the
same kind) of length ``k >= 1`` scores::

    gap_open + k * gap_extend

so with ``gap_open=-5, gap_extend=-1`` a 1-base gap scores -6 and a 10-base gap
scores -15. Linear gap costs are the special case ``gap_open = 0``.

End gaps are scored like any other gap (standard global alignment).

Other tools use different conventions; see :meth:`Scoring.to_biopython` for
the translation to Biopython's ``PairwiseAligner``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scoring:
    """Match/mismatch scores plus affine gap scores (all scores, not costs)."""

    match: int = 2
    mismatch: int = -1
    gap_open: int = -5
    gap_extend: int = -1

    def __post_init__(self) -> None:
        for name in ("match", "mismatch", "gap_open", "gap_extend"):
            if not isinstance(getattr(self, name), int):
                raise TypeError(f"{name} must be an int, got {getattr(self, name)!r}")
        if self.gap_open > 0 or self.gap_extend > 0:
            raise ValueError("gap_open and gap_extend must be <= 0 (they are scores)")
        if self.match < self.mismatch:
            raise ValueError("match must be >= mismatch")

    @classmethod
    def linear(cls, match: int = 2, mismatch: int = -1, gap: int = -2) -> "Scoring":
        """Linear gap scores: every gap base scores ``gap`` (the proposal's scheme)."""
        return cls(match=match, mismatch=mismatch, gap_open=0, gap_extend=gap)

    @property
    def is_linear(self) -> bool:
        return self.gap_open == 0

    def gap(self, k: int) -> int:
        """Score of one gap of length ``k`` (0 for ``k == 0``)."""
        return 0 if k <= 0 else self.gap_open + k * self.gap_extend

    def sub(self, x: int, y: int) -> int:
        return self.match if x == y else self.mismatch

    def to_biopython(self) -> dict:
        """Keyword arguments for ``Bio.Align.PairwiseAligner`` giving identical scores.

        Biopython scores a length-k gap as ``open_gap_score + (k-1) * extend_gap_score``.
        """
        return dict(
            mode="global",
            match_score=self.match,
            mismatch_score=self.mismatch,
            open_gap_score=self.gap_open + self.gap_extend,
            extend_gap_score=self.gap_extend,
        )

    def to_emboss(self) -> dict:
        """Penalties for EMBOSS needle/stretcher (positive numbers).

        This assumes EMBOSS charges ``gapopen + (k-1) * gapextend`` for a length-k
        gap (Biopython's shape). Confirm it with the gap-convention check in the
        README before relying on it. EMBOSS also needs a substitution matrix with
        the same match/mismatch values; see the README.
        """
        return dict(gapopen=-(self.gap_open + self.gap_extend), gapextend=-self.gap_extend)
