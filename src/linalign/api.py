"""One entry point for every aligner."""

from __future__ import annotations

from .banded import banded_gotoh, banded_myers_miller
from .full import gotoh, needleman_wunsch
from .hirschberg import hirschberg
from .myers_miller import myers_miller
from .result import AlignmentResult
from .scoring import Scoring

# name -> (function, uses linear gaps, accepts band arguments)
METHODS = {
    "nw": (needleman_wunsch, True, False),
    "hirschberg": (hirschberg, True, False),
    "gotoh": (gotoh, False, False),
    "myers-miller": (myers_miller, False, False),
    "banded": (banded_gotoh, False, True),
    "banded-mm": (banded_myers_miller, False, True),
}

ALIASES = {
    "needleman-wunsch": "nw",
    "mm": "myers-miller",
    "banded-gotoh": "banded",
    "banded-myers-miller": "banded-mm",
}

LINEAR_METHODS = {k for k, v in METHODS.items() if v[1]}


def canonical(method: str) -> str:
    method = method.lower()
    method = ALIASES.get(method, method)
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
    return method


def align(a, b, method: str = "myers-miller", scoring: Scoring | None = None,
          w: int | None = None, w0: int = 32, max_bytes: int | None = None) -> AlignmentResult:
    """Globally align ``a`` and ``b``.

    Parameters
    ----------
    a, b : str, bytes or uint8 arrays.
    method : one of ``nw``, ``hirschberg`` (linear gaps) or ``gotoh``,
        ``myers-miller``, ``banded``, ``banded-mm`` (affine gaps).
    scoring : a :class:`Scoring`; defaults to +2/-1 with gap -2 per base for the
        linear methods and gap_open -5, gap_extend -1 for the affine ones.
    w : band half-width for the banded methods (None = auto band doubling).
    w0 : starting half-width for auto band doubling.
    max_bytes : for ``banded`` in auto mode, stop doubling before the
        back-pointer matrix would exceed this many bytes (result then not certified).
    """
    method = canonical(method)
    fn, linear, banded = METHODS[method]
    if scoring is None:
        scoring = Scoring.linear() if linear else Scoring()
    if linear and not scoring.is_linear:
        raise ValueError(f"{method} uses linear gaps: set gap_open=0")
    if banded:
        if method == "banded":
            return fn(a, b, scoring, w=w, w0=w0, max_bytes=max_bytes)
        return fn(a, b, scoring, w=w, w0=w0)
    if w is not None:
        raise ValueError(f"{method} does not take a band; use 'banded' or 'banded-mm'")
    return fn(a, b, scoring)
