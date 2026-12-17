"""linalign: exact global DNA alignment in linear memory.

Aligners
--------
needleman_wunsch  full matrix, linear gaps
gotoh             full matrix, affine gaps
hirschberg        linear space, linear gaps
myers_miller      linear space, affine gaps
banded_gotoh      diagonal band, affine gaps (auto band doubling + certificate)
banded_myers_miller  diagonal band in linear space, affine gaps

Use :func:`align` to pick one by name.
"""

from .api import METHODS, align
from .banded import banded_gotoh, banded_myers_miller
from .full import gotoh, needleman_wunsch
from .hirschberg import hirschberg
from .myers_miller import myers_miller
from .result import AlignmentResult, rescore
from .scoring import Scoring

__version__ = "1.0.0"

__all__ = [
    "AlignmentResult",
    "METHODS",
    "Scoring",
    "align",
    "banded_gotoh",
    "banded_myers_miller",
    "gotoh",
    "hirschberg",
    "myers_miller",
    "needleman_wunsch",
    "rescore",
]
