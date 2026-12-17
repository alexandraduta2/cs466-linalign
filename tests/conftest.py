import importlib
import random

import pytest

from linalign import Scoring

# The package re-exports functions with the same names as these modules,
# so fetch the modules themselves.
hirschberg_mod = importlib.import_module("linalign.hirschberg")
mm_mod = importlib.import_module("linalign.myers_miller")

AFFINE_SCHEMES = [
    Scoring(2, -1, -5, -1),   # project default
    Scoring(2, -1, -3, -1),
    Scoring(1, -1, -4, 0),    # gap length free after opening
    Scoring(5, -4, -10, -1),  # EDNAFULL-like magnitudes
    Scoring(1, 0, -2, -1),
    Scoring(3, -2, -1, -2),   # cheap opening, expensive extension
]
LINEAR_SCHEMES = [Scoring.linear(), Scoring.linear(1, -1, -1), Scoring.linear(5, -4, -3)]


@pytest.fixture(params=["tiny-base-case", "default-base-case"])
def base_cells(request, monkeypatch):
    """Run a test twice: once forcing deep recursion (tiny base case) and once
    with the shipped base-case size."""
    if request.param == "tiny-base-case":
        monkeypatch.setattr(mm_mod, "BASE_CELLS", 4)
        monkeypatch.setattr(hirschberg_mod, "BASE_CELLS", 4)
    return request.param


def brute_force(a: str, b: str, sc: Scoring) -> int:
    """Best score over *every* alignment of a and b (exponential; tiny inputs only).

    Written independently of the DP code: it enumerates paths and scores gap
    runs directly with the gap_open + k * gap_extend convention.
    """
    best = None

    def rec(i, j, prev, score):
        nonlocal best
        if i == len(a) and j == len(b):
            if best is None or score > best:
                best = score
            return
        if i < len(a) and j < len(b):
            rec(i + 1, j + 1, 0, score + (sc.match if a[i] == b[j] else sc.mismatch))
        if i < len(a):
            rec(i + 1, j, 1, score + sc.gap_extend + (0 if prev == 1 else sc.gap_open))
        if j < len(b):
            rec(i, j + 1, 2, score + sc.gap_extend + (0 if prev == 2 else sc.gap_open))

    rec(0, 0, -1, 0)
    return best


def mutate(seq: str, rng: random.Random, n_events: int, max_indel: int = 8) -> str:
    """Apply random substitutions, insertions and deletions."""
    s = list(seq)
    for _ in range(n_events):
        p = rng.randrange(len(s) + 1)
        x = rng.random()
        if x < 0.5 and p < len(s):
            s[p] = rng.choice("ACGT")
        elif x < 0.75:
            s[p:p] = [rng.choice("ACGT") for _ in range(rng.randint(1, max_indel))]
        elif p < len(s):
            del s[p:p + rng.randint(1, max_indel)]
    return "".join(s)


def random_pair(rng: random.Random, max_len: int):
    a = "".join(rng.choice("ACGT") for _ in range(rng.randint(1, max_len)))
    b = mutate(a, rng, rng.randint(0, max(1, len(a) // 3)))
    if rng.random() < 0.5:
        a, b = b, a
    return a, b
