"""Compare every aligner with exhaustive enumeration on tiny inputs.

This is the main safety net: published affine-gap implementations have shipped
with subtle errors, and enumeration does not share any code with the DP.
"""

import itertools
import random

import pytest

from conftest import AFFINE_SCHEMES, LINEAR_SCHEMES, brute_force
from linalign import (banded_gotoh, banded_myers_miller, gotoh, hirschberg, myers_miller,
                      needleman_wunsch, rescore)
from linalign.result import encode

AFFINE = [gotoh, myers_miller, banded_gotoh, banded_myers_miller]
LINEAR = [needleman_wunsch, hirschberg]


def all_strings(max_len, alphabet="ACGT"):
    for k in range(max_len + 1):
        for t in itertools.product(alphabet, repeat=k):
            yield "".join(t)


def check(fn, a, b, sc, expected):
    r = fn(a, b, sc)
    assert r.score == expected, (fn.__name__, a, b, sc, r.score, expected)
    assert rescore(encode(a), encode(b), r.ops, sc) == expected
    assert r.aligned_a.replace("-", "") == a and r.aligned_b.replace("-", "") == b


def test_exhaustive_affine_up_to_length_3(base_cells):
    sc = AFFINE_SCHEMES[0]
    strings = list(all_strings(3, "ACG"))
    for a, b in itertools.product(strings, repeat=2):
        expected = brute_force(a, b, sc)
        for fn in AFFINE:
            check(fn, a, b, sc, expected)


def test_exhaustive_linear_up_to_length_3(base_cells):
    sc = LINEAR_SCHEMES[0]
    strings = list(all_strings(3, "ACG"))
    for a, b in itertools.product(strings, repeat=2):
        expected = brute_force(a, b, sc)
        for fn in LINEAR:
            check(fn, a, b, sc, expected)


@pytest.mark.parametrize("sc", AFFINE_SCHEMES)
def test_random_affine_up_to_length_7(sc, base_cells):
    rng = random.Random(hash(sc) & 0xFFFF)
    for _ in range(150):
        a = "".join(rng.choice("ACGT") for _ in range(rng.randint(0, 7)))
        b = "".join(rng.choice("ACGT") for _ in range(rng.randint(0, 7)))
        expected = brute_force(a, b, sc)
        for fn in AFFINE:
            check(fn, a, b, sc, expected)


@pytest.mark.parametrize("sc", LINEAR_SCHEMES)
def test_random_linear_up_to_length_7(sc, base_cells):
    rng = random.Random(hash(sc) & 0xFFFF)
    for _ in range(150):
        a = "".join(rng.choice("ACGT") for _ in range(rng.randint(0, 7)))
        b = "".join(rng.choice("ACGT") for _ in range(rng.randint(0, 7)))
        expected = brute_force(a, b, sc)
        for fn in LINEAR:
            check(fn, a, b, sc, expected)
