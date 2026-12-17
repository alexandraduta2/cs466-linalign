"""Linear-space and banded methods must agree with the full-matrix methods."""

import random

import pytest

from conftest import AFFINE_SCHEMES, LINEAR_SCHEMES, random_pair
from linalign import (Scoring, banded_gotoh, banded_myers_miller, gotoh, hirschberg,
                      myers_miller, needleman_wunsch, rescore)
from linalign.banded import band_for
from linalign.result import encode


def assert_valid(r, a, b, sc):
    assert rescore(encode(a), encode(b), r.ops, sc) == r.score
    assert r.aligned_a.replace("-", "") == a
    assert r.aligned_b.replace("-", "") == b
    assert len(r.aligned_a) == len(r.aligned_b)


@pytest.mark.parametrize("sc", AFFINE_SCHEMES)
def test_myers_miller_matches_gotoh(sc, base_cells):
    rng = random.Random(7)
    for _ in range(60):
        a, b = random_pair(rng, 400)
        full = gotoh(a, b, sc)
        r = myers_miller(a, b, sc)
        assert r.score == full.score
        assert_valid(r, a, b, sc)
        assert_valid(full, a, b, sc)


@pytest.mark.parametrize("sc", LINEAR_SCHEMES)
def test_hirschberg_matches_nw(sc, base_cells):
    rng = random.Random(11)
    for _ in range(60):
        a, b = random_pair(rng, 400)
        full = needleman_wunsch(a, b, sc)
        r = hirschberg(a, b, sc)
        assert r.score == full.score
        assert_valid(r, a, b, sc)
        assert_valid(full, a, b, sc)


def test_linear_is_affine_with_zero_open():
    rng = random.Random(3)
    for sc in LINEAR_SCHEMES:
        for _ in range(40):
            a, b = random_pair(rng, 200)
            assert needleman_wunsch(a, b, sc).score == gotoh(a, b, sc).score
            assert hirschberg(a, b, sc).score == myers_miller(a, b, sc).score


@pytest.mark.parametrize("sc", AFFINE_SCHEMES[:3])
def test_banded_fixed_width(sc, base_cells):
    """Inside a fixed band both banded methods find the same band optimum, which
    can never beat the global optimum and equals it when certified."""
    rng = random.Random(5)
    for _ in range(40):
        a, b = random_pair(rng, 300)
        opt = gotoh(a, b, sc).score
        for w in (0, 1, 4, 16, 64):
            rg = banded_gotoh(a, b, sc, w=w)
            rm = banded_myers_miller(a, b, sc, w=w)
            assert rg.score == rm.score
            assert rg.score <= opt
            assert rg.band == rm.band == band_for(len(a), len(b), w)
            assert rg.certified_optimal == rm.certified_optimal
            if rg.certified_optimal:
                assert rg.score == opt
            assert_valid(rg, a, b, sc)
            assert_valid(rm, a, b, sc)


@pytest.mark.parametrize("sc", AFFINE_SCHEMES[:3])
def test_banded_auto_is_exact(sc, base_cells):
    rng = random.Random(9)
    for _ in range(40):
        a, b = random_pair(rng, 500)
        opt = gotoh(a, b, sc).score
        for fn in (banded_gotoh, banded_myers_miller):
            r = fn(a, b, sc, w0=2)
            assert r.score == opt
            assert r.certified_optimal is True
            assert_valid(r, a, b, sc)


def test_banded_alignment_stays_in_band():
    rng = random.Random(13)
    sc = Scoring()
    for _ in range(30):
        a, b = random_pair(rng, 300)
        for fn in (banded_gotoh, banded_myers_miller):
            r = fn(a, b, sc, w=3)
            L, U = r.band
            i = j = 0
            for op in r.ops:
                if op != 2:
                    i += 1
                if op != 1:
                    j += 1
                assert L <= j - i <= U


def test_certificate_is_sound():
    """Whenever a narrow band is certified, the full DP must agree."""
    rng = random.Random(17)
    sc = Scoring()
    certified = 0
    for _ in range(200):
        a = "".join(rng.choice("ACGT") for _ in range(rng.randint(20, 200)))
        b = a if rng.random() < 0.3 else random_pair(rng, 1)[0] + a[1:]
        for w in (0, 2, 8):
            r = banded_gotoh(a, b, sc, w=w)
            if r.certified_optimal:
                certified += 1
                assert r.score == gotoh(a, b, sc).score
    assert certified > 0


def test_memory_is_linear():
    """DP memory of the linear-space methods grows linearly, not quadratically."""
    rng = random.Random(1)
    a = "".join(rng.choice("ACGT") for _ in range(4000))
    b = a[:1000] + "ACGT" * 50 + a[1000:]
    full = gotoh(a, b)
    lin = myers_miller(a, b)
    assert lin.score == full.score
    assert full.dp_bytes > (len(a) * len(b)) * 0.99
    assert lin.dp_bytes < 64 * (len(a) + len(b)) + (1 << 17)
    h = hirschberg(a, b)
    assert h.dp_bytes < 64 * (len(a) + len(b)) + (1 << 17)
