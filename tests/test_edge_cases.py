"""Edge cases: empty and tiny inputs, very unequal lengths, ties, gaps that span
the Myers-Miller split row, input handling."""

import pytest

from conftest import brute_force
from linalign import (Scoring, align, banded_gotoh, banded_myers_miller, gotoh, hirschberg,
                      myers_miller, needleman_wunsch, rescore)
from linalign.api import METHODS
from linalign.result import encode

ALL = list(METHODS)


def run(method, a, b, sc=None):
    return align(a, b, method=method, scoring=sc)


@pytest.mark.parametrize("method", ALL)
def test_both_empty(method):
    r = run(method, "", "")
    assert r.score == 0 and r.aligned_a == "" and r.aligned_b == "" and r.length == 0


@pytest.mark.parametrize("method", ALL)
def test_one_empty(method):
    r = run(method, "ACGT", "")
    assert r.aligned_a == "ACGT" and r.aligned_b == "----"
    expected = -8 if method in ("nw", "hirschberg") else -5 - 4
    assert r.score == expected
    r = run(method, "", "ACG")
    assert r.aligned_a == "---" and r.aligned_b == "ACG"


@pytest.mark.parametrize("method", ALL)
def test_single_bases(method):
    assert run(method, "A", "A").score == 2
    assert run(method, "A", "C").score == -1
    r = run(method, "A", "CAG")
    assert r.aligned_a.replace("-", "") == "A"


@pytest.mark.parametrize("method", ALL)
def test_identical(method):
    s = "ACGTTGCA" * 50
    r = run(method, s, s)
    assert r.score == 2 * len(s) and r.aligned_a == s and r.gap_bases == 0


@pytest.mark.parametrize("method", ["gotoh", "myers-miller", "banded", "banded-mm"])
def test_very_unequal_lengths(method):
    long = ("ACGTTGCAAG" * 1000)
    short = "TTGCAAGACG"
    r = run(method, short, long)
    assert r.score == gotoh(short, long).score
    r2 = run(method, long, short)
    assert r2.score == r.score
    assert r2.aligned_a.replace("-", "") == long


@pytest.mark.parametrize("method", ["nw", "hirschberg"])
def test_very_unequal_lengths_linear(method):
    long = ("ACGTTGCAAG" * 1000)
    short = "TTGCAAGACG"
    assert run(method, short, long).score == needleman_wunsch(short, long).score


def test_gap_spanning_split_row(base_cells):
    """The optimum deletes a long block that covers the middle row of a, which
    is exactly the case Myers-Miller's type-2 split exists for."""
    left = "ACTGACTTAGCATCGATCAG"
    right = "TTGACCAGTAGGCATCAGTC"
    for block in (2, 3, 7, 20, 41):
        a = left + "G" * block + right
        b = left + right
        sc = Scoring(2, -1, -10, -1)
        full = gotoh(a, b, sc)
        for r in (myers_miller(a, b, sc), myers_miller(b, a, sc),
                  banded_myers_miller(a, b, sc)):
            assert r.score == full.score == 2 * len(b) + sc.gap(block)
            assert r.gap_runs == 1


def test_two_gaps_vs_one_long_gap():
    """With a big open score, one long gap beats two short ones."""
    a = "AAAACCCCGGGGTTTT"
    b = "AAAATTTT"
    sc = Scoring(2, -1, -20, -1)
    r = myers_miller(a, b, sc)
    assert r.gap_runs == 1
    assert r.score == gotoh(a, b, sc).score


def test_ties_are_deterministic():
    a, b = "ACGTACGT", "ACGACGT"
    r1 = myers_miller(a, b)
    r2 = myers_miller(a, b)
    assert (r1.aligned_a, r1.aligned_b) == (r2.aligned_a, r2.aligned_b)
    assert r1.score == brute_force(a, b, Scoring())


def test_all_gap_optimum():
    """With a huge mismatch penalty the best alignment uses only gaps."""
    sc = Scoring(1, -100, -1, -1)
    r = myers_miller("AAAA", "CCCC", sc)
    assert r.score == brute_force("AAAA", "CCCC", sc) == 2 * sc.gap(4)
    assert r.matches == 0 and r.gap_bases == 8


def test_lowercase_and_n():
    r = myers_miller("acgtnn", "ACGTNN")
    assert r.score == 12  # N matches N (plain character comparison)
    assert r.aligned_a == "ACGTNN"


def test_bytes_input():
    r = gotoh(b"ACGT", b"AGT")
    assert rescore(encode("ACGT"), encode("AGT"), r.ops, Scoring()) == r.score


def test_linear_methods_reject_affine_scoring():
    with pytest.raises(ValueError):
        needleman_wunsch("A", "A", Scoring())
    with pytest.raises(ValueError):
        hirschberg("A", "A", Scoring())
    with pytest.raises(ValueError):
        align("A", "A", method="nw", scoring=Scoring())


def test_bad_scoring():
    with pytest.raises(ValueError):
        Scoring(gap_open=5)
    with pytest.raises(ValueError):
        Scoring(match=-2, mismatch=1)


def test_band_argument_only_for_banded():
    with pytest.raises(ValueError):
        align("A", "A", method="gotoh", w=3)
    r = align("ACGT", "ACGT", method="banded", w=0)
    assert r.band == (0, 0) and r.certified_optimal


def test_banded_reports_rounds():
    """Same lengths, but the optimal path shifts 12 diagonals and back, so a
    narrow starting band cannot be certified and must be doubled."""
    import random
    rng = random.Random(4)
    core = "".join(rng.choice("ACGT") for _ in range(600))
    a = core + "GATTACAGATTA"
    b = "CCTGAGGTCAGT" + core
    for fn in (banded_gotoh, banded_myers_miller):
        r = fn(a, b, w0=1)
        assert r.band_rounds >= 3 and r.certified_optimal
        assert r.band[1] >= 12
        assert r.score == gotoh(a, b).score


def test_banded_memory_cap_stops_doubling():
    """With a tiny memory cap, auto banding stops early and is not certified."""
    import random
    rng = random.Random(8)
    a = "".join(rng.choice("ACGT") for _ in range(400))
    b = "".join(rng.choice("ACGT") for _ in range(400))   # unrelated: needs a wide band
    capped = banded_gotoh(a, b, w0=4, max_bytes=401 * 40)
    assert capped.certified_optimal is False
    assert capped.dp_bytes <= 401 * 40 + 6 * 4 * 401
    assert capped.score <= gotoh(a, b).score
    free = banded_gotoh(a, b, w0=4)
    assert free.certified_optimal and free.score == gotoh(a, b).score
