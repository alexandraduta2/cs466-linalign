"""Cross-check scores with Biopython's PairwiseAligner (Gotoh, written in C)."""

import random

import pytest

from conftest import AFFINE_SCHEMES, LINEAR_SCHEMES, random_pair
from linalign import gotoh, hirschberg, myers_miller

Align = pytest.importorskip("Bio.Align")


@pytest.mark.parametrize("sc", AFFINE_SCHEMES + LINEAR_SCHEMES)
def test_scores_match_biopython(sc):
    aligner = Align.PairwiseAligner(**sc.to_biopython())
    rng = random.Random(21)
    for _ in range(25):
        a, b = random_pair(rng, 600)
        expected = aligner.score(a, b)
        assert gotoh(a, b, sc).score == expected
        if sc.is_linear:
            assert hirschberg(a, b, sc).score == expected
        else:
            assert myers_miller(a, b, sc).score == expected
