import math

import pytest

from rag.similarity import cosine_similarity


def test_same_direction_is_one():
    assert math.isclose(cosine_similarity([1, 1], [5, 5]), 1.0)


def test_perpendicular_is_zero():
    assert cosine_similarity([1, 0], [0, 1]) == 0.0


def test_opposite_is_minus_one():
    assert math.isclose(cosine_similarity([1, 0], [-1, 0]), -1.0)


def test_three_dimensions():
    assert math.isclose(cosine_similarity([1, 2, 3], [3, 2, 1]), 10 / 14)


def test_zero_vector_does_not_crash():
    assert cosine_similarity([0, 0, 0], [1, 2, 3]) == 0.0


def test_different_lengths_raise():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2, 3], [1, 2])
