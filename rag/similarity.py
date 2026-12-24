"""Cosine similarity, written by hand instead of using a library."""

import math


def cosine_similarity(vec1, vec2):
    """Return how closely two vectors point in the same direction (-1 to 1).

    Only direction matters, not length, so a long chunk and a short chunk
    about the same topic can still score as similar.
    """
    if len(vec1) != len(vec2):
        # Different lengths usually means different embedding models were used.
        raise ValueError("Vectors must be of the same length")

    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude = math.sqrt(sum(a * a for a in vec1)) * math.sqrt(sum(b * b for b in vec2))

    if magnitude == 0:
        return 0.0
    return dot_product / magnitude
