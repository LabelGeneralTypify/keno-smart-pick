"""Exact hypergeometric hit probabilities for keno."""

from fractions import Fraction
from math import comb


def hit_probabilities(spots: int, board: int = 80, drawn: int = 20) -> list[Fraction]:
    """P(exactly h of your spots are drawn) for h = 0..spots, as exact fractions.

    P(h) = C(spots, h) * C(board - spots, drawn - h) / C(board, drawn)
    """
    if not 1 <= spots <= drawn <= board:
        raise ValueError("need 1 <= spots <= drawn <= board")
    total = comb(board, drawn)
    return [
        Fraction(comb(spots, h) * comb(board - spots, drawn - h), total)
        for h in range(spots + 1)
    ]


def hit_probabilities_float(spots: int, board: int = 80, drawn: int = 20) -> list[float]:
    return [float(p) for p in hit_probabilities(spots, board, drawn)]


def expected_hits(spots: int, board: int = 80, drawn: int = 20) -> Fraction:
    """Mean number of hits: spots * drawn / board."""
    return Fraction(spots * drawn, board)
