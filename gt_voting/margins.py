"""
Pairwise preference and margin matrices
"""

import numpy as np


def preference_matrix(ballots: np.ndarray) -> np.ndarray:
    """
    N[x, y] = number of voters who rank x above y
    """
    # argsort of ranking gives position of each candidate
    position = np.argsort(ballots, axis=1)
    return (position[:, :, None] < position[:, None, :]).sum(axis=0)


def margin_matrix(N: np.ndarray) -> np.ndarray:
    """
    M[x, y] = N[x, y] - N[y, x]
    """
    return N - N.T


def condorcet_winner(M: np.ndarray) -> int | None:
    """
    Candidate who beats all others, or None
    """
    wins = (M > 0).sum(axis=1)
    x = int(wins.argmax())
    return x if wins[x] == len(M) - 1 else None
