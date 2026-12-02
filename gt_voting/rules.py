"""
Voting rules, each returns index of the winner, first candidate if tied
"""

import numpy as np


def plurality(ballots: np.ndarray) -> int:
    """
    Candidate with most first places
    """
    return int(np.bincount(ballots[:, 0], minlength=ballots.shape[1]).argmax())


def irv(ballots: np.ndarray) -> int:
    """
    Drop candidate with fewest first places (last one if tied) until majority
    """
    n, m = ballots.shape
    alive = np.ones(m, dtype=bool)
    while True:
        # argmax finds first remaining candidate on each ballot
        tops = ballots[np.arange(n), alive[ballots].argmax(axis=1)]
        counts = np.bincount(tops, minlength=m)
        if 2 * counts.max() > n or alive.sum() == 1:
            return int(counts.argmax())
        fewest = counts[alive].min()
        alive[np.flatnonzero(alive & (counts == fewest))[-1]] = False


def borda(N: np.ndarray) -> int:
    """
    Candidate with highest total score, where one ballot gives m-1, ..., 0 points
    """
    # Points on a ballot = number of candidates ranked below
    return int(N.sum(axis=1).argmax())


def minimax(N: np.ndarray) -> int:
    """
    Candidate with smallest worst defeat margin
    """
    return int((N - N.T).max(axis=0).argmin())


def _widest_path_winner(strength: np.ndarray) -> int:
    """
    Winner by widest paths, where strength[x, y] is strength of link x -> y

    Path is as strong as its weakest link. Candidate x wins if its best path to
    every y is at least as strong as best path back
    """
    best = strength
    for k in range(len(strength)):
        # Best path from x to y that can also go through k
        best = np.maximum(best, np.minimum(best[:, [k]], best[[k], :]))
    return int((best >= best.T).all(axis=1).argmax())


def schulze(N: np.ndarray) -> int:
    """
    Schulze rule: wins > ties > losses, wins compared by winning votes
    """
    # Equal winning votes are compared by fewer losing votes
    wins = N * (N.max() + 1) - N.T
    return _widest_path_winner(np.where(N > N.T, wins, N == N.T))


def schulze_wv_scalar(N: np.ndarray) -> int:
    """
    Schulze rule where ties and losses both have strength 0
    """
    return _widest_path_winner(np.where(N > N.T, N, 0))
